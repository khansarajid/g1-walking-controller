"""Train the residual policy with an Evolution Strategy. CPU only, no torch.

WORK IN PROGRESS - see residual/README.md.

    python residual/train.py --iters 200 --workers 12
    python residual/train.py --iters 500 --pop 24 --duration 15    # longer, better
    python residual/train.py --resume policy.npz --iters 200       # continue training

What this is
------------
An Evolution Strategy (Salimans et al. 2017): perturb the policy weights in
random directions, see which directions score better, step that way. It needs no
gradients, parallelises perfectly across cores, and handles the fact that our
fitness (survive N start conditions, walk far, take real steps) is not
differentiable.

It is genuinely learning a policy - a network mapping observations to actions -
unlike sweep.py and optimize.py, which only tune constants of a fixed
controller. It is not PPO: no value function, no policy gradient.

Sanity property: the policy is initialised with zero output weights, so
iteration 0 reproduces the baseline gait exactly. Any reported improvement is
therefore improvement over the hand-tuned controller, not over noise.

Cost: 2 x pop x len(SETTLE_SET) simulations per iteration. With pop=12 that is
72 simulations of ~1 s each, so ~10 s per iteration on 12 threads. 200
iterations is roughly half an hour. Checkpoints every iteration; Ctrl-C is safe.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiprocessing import Pool

import numpy as np

from residual import rollout as rl
from residual.policy import Policy, OBS_DIM
from controller import PRESETS


def rank_normalise(x):
    """Map raw fitnesses to evenly spaced ranks in [-0.5, 0.5].

    Using ranks rather than raw scores makes the update insensitive to outliers
    - one catastrophic fall cannot dominate a generation.
    """
    ranks = np.empty(len(x))
    ranks[np.argsort(x)] = np.arange(len(x))
    return ranks / (len(x) - 1) - 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="human", choices=list(PRESETS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--pop", type=int, default=16,
                    help="perturbation pairs per iteration (2x this many sims).\n"
                         "The policy has ~780 parameters; estimating a useful\n"
                         "direction from fewer than ~16 pairs is mostly noise.")
    ap.add_argument("--sigma", type=float, default=0.02,
                    help="exploration noise. 0.05 made almost every\n                          perturbation fall over; 0.02 is gentler.")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out", default="policy.npz")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    pol = Policy.load(a.resume) if a.resume else Policy(hidden=a.hidden, seed=a.seed)
    theta = pol.get_flat()
    n = len(theta)

    # --- observation statistics ------------------------------------------
    # Collected once from baseline rollouts. Inputs range from radians (~0.1)
    # to joint velocities (~5), and without scaling the large ones dominate.
    print("collecting observation statistics from the baseline gait...")
    _, obs = rl.rollout(np.zeros(n), a.stage, a.speed, a.duration,
                        model=a.model, hidden=a.hidden, collect_obs=True)
    mean, var = obs.mean(axis=0), obs.var(axis=0) + 1e-6
    pol.obs_mean, pol.obs_var = mean, var
    rl.set_obs_stats(mean, var)

    base_score, base_m = rl.fitness(None, a.stage, a.speed, a.duration, a.model)
    print(f"\nbaseline (no policy): score {base_score:.2f}  "
          f"dx={base_m['distance_x_m']:.2f} stride={base_m['stride_length_m']:.3f} "
          f"speed={base_m['mean_speed_mps']:.3f}")
    print(f"policy has {n} parameters, {a.pop * 2} rollouts per iteration\n")
    print(f"{'iter':>5}{'best':>9}{'mean':>9}{'dx':>7}{'stride':>8}"
          f"{'speed':>7}{'surv':>6}{'min/it':>8}")

    best = {"score": base_score, "theta": theta.copy(), "metrics": base_m}
    history = []

    def save():
        pol.set_flat(best["theta"])
        pol.obs_mean, pol.obs_var = mean, var
        pol.save(a.out, stage=a.stage, speed=a.speed,
                 duration=a.duration, iters=len(history))
        with open(os.path.splitext(a.out)[0] + "_log.json", "w") as f:
            json.dump({"baseline_score": base_score,
                       "baseline_metrics": base_m,
                       "best_score": best["score"],
                       "best_metrics": best["metrics"],
                       "history": history}, f, indent=2)

    try:
        with Pool(a.workers, initializer=rl.set_obs_stats,
                  initargs=(mean, var)) as pool:
            for it in range(a.iters):
                t0 = time.time()
                # antithetic sampling: every direction is tried both ways, which
                # cancels most of the noise in the gradient estimate
                eps = rng.normal(0, 1, (a.pop, n))
                cand = np.concatenate([theta + a.sigma * eps,
                                       theta - a.sigma * eps])
                res = pool.map(rl._job,
                               [(c, a.stage, a.speed, a.duration, a.model,
                                 a.hidden) for c in cand])
                scores = np.array([r[0] for r in res])

                adv = rank_normalise(scores)
                g = (adv[:a.pop] - adv[a.pop:]) @ eps / (2 * a.pop * a.sigma)
                theta = theta + a.lr * g

                i = int(np.argmax(scores))
                if scores[i] > best["score"]:
                    best = {"score": float(scores[i]),
                            "theta": cand[i].copy(), "metrics": res[i][1]}
                m = best["metrics"]
                history.append({"iter": it, "best": best["score"],
                                "mean": float(scores.mean())})
                print(f"{it:>5}{best['score']:>9.2f}{scores.mean():>9.2f}"
                      f"{m.get('distance_x_m', 0):>7.2f}"
                      f"{m.get('stride_length_m', 0):>8.3f}"
                      f"{m.get('mean_speed_mps', 0):>7.3f}"
                      f"{str(m.get('survived')):>6}"
                      f"{(time.time() - t0) / 60:>8.2f}")
                save()
    except KeyboardInterrupt:
        print("\nstopped early")

    save()
    m = best["metrics"]
    print(f"\nbaseline score {base_score:.2f} -> policy {best['score']:.2f}")
    print(f"  distance {base_m['distance_x_m']:.2f} -> {m['distance_x_m']:.2f} m")
    print(f"  stride   {base_m['stride_length_m']:.3f} -> {m['stride_length_m']:.3f} m")
    print(f"  speed    {base_m['mean_speed_mps']:.3f} -> {m['mean_speed_mps']:.3f} m/s")
    print(f"\nsaved to {a.out}   watch it with:")
    print(f"  python residual/play.py --policy {a.out} --view")


if __name__ == "__main__":
    main()
