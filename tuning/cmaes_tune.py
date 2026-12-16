"""Tune the gait parameters with CMA-ES.

    python tuning/cmaes_tune.py walk --iters 60 --workers 12
    python tuning/cmaes_tune.py human --iters 200 --sigma 0.15   # explore wider

Why CMA-ES
----------
The cost is a whole 20-second simulation that either falls over or does not, so
there is no gradient to differentiate. The parameter vector is small (18
numbers). CMA-ES suits exactly that: derivative-free, handles a rugged
landscape, and each generation is embarrassingly parallel across CPU cores.

Why the cost function looks the way it does
-------------------------------------------
Every term below was added because its absence produced a gait that scored well
and was obviously wrong when watched:

* survival alone  -> the robot stands still and scores perfectly
* + distance      -> it shuffles, feet never leaving the ground
* + clearance     -> it lifts its feet but walks sideways, because veering was
                     cheaper than the lateral penalty (that penalty is now 15x)
* + stride        -> it takes 4.5 tiny steps a second instead of real strides
* worst-of-N      -> a gait survived 20 s from a 0.5 s settle and fell from 0.4
                     and 0.6; scoring only the worst start condition fixed it

Results are written after every generation, so Ctrl-C keeps the best so far.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import GaitParams, PRESETS, preset          # noqa: E402
from controller.simulate import rollout, SETTLE_SET         # noqa: E402

# ----------------------------------------------------------------- the search
SEARCH_SPACE = {
    "step_freq":     (1.1, 2.6),
    "duty":          (0.45, 0.80),
    "step_height":   (0.010, 0.16),
    "step_length":   (0.0, 0.45),
    "sway":          (0.010, 0.140),
    "sway_lead":     (-0.25, 0.30),
    "stance_height": (0.62, 0.75),
    "k_vx":          (0.0, 0.30),
    "k_vy":          (0.0, 0.30),
    "k_pitch":       (0.0, 2.5),
    "k_roll":        (0.0, 2.5),
    "d_pitch":       (0.0, 0.40),
    "d_roll":        (0.0, 0.40),
    "arm_swing":     (0.0, 0.9),
    "heel_strike":   (-0.35, 0.35),
    "toe_off":       (-0.35, 0.35),
    "swing_clear":   (-0.30, 0.30),
}
KEYS = list(SEARCH_SPACE)
LO = np.array([SEARCH_SPACE[k][0] for k in KEYS])
HI = np.array([SEARCH_SPACE[k][1] for k in KEYS])

PINNED = {}               # set by --pin; held fixed during the search

MIN_CLEARANCE = 0.05      # m, below this a gait reads as shuffling
MIN_STRIDE = 0.18         # m, distance a foot travels between touchdowns


def score(m, target_speed):
    """Higher is better. Survival dominates, then task, then gait quality."""
    v = m["duration_s"]
    if m["survived"]:
        v += 12.0 * m["distance_x_m"]
    v -= 5.0 * abs(m.get("speed_error_mps", 0.0))
    v -= 15.0 * abs(m["lateral_drift_y_m"])
    v -= 0.02 * m["tilt_mean_deg"]
    # --- gait quality ---------------------------------------------------
    v -= 12.0 * abs(m["double_support_frac"] - 0.20)
    v -= 60.0 * max(0.0, MIN_CLEARANCE - m["swing_clearance_m"])
    v -= 25.0 * max(0.0, MIN_STRIDE - m["stride_length_m"])
    swing = 1.0 - 0.5 * (m["duty_factor_left"] + m["duty_factor_right"])
    v -= 25.0 * max(0.0, 0.30 - swing)
    v -= 10.0 * abs(m["duty_factor_left"] - m["duty_factor_right"])
    return float(v)


def to_unit(params):
    x = np.array([params.get(k, 0.5 * (SEARCH_SPACE[k][0] + SEARCH_SPACE[k][1]))
                  for k in KEYS], float)
    return np.clip((x - LO) / (HI - LO), 0.0, 1.0)


def from_unit(z):
    z = np.clip(np.asarray(z, float), 0.0, 1.0)
    return {k: float(LO[i] + z[i] * (HI[i] - LO[i])) for i, k in enumerate(KEYS)}


def evaluate(args):
    """Worst score across start conditions. A lucky start must not win."""
    z, stage, speed, duration = args
    try:
        p = GaitParams(**{**PRESETS[stage], **PINNED, **from_unit(z)})
        p.vx_cmd = speed
        scores, worst = [], None
        for t in SETTLE_SET:
            m = rollout(params=p, duration=duration, settle=t)
            s = score(m, speed)
            scores.append(s)
            if worst is None or s < worst[0]:
                worst = (s, m)
        return -float(np.min(scores)), worst[1]      # CMA-ES minimises
    except Exception as e:
        return 1e9, {"error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(PRESETS))
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=None)
    ap.add_argument("--sigma", type=float, default=0.08,
                    help="initial step size in normalised units. 0.08 refines "
                         "an existing gait; 0.25 explores but most candidates "
                         "will fall over.")
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pin", nargs="*", default=[],
                    help="hold parameters fixed, e.g. --pin step_height=0.05 . "
                         "Pinned parameters are removed from the search, so "
                         "everything else re-tunes around them. Needed to ask "
                         "questions like 'is this gait slow BECAUSE of its "
                         "low clearance, or does it just happen to have both?'")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    pinned = {}
    for item in a.pin:
        k, v = item.split("=")
        if k not in SEARCH_SPACE:
            sys.exit(f"--pin: '{k}' is not a searchable parameter. "
                     f"Options: {list(SEARCH_SPACE)}")
        pinned[k] = float(v)
    for k in pinned:
        KEYS.remove(k)
    if pinned:
        global LO, HI
        LO = np.array([SEARCH_SPACE[k][0] for k in KEYS])
        HI = np.array([SEARCH_SPACE[k][1] for k in KEYS])
        print(f"pinned (excluded from the search): {pinned}\n")

    try:
        import cma
    except ImportError:
        sys.exit("CMA-ES needs the 'cma' package:  pip install cma")
    from multiprocessing import Pool

    start = dict(PRESETS[a.stage])
    speed = a.speed if a.speed is not None else start.get("vx_cmd", 0.3)

    # A start value outside SEARCH_SPACE is silently clipped, so the search
    # would begin from a gait that is not the one you asked for.
    bad = [k for k in KEYS if k in start
           and not (SEARCH_SPACE[k][0] - 1e-9 <= start[k] <= SEARCH_SPACE[k][1] + 1e-9)]
    if bad:
        print("WARNING: these preset values lie outside SEARCH_SPACE and will "
              "be clipped:")
        for k in bad:
            print(f"    {k}={start[k]:.4g}  bounds {SEARCH_SPACE[k]}")
        print()

    PINNED.update(pinned)
    start.update(pinned)
    x0 = to_unit(start)
    popsize = a.popsize or max(8, a.workers)
    es = cma.CMAEvolutionStrategy(list(x0), a.sigma,
                                  {"bounds": [0, 1], "popsize": popsize,
                                   "seed": a.seed + 1, "verbose": -9})
    out_path = a.out or f"tuned_{a.stage}.json"
    print(f"CMA-ES on '{a.stage}': {len(KEYS)} parameters, popsize {popsize}, "
          f"{a.workers} workers, {len(SETTLE_SET)} start conditions each")
    print(f"Ctrl-C any time; best so far is saved to {out_path}\n")
    print(f"{'gen':>4}{'best':>10}{'this gen':>10}{'sigma':>8}   worst start")

    best = {"cost": float("inf"), "params": start, "metrics": {}}

    def save():
        with open(out_path, "w") as f:
            json.dump({"stage": a.stage, "speed": speed,
                       "score": -best["cost"], "params": best["params"],
                       "metrics": best["metrics"]}, f, indent=2)

    try:
        with Pool(a.workers) as pool:
            # evaluate the starting point, so the tuner can never report
            # something worse than the preset it began from
            c0, m0 = pool.map(evaluate, [(x0, a.stage, speed, a.duration)])[0]
            best = {"cost": c0, "params": from_unit(x0), "metrics": m0}
            print(f"{'init':>4}{-c0:>10.2f}{'':>10}{'':>8}   "
                  f"dx={m0.get('distance_x_m')} "
                  f"stride={m0.get('stride_length_m')}")
            save()

            for gen in range(a.iters):
                Z = es.ask()
                res = pool.map(evaluate,
                               [(z, a.stage, speed, a.duration) for z in Z])
                costs = [r[0] for r in res]
                es.tell(Z, costs)
                i = int(np.argmin(costs))
                if costs[i] < best["cost"]:
                    best = {"cost": costs[i], "params": from_unit(Z[i]),
                            "metrics": res[i][1]}
                m = best["metrics"]
                print(f"{gen:>4}{-best['cost']:>10.2f}{-costs[i]:>10.2f}"
                      f"{es.sigma:>8.3f}   dx={m.get('distance_x_m')} "
                      f"stride={m.get('stride_length_m')} "
                      f"clear={m.get('swing_clearance_m')}")
                save()
    except KeyboardInterrupt:
        print("\nstopped early")

    save()
    print(f"\nbest score {-best['cost']:.2f}\nparameters for params.yaml:\n")
    print(f"{a.stage}:")
    for k, v in {**pinned, **best["params"]}.items():
        print(f"  {k}: {round(v, 6)}")
    print(f"\nalso written to {out_path}. Paste into controller/params.yaml, "
          f"then run: pytest tests/")


if __name__ == "__main__":
    main()
