"""Disturbance rejection: how hard a push can the robot take?

    python scripts/push_test.py                      # sweep every gait
    python scripts/push_test.py --gait walk --dir fwd
    python scripts/push_test.py --view --force 60    # watch one push

A force in newtons is applied to the pelvis for a short window (0.1 s by
default). Reported as force (N), impulse (N s) and the equivalent velocity
change, since different papers quote different ones:

    impulse (N s) = force (N) x window (s) = mass (kg) x delta_v (m/s)

The G1 model masses 33.3 kg, so 60 N for 0.1 s is 6.0 N s, or 0.18 m/s.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import PRESETS                      # noqa: E402
from controller.simulate import rollout             # noqa: E402

DIRS = {"fwd": (1, 0), "back": (-1, 0), "lat": (0, 1)}


def push_phases(stage, push_time, n_phases):
    """Push times spread across one full gait cycle.

    Survival depends strongly on WHEN in the cycle the push lands: the `walk`
    gait survives 80 N pushed at one phase and falls to 60 N a quarter-cycle
    later. Quoting a threshold from a single push time overstates it, so the
    sweep tests several phases and reports the worst.

    Sampling is not exhaustive: 4 samples per cycle once reported 0 failures
    for a force that does fail at an unsampled phase. 8 is the default; raise
    it with --phases if you need a tighter bound.

    Robustness also depends on how settled the gait is, not just phase - the
    same push that is survivable at t = 5 s can fell the robot at t = 3 s,
    while the gait is still converging. Pushes default to t = 5 s.
    """
    from controller import preset
    f = preset(stage).step_freq
    if f <= 0:
        return [push_time]
    T = 1.0 / f
    return [push_time + k * T / n_phases for k in range(n_phases)]


def sweep(stage, direction, forces, duration, window, push_time, model,
          n_phases):
    dx, dy = DIRS[direction]
    phases = push_phases(stage, push_time, n_phases)
    last_ok = 0
    for F in forces:
        results = []
        for t in phases:
            m = rollout(stage, duration=duration, settle=0.5, model=model,
                        push_force=(F * dx, F * dy), push_time=t,
                        push_window=window)
            results.append(m)
        ok = all(m["survived"] for m in results)
        n_ok = sum(m["survived"] for m in results)
        m0 = results[0]
        print(f"{stage:<7}{direction:<6}{F:>6.0f}{m0['push_impulse_Ns']:>8.1f}"
              f"{m0['push_delta_v_mps']:>9.3f}{n_ok:>4}/{len(phases)}"
              f"{str(ok):>8}", flush=True)
        if ok:
            last_ok = F
        else:
            return last_ok, F
    return last_ok, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default=None, choices=list(PRESETS))
    ap.add_argument("--dir", default=None, choices=list(DIRS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--window", type=float, default=0.1, help="push length (s)")
    ap.add_argument("--push-time", type=float, default=5.0)
    ap.add_argument("--phases", type=int, default=8,
                    help="push times spread across one gait cycle. Survival "
                         "depends on gait phase, so the threshold reported is "
                         "the worst over all of them.")
    ap.add_argument("--forces", type=float, nargs="*",
                    default=[20, 40, 60, 80, 100, 140, 180, 240])
    ap.add_argument("--force", type=float, default=None,
                    help="run a single push of this size instead of a sweep")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--out", default="push_results.json")
    a = ap.parse_args()

    if a.view or a.force is not None:
        F = a.force if a.force is not None else 60.0
        d = DIRS[a.dir or "fwd"]
        stage = a.gait or "walk"
        if a.view:
            # hand off to run_demo's viewer loop with a push injected
            print("viewing a single push is easiest via run_demo plus a "
                  "manual nudge; running headless instead and reporting "
                  "numbers.")
        m = rollout(stage, duration=a.duration, model=a.model,
                    push_force=(F * d[0], F * d[1]),
                    push_time=a.push_time, push_window=a.window)
        print(json.dumps({k: m[k] for k in
                          ("survived", "duration_s", "distance_x_m",
                           "lateral_drift_y_m", "tilt_max_deg",
                           "push_force_N", "push_impulse_Ns",
                           "push_delta_v_mps")}, indent=2))
        return

    gaits = [a.gait] if a.gait else ["stand", "walk", "human"]
    dirs = [a.dir] if a.dir else ["fwd", "lat", "back"]

    print(f"push window {a.window} s, from t = {a.push_time} s, at "
          f"{a.phases} phases across one gait cycle\n")
    print(f"{'gait':<7}{'dir':<6}{'N':>6}{'N.s':>8}{'dv m/s':>9}"
          f"{'phases':>8}{'all ok':>8}")
    results = {}
    for g in gaits:
        for d in dirs:
            ok, failed = sweep(g, d, a.forces, a.duration, a.window,
                               a.push_time, a.model, a.phases)
            results[f"{g}_{d}"] = {"max_survived_N": ok,
                                   "first_failed_N": failed,
                                   "max_survived_Ns": round(ok * a.window, 2)}
            print()

    print("summary - largest push survived at EVERY gait phase "
          f"({a.window} s window):")
    for k, v in results.items():
        print(f"  {k:<14} {v['max_survived_N']:>5.0f} N "
              f"({v['max_survived_Ns']:.1f} N s)")
    json.dump({"window_s": a.window, "results": results},
              open(a.out, "w"), indent=2)
    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
