"""Does ground-scuffing explain the robustness gap between the two gaits?

    python tuning/clearance_study.py

`walk` commands 1.7 cm of swing clearance and its foot touches down at leg
phase 0.80 — it scuffs through the last fifth of every swing. `human` commands
8.2 cm, lands at phase 1.00, and survives twice the push (80 N vs 40 N).

Those two facts might be causally linked, or might both just follow from
`human` having stronger feedback gains. This sweeps `walk`'s step height and
measures, for each value: whether it still walks, where the foot actually
lands, and how big a push it survives at every gait phase.

If scuffing is the cause, the push threshold should climb with clearance. If
it is the gains, raising clearance alone will change little.
"""
import json
import os
import sys

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller import G1, WalkController, preset                  # noqa: E402
from controller.metrics import LocomotionMetrics                   # noqa: E402
from controller.simulate import rollout                            # noqa: E402

HEIGHTS = [0.017, 0.030, 0.050, 0.082]
FORCES = [40, 60, 80, 100]
PHASES = 4
MIN_AIR_MS = 50.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "clearance_study.json")


def landing_phase(step_height, duration=15.0):
    """Median leg phase at genuine touchdown."""
    robot = G1(None)
    p = preset("walk")
    p.step_height = step_height
    ctrl = WalkController(robot, p)
    q0 = ctrl.initial_pose()
    robot.reset(q=q0, height=ctrl.initial_height())
    robot.settle(q0, 0.5)
    m, d = robot.model, robot.data
    dt = m.opt.timestep
    bid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                f"{s}_ankle_roll_link")
           for s in ("left", "right")}
    prev = {s: False for s in bid}
    air = {s: 0 for s in bid}
    phases = []
    met = LocomotionMetrics(m, d)
    target = q0.copy()
    for i in range(int(duration / dt)):
        if i % p.control_decimation == 0:
            target = ctrl.update(dt * p.control_decimation)
        d.ctrl[:] = target
        mujoco.mj_step(m, d)
        met.record()
        if met.fell_at is not None:
            break
        touch = {s: False for s in bid}
        for c in range(d.ncon):
            con = d.contact[c]
            for b in (m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]):
                for s, v in bid.items():
                    if b == v:
                        touch[s] = True
        for s in bid:
            if touch[s] and not prev[s] and air[s] * dt * 1000 >= MIN_AIR_MS:
                phases.append(ctrl.clock.leg_phase(s))
            air[s] = 0 if touch[s] else air[s] + 1
            prev[s] = touch[s]
    return (float(np.median(phases)) if phases else float("nan"),
            met.summary())


def push_threshold(step_height):
    T = 1.0 / preset("walk").step_freq
    best = 0
    for F in FORCES:
        ok = True
        for k in range(PHASES):
            p = preset("walk")
            p.step_height = step_height
            m = rollout(params=p, duration=12.0, push_force=(F, 0),
                        push_time=5.0 + k * T / PHASES, push_window=0.1)
            if not m["survived"]:
                ok = False
                break
        if ok:
            best = F
        else:
            break
    return best


def main():
    rows = []
    print(f"{'clearance':>10}{'walks':>7}{'dx':>7}{'land phase':>12}"
          f"{'push N':>8}")
    for h in HEIGHTS:
        ph, s = landing_phase(h)
        thr = push_threshold(h) if s["survived"] else 0
        rows.append({"step_height": h, "survived": bool(s["survived"]),
                     "distance_m": s["distance_x_m"],
                     "landing_phase": ph, "push_threshold_N": thr})
        print(f"{h:>10.3f}{str(s['survived']):>7}{s['distance_x_m']:>7.2f}"
              f"{ph:>12.2f}{thr:>8}", flush=True)
    json.dump(rows, open(OUT, "w"), indent=2)
    print(f"\n-> {OUT}")
    print("\nhuman, for reference: clearance 0.082, lands at 1.00, "
          "survives 80 N")


if __name__ == "__main__":
    main()
