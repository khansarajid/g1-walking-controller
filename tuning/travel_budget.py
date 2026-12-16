"""Where does the forward travel actually come from?

    python tuning/travel_budget.py

Three different closed-form speed models all gave wrong predictions, which
means the assumption underneath them is wrong. Rather than write a fourth,
this measures the budget directly, in world coordinates, per gait cycle:

    single support   pelvis travel while one foot is planted
    double support   pelvis travel while both are planted, with conflicting
                     commanded sweeps
    stance slip      how far a planted foot actually moves. Any slip breaks
                     every "the body advances 2*half_x per cycle" model.
    landing error    where the swing foot touches down, against its target

Those have to sum to the measured displacement, so the breakdown shows which
assumption fails and which terms respond to the speed command. A term that
changes with vx_cmd is a speed authority; one that does not is dead weight.

Worth knowing while reading this: in `walk_cp` the capture point places only
the SWING foot. The stance sweep still uses the Raibert `half_x`, so there
are two placement laws running at once and they need not agree.
"""
import json
import os
import sys

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller import G1, WalkController, preset, balance          # noqa: E402
from controller.metrics import LocomotionMetrics                    # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "travel_budget.json")


def budget(gait, v_cmd, period=None, duration=16.0, warmup=4.0):
    r = G1(None)
    p = preset(gait)
    p.vx_cmd = v_cmd
    if period:
        p.step_freq = 1.0 / period
    ctrl = WalkController(r, p)
    q0 = ctrl.initial_pose()
    r.reset(q=q0, height=ctrl.initial_height())
    r.settle(q0, 0.5)

    m, d = r.model, r.data
    dt = m.opt.timestep
    met = LocomotionMetrics(m, d)
    sid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot")
           for s in ("left", "right")}
    bid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                f"{s}_ankle_roll_link")
           for s in ("left", "right")}

    acc = {"single": 0.0, "double": 0.0, "flight": 0.0, "slip": 0.0}
    pelvis_prev = float(d.xpos[1][0])
    foot_prev = {s: float(d.site_xpos[sid[s]][0]) for s in sid}
    t0 = None
    x_start = 0.0

    target = q0.copy()
    for i in range(int(duration / dt)):
        if i % p.control_decimation == 0:
            target = ctrl.update(dt * p.control_decimation)
        d.ctrl[:] = target
        mujoco.mj_step(m, d)
        met.record()
        if met.fell_at is not None:
            break

        touch = {}
        for s in ("left", "right"):
            touch[s] = any(bid[s] in (m.geom_bodyid[d.contact[c].geom1],
                                      m.geom_bodyid[d.contact[c].geom2])
                           for c in range(d.ncon))

        if d.time - 0.5 > warmup:
            if t0 is None:
                t0, x_start = d.time, float(d.xpos[1][0])
                pelvis_prev = x_start
                foot_prev = {s: float(d.site_xpos[sid[s]][0]) for s in sid}
            px = float(d.xpos[1][0])
            dx = px - pelvis_prev
            pelvis_prev = px
            n = sum(touch.values())
            acc["single" if n == 1 else "double" if n == 2 else "flight"] += dx
            # a planted foot should not move
            for s in ("left", "right"):
                fx = float(d.site_xpos[sid[s]][0])
                if touch[s]:
                    acc["slip"] += abs(fx - foot_prev[s])
                foot_prev[s] = fx

    s = met.summary()
    T = (d.time - t0) if t0 else 1.0
    total = float(d.xpos[1][0]) - x_start if t0 else 0.0
    return {
        "gait": gait, "v_cmd": v_cmd, "survived": bool(s["survived"]),
        "seconds": round(T, 2),
        "total_m": round(total, 3),
        "v_act": round(total / T, 4) if T > 0 else 0.0,
        "single_m": round(acc["single"], 3),
        "double_m": round(acc["double"], 3),
        "flight_m": round(acc["flight"], 3),
        "slip_m": round(acc["slip"], 3),
        "single_pct": round(100 * acc["single"] / total, 1) if abs(total) > 1e-6 else None,
        "double_pct": round(100 * acc["double"] / total, 1) if abs(total) > 1e-6 else None,
    }


def main():
    rows = []
    print(f"{'gait':<9}{'v_cmd':>6}{'surv':>6}{'v_act':>8}{'total':>8}"
          f"{'single':>9}{'double':>9}{'flight':>8}{'slip':>8}"
          f"{'single%':>9}{'double%':>9}")
    for gait, period in (("walk", 1.0 / 1.8917), ("walk_cp", None)):
        for v in (0.0, 0.2, 0.4):
            r = budget(gait, v, period)
            rows.append(r)
            print(f"{r['gait']:<9}{v:>6.1f}{str(r['survived']):>6}"
                  f"{r['v_act']:>8.3f}{r['total_m']:>8.3f}"
                  f"{r['single_m']:>9.3f}{r['double_m']:>9.3f}"
                  f"{r['flight_m']:>8.3f}{r['slip_m']:>8.3f}"
                  f"{str(r['single_pct']):>9}{str(r['double_pct']):>9}",
                  flush=True)
    json.dump(rows, open(OUT, "w"), indent=2)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
