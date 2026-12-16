"""What actually brakes forward speed? Instrumented sweep.

    python tuning/speed_study.py
    python tuning/speed_study.py --fixed-b    # the old constant DCM offset

Stride is `v * T`, so a fixed gait clock does NOT by itself cap speed: any
speed is reachable with a long enough step. The clock limits step *retiming*,
which matters for push recovery, not for steady walking. So the speed ceiling
needs its own explanation, and this measures the candidates rather than
assuming one.

Per cell, logged:

    v_cmd, v_act     commanded vs achieved
    v_eq             stride / cycle, a consistency check on v_act
    clamp_x, clamp_y fraction of control ticks where foot placement saturated
    fk_err           worst gap between the commanded foot position and where
                     the foot actually is, after joint clipping
    scuff            contacts per swing that follow < 50 ms of flight
    joint            worst joint-limit overshoot, and which joint
    torque           worst actuator torque as a fraction of the joint limit

The command is RAMPED, not stepped: a step input tests the transient, and the
question here is the steady-state ceiling.

Note on torque: the G1 Menagerie model DOES limit joint torque
(`actuatorfrcrange`: hip 88 N m, knee 139, ankle 50). An earlier version of
this file checked `actuator_forcerange` instead, which is (0, 0) = unset, and
wrongly concluded there were no torque limits at all.
"""
import json
import os
import sys

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller import G1, WalkController, preset                 # noqa: E402
from controller.ik import JOINT_NAMES, LEG                        # noqa: E402
from controller.metrics import LocomotionMetrics                  # noqa: E402

SPEEDS = [0.2, 0.4, 0.6, 0.8, 1.0]
PERIODS = [0.30, 0.40, 0.50, 0.60]
DURATION = 17.0
HOLD = 3.0          # s walking at the gait's design speed first
RAMP = 4.0          # s to ramp from the design speed to the target
SETTLE_AFTER = 9.0  # only measure speed after this time
AUTO_OFFSET = "--fixed-b" not in sys.argv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "speed_study.json" if AUTO_OFFSET
                   else "speed_study_fixedb.json")
PNG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "media", "speed_limit.png")


def one(v_cmd, period, base="walk_cp"):
    robot = G1(None)
    p = preset(base)
    v_nom = p.vx_cmd                     # the speed this gait was tuned at
    p.step_freq = 1.0 / period
    p.cp_auto_offset = AUTO_OFFSET
    ctrl = WalkController(robot, p)
    q0 = ctrl.initial_pose()
    robot.reset(q=q0, height=ctrl.initial_height())
    robot.settle(q0, 0.5)

    m, d = robot.model, robot.data
    met = LocomotionMetrics(m, d)
    dt = m.opt.timestep
    dec = p.control_decimation
    t0 = d.time

    leg_dofs = [6 + i for i in LEG["left"] + LEG["right"]]
    frc_lim = np.array([m.jnt_actfrcrange[i + 1][1]
                        for i in LEG["left"] + LEG["right"]])
    sid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot")
           for s in ("left", "right")}
    bid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                f"{s}_ankle_roll_link")
           for s in ("left", "right")}

    n_tick = n_cx = n_cy = 0
    fk_err = 0.0
    torque_frac = 0.0
    clip_vec = np.zeros(29)
    scuffs = 0
    swings = 0
    prev_touch = {s: False for s in sid}
    air = {s: 0 for s in sid}
    x0 = float(d.subtree_com[1][0])
    t_start = None

    target = q0.copy()
    for i in range(int(DURATION / dt)):
        # Ramp from the gait's DESIGN speed, not from zero. Commanding zero
        # tells the capture-point law to bring the robot to rest while the
        # clock keeps stepping, and it topples backwards - every cell failed
        # with v_act negative before this was fixed.
        el = d.time - t0
        f = 0.0 if el < HOLD else min(1.0, (el - HOLD) / RAMP)
        p.vx_cmd = v_nom + (v_cmd - v_nom) * f
        if i % dec == 0:
            target = ctrl.update(dt * dec)
            n_tick += 1
            if abs(ctrl.required_x) > p.cp_max - 1e-9:
                n_cx += 1
            if abs(getattr(ctrl, "required_y", 0.0)) > p.cp_max_y - 1e-9:
                n_cy += 1
            clip_vec = np.maximum(clip_vec, ctrl.clip_vec)
        d.ctrl[:] = target
        mujoco.mj_step(m, d)
        met.record()
        if met.fell_at is not None:
            break

        if el > SETTLE_AFTER:
            if t_start is None:
                t_start, x0 = d.time, float(d.subtree_com[1][0])
            # where the foot is, vs where it was told to be
            for s in ("left", "right"):
                want = ctrl.q[LEG[s]]
                have = d.qpos[7:7 + 29][LEG[s]]
                fk_err = max(fk_err, float(np.abs(want - have).max()))
            tf = np.abs(d.qfrc_actuator[leg_dofs]) / frc_lim
            torque_frac = max(torque_frac, float(tf.max()))

        for s in ("left", "right"):
            touch = any(bid[s] in (m.geom_bodyid[d.contact[c].geom1],
                                   m.geom_bodyid[d.contact[c].geom2])
                        for c in range(d.ncon))
            if touch and not prev_touch[s]:
                if air[s] * dt * 1000 < 50:
                    scuffs += 1
                else:
                    swings += 1
            air[s] = 0 if touch else air[s] + 1
            prev_touch[s] = touch

    s = met.summary(target_speed=v_cmd)
    v_act = ((float(d.subtree_com[1][0]) - x0) / (d.time - t_start)
             if t_start and d.time > t_start else s["mean_speed_mps"])
    v_eq = s["stride_length_m"] / period if period else 0.0
    j = int(np.argmax(clip_vec))
    return {
        "v_cmd": v_cmd, "period": period,
        "survived": bool(s["survived"]),
        "v_act": round(v_act, 4), "v_eq": round(v_eq, 4),
        "stride_m": s["stride_length_m"],
        "clamp_x": round(n_cx / max(n_tick, 1), 3),
        "clamp_y": round(n_cy / max(n_tick, 1), 3),
        "fk_err_rad": round(fk_err, 4),
        "torque_frac": round(torque_frac, 3),
        "scuff_per_swing": round(scuffs / max(swings, 1), 2),
        "worst_joint": JOINT_NAMES[j] if clip_vec[j] > 1e-3 else "-",
        "joint_over_deg": round(float(np.degrees(clip_vec[j])), 1),
    }


def classify(r):
    if not r["survived"]:
        if r["joint_over_deg"] > 1.0:
            return "joint"
        if r["torque_frac"] >= 0.99:
            return "torque"
        if max(r["clamp_x"], r["clamp_y"]) > 0.2:
            return "placement"
        return "balance"
    if r["v_act"] < 0.6 * r["v_cmd"]:
        return "slow"
    return "ok"


def main():
    rows = []
    print(f"DCM offset: {'analytic' if AUTO_OFFSET else 'fixed'}; "
          f"command ramped over {RAMP} s\n")
    print(f"{'vcmd':>5}{'T':>5}{'mode':>10}{'v_act':>7}{'v_eq':>7}"
          f"{'clmpX':>7}{'clmpY':>7}{'fkerr':>7}{'torq':>6}{'scuff':>6}"
          f"{'joint':>18}{'deg':>6}")
    for v in SPEEDS:
        for T in PERIODS:
            r = one(v, T)
            r["mode"] = classify(r)
            rows.append(r)
            print(f"{v:>5.1f}{T:>5.2f}{r['mode']:>10}{r['v_act']:>7.3f}"
                  f"{r['v_eq']:>7.3f}{r['clamp_x']:>7.2f}{r['clamp_y']:>7.2f}"
                  f"{r['fk_err_rad']:>7.3f}{r['torque_frac']:>6.2f}"
                  f"{r['scuff_per_swing']:>6.2f}{r['worst_joint']:>18}"
                  f"{r['joint_over_deg']:>6.1f}", flush=True)
    json.dump(rows, open(OUT, "w"), indent=2)
    print(f"\n-> {OUT}")
    ok = [r for r in rows if r["mode"] == "ok"]
    if ok:
        b = max(ok, key=lambda r: r["v_act"])
        print(f"fastest cell that tracks its command: {b['v_act']:.3f} m/s "
              f"(cmd {b['v_cmd']}, T {b['period']})")
    print(f"fastest achieved anywhere: "
          f"{max(r['v_act'] for r in rows):.3f} m/s")
    from collections import Counter
    print("modes:", dict(Counter(r["mode"] for r in rows)))


if __name__ == "__main__":
    main()
