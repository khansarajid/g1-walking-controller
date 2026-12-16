"""Compare Raibert and capture-point foot placement under pushes.

    python tuning/push_study.py              # run the sweep and plot
    python tuning/push_study.py --plot-only

The diagnostic that motivated this: under a push that nearly felled it, the
Raibert law moved the foot by 0.031 m out of a +/-0.30 m range. It corrects
proportionally to velocity error and has no model of where the centre of mass
is actually heading, so it under-reacts.

Capture-point placement propagates the divergent component of motion to the
scheduled touchdown:

    omega  = sqrt(g / z_com)
    xi     = x_com + v_com / omega
    xi_TD  = p_stance + (xi - p_stance) * exp(omega * t_rem)
    p_next = xi_TD - b

so a bigger push automatically demands a bigger step.

Expected signature, and what the plot shows: the Raibert curve is nearly flat
and then the robot falls; the capture-point curve rises with the disturbance
until it hits the reachable limit.
"""
import json
import os
import sys

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller import G1, WalkController, preset          # noqa: E402
from controller.metrics import LocomotionMetrics           # noqa: E402

FORCES = [0, 20, 40, 60, 80, 100, 120]
PHASES = 4
CP_OFFSET = 0.06
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "push_study.json")
OUT_PNG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "media", "push_response.png")


def one(force, use_cp, t_push, duration=12.0):
    robot = G1(None)
    p = preset("walk")
    p.use_capture_point, p.cp_offset = use_cp, CP_OFFSET
    ctrl = WalkController(robot, p)
    q0 = ctrl.initial_pose()
    robot.reset(q=q0, height=ctrl.initial_height())
    robot.settle(q0, 0.5)
    met = LocomotionMetrics(robot.model, robot.data)
    dt = robot.model.opt.timestep
    dec = p.control_decimation
    on = int((t_push - 0.5) / dt)
    off = on + int(0.1 / dt)
    peak, target = 0.0, q0.copy()
    for i in range(int(duration / dt)):
        if i % dec == 0:
            target = ctrl.update(dt * dec)
            if i >= on:
                peak = max(peak, abs(ctrl.required_x))
        if i == on:
            robot.data.xfrc_applied[1, 0] = force
        elif i == off:
            robot.data.xfrc_applied[1, :3] = 0.0
        robot.data.ctrl[:] = target
        mujoco.mj_step(robot.model, robot.data)
        met.record()
        if met.fell_at is not None:
            break
    s = met.summary()
    return {"force_N": force, "capture_point": use_cp,
            "survived": bool(s["survived"]), "peak_placement_m": peak,
            "distance_m": s["distance_x_m"]}


def run():
    T = 1.0 / preset("walk").step_freq
    rows = []
    print(f"{'law':<14}{'N':>5}{'surv/4':>8}{'peak placement':>16}")
    for use_cp in (False, True):
        for F in FORCES:
            r = [one(F, use_cp, 5.0 + k * T / PHASES) for k in range(PHASES)]
            n_ok = sum(x["survived"] for x in r)
            peak = max(x["peak_placement_m"] for x in r)
            rows.append({"force_N": F, "capture_point": use_cp,
                         "n_survived": n_ok, "n_phases": PHASES,
                         "peak_placement_m": peak})
            print(f"{'capture-pt' if use_cp else 'raibert':<14}{F:>5}"
                  f"{n_ok:>5}/{PHASES}{peak:>16.3f}", flush=True)
    json.dump(rows, open(OUT_JSON, "w"), indent=2)
    return rows


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    style = {False: ("#c0392b", "o", "Raibert"),
             True: ("#2a9d5c", "s", "capture point")}

    for cp in (False, True):
        d = sorted([r for r in rows if r["capture_point"] == cp],
                   key=lambda r: r["force_N"])
        c, mk, lbl = style[cp]
        f = [r["force_N"] for r in d]
        ax1.plot(f, [r["peak_placement_m"] for r in d], marker=mk, color=c,
                 label=lbl, lw=2)
        ax2.plot(f, [100.0 * r["n_survived"] / r["n_phases"] for r in d],
                 marker=mk, color=c, label=lbl, lw=2)

    ax1.axhline(0.30, ls="--", color="0.4", lw=1.2)
    ax1.text(1, 0.305, "reachable limit (0.30 m)", fontsize=8, color="0.3")
    ax1.set_xlabel("push force (N), 0.1 s window")
    ax1.set_ylabel("peak foot placement commanded (m)")
    ax1.set_title("Raibert barely reacts; capture point\nscales with the "
                  "disturbance", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("push force (N), 0.1 s window")
    ax2.set_ylabel("gait phases survived (%)")
    ax2.set_ylim(-5, 105)
    ax2.set_title("Survival against push size", fontsize=10)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    fig.suptitle("Capture-point foot placement doubles the survivable push "
                 "by using the range it already had", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"plot -> {OUT_PNG}")


if __name__ == "__main__":
    if "--plot-only" in sys.argv and os.path.exists(OUT_JSON):
        plot(json.load(open(OUT_JSON)))
    else:
        plot(run())
