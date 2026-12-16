"""Log the gait phase at every detected foot contact.

    python tuning/contact_study.py

Event-based phase reset fells the robot during normal walking, which almost
always means the detector is accepting contacts that are not touchdowns. This
measures that directly rather than guessing: every rising edge of foot contact
is recorded with

    the gait phase at which it happened
    whether the foot was moving down or up
    how long the foot had been airborne beforehand

A legitimate touchdown for the left foot is at phase 0.0 and for the right at
0.5. Detections elsewhere - especially 0.1 to 0.3 - are liftoff bounce or toe
scuff, and resetting on those swaps the leg roles mid-swing.
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller import G1, WalkController, preset                  # noqa: E402
from controller.metrics import LocomotionMetrics                   # noqa: E402

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "contact_study.json")
OUT_PNG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "media", "contact_phases.png")


def collect(gait="walk", duration=20.0):
    robot = G1(None)
    p = preset(gait)
    ctrl = WalkController(robot, p)
    q0 = ctrl.initial_pose()
    robot.reset(q=q0, height=ctrl.initial_height())
    robot.settle(q0, 0.5)

    m, d = robot.model, robot.data
    dt = m.opt.timestep
    dec = p.control_decimation
    bid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                f"{s}_ankle_roll_link")
           for s in ("left", "right")}
    sid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot")
           for s in ("left", "right")}

    prev = {"left": False, "right": False}
    air = {"left": 0, "right": 0}
    z_prev = {s: d.site_xpos[sid[s]][2] for s in sid}
    events = []
    met = LocomotionMetrics(m, d)

    target = q0.copy()
    for i in range(int(duration / dt)):
        if i % dec == 0:
            target = ctrl.update(dt * dec)
        d.ctrl[:] = target
        mujoco.mj_step(m, d)
        met.record()
        if met.fell_at is not None:
            break

        touching = {s: False for s in bid}
        for c in range(d.ncon):
            con = d.contact[c]
            for b in (m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]):
                for s, v in bid.items():
                    if b == v:
                        touching[s] = True

        for s in ("left", "right"):
            z = d.site_xpos[sid[s]][2]
            vz = (z - z_prev[s]) / dt
            z_prev[s] = z
            if touching[s] and not prev[s]:
                events.append({
                    "side": s,
                    "phase": float(ctrl.clock.leg_phase(s)),
                    "descending": bool(vz < 0),
                    "vz": float(vz),
                    "airborne_ms": air[s] * dt * 1000.0,
                    "t": float(d.time),
                })
            air[s] = 0 if touching[s] else air[s] + 1
            prev[s] = touching[s]
    return events, p


def main():
    gait = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "walk"
    events, p = collect(gait)
    print(f"gait: {gait}")
    print(f"{len(events)} contact rising-edges in 20 s of walking "
          f"(duty = {p.duty:.2f}, so a real touchdown is at leg-phase 0.00)\n")

    bins = Counter()
    for e in events:
        bins[round(e["phase"] * 10) / 10] += 1
    print(f"{'leg-phase':>10}{'count':>7}{'descending':>12}{'median air ms':>15}")
    for ph in sorted(bins):
        grp = [e for e in events if round(e["phase"] * 10) / 10 == ph]
        desc = sum(e["descending"] for e in grp)
        air = np.median([e["airborne_ms"] for e in grp])
        print(f"{ph:>10.1f}{len(grp):>7}{desc:>7}/{len(grp):<4}{air:>15.0f}")

    real = [e for e in events if e["phase"] < 0.05 or e["phase"] > 0.95]
    false = [e for e in events if 0.05 <= e["phase"] <= 0.95]
    print(f"\nnear phase 0 (plausible touchdowns): {len(real)}")
    print(f"elsewhere  (suspect)              : {len(false)}")
    if false:
        print(f"  of those, {sum(e['descending'] for e in false)} were "
              f"descending and {sum(not e['descending'] for e in false)} "
              f"ascending")
        print(f"  median airborne time before contact: "
              f"{np.median([e['airborne_ms'] for e in false]):.0f} ms "
              f"(real touchdowns: "
              f"{np.median([e['airborne_ms'] for e in real]):.0f} ms)")

    json.dump(events, open(OUT_JSON, "w"), indent=2)
    print(f"\nevents -> {OUT_JSON}")

    plot_both()


def plot_both(min_air_ms=50.0):
    """Both gaits, raw detections next to genuine touchdowns."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    data = {}
    for gait in ("walk", "human"):
        ev, prm = collect(gait)
        data[gait] = (ev, prm)
        print(f"{gait}: {len(ev)} raw detections, "
              f"{sum(e['airborne_ms'] >= min_air_ms for e in ev)} genuine")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    cols = {"walk": "#c0392b", "human": "#2a9d5c"}
    for gait, (ev, prm) in data.items():
        raw = [e["phase"] for e in ev]
        real = [e["phase"] for e in ev if e["airborne_ms"] >= min_air_ms]
        lbl = f"{gait} ({prm.step_height*100:.1f} cm commanded clearance)"
        ax1.hist(raw, bins=20, range=(0, 1), alpha=0.55,
                 color=cols[gait], label=lbl)
        ax2.hist(real, bins=20, range=(0, 1), alpha=0.55,
                 color=cols[gait], label=lbl)

    for ax, title in ((ax1, "Every contact detection\n(chatter included)"),
                      (ax2, f"Genuine touchdowns only\n"
                            f"(airborne >= {min_air_ms:.0f} ms first)")):
        ax.axvline(0.0, ls="--", color="0.35")
        ax.axvline(1.0, ls="--", color="0.35")
        ax.set_xlabel("leg phase at contact (0 and 1 = scheduled touchdown)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    ax1.set_ylabel("count")
    fig.suptitle("'walk' lands a fifth of a cycle early - which is why "
                 "resetting the clock to the schedule felled it", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"plot   -> {OUT_PNG}")


if __name__ == "__main__":
    main()
