"""Measure the stride-vs-stability trade-off, and plot it.

    python tuning/stride_study.py              # run the sweep and plot
    python tuning/stride_study.py --plot-only  # re-plot from saved data

This is the experiment behind the repo's main finding. It sweeps the Raibert
feedback gain `k_vx` and the independent `step_length` parameter, recording for
each combination whether the robot stayed upright and how long its stride was.

The result: every configuration that survives has short steps. The feedback
term that keeps the robot balanced is the same term that caps the stride.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller import preset                       # noqa: E402
from controller.simulate import rollout             # noqa: E402

K_VX = [0.0, 0.05, 0.10, 0.15, 0.216, 0.28]
STEP_LEN = [0.0, 0.10, 0.20, 0.35]
DURATION = 15.0
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "stride_study.json")
OUT_PNG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "media", "stride_saturation.png")


def run():
    rows = []
    print(f"{'k_vx':>7}{'step_len':>10}{'surv':>6}{'stride':>9}"
          f"{'speed':>8}{'dx':>8}")
    for k in K_VX:
        for sl in STEP_LEN:
            p = preset("human")
            p.k_vx, p.step_length = k, sl
            m = rollout(params=p, duration=DURATION)
            rows.append({"k_vx": k, "step_length": sl,
                         "survived": bool(m["survived"]),
                         "stride_m": m["stride_length_m"],
                         "speed_mps": m["mean_speed_mps"],
                         "distance_m": m["distance_x_m"]})
            print(f"{k:>7.3f}{sl:>10.2f}{str(m['survived']):>6}"
                  f"{m['stride_length_m']:>9.3f}{m['mean_speed_mps']:>8.3f}"
                  f"{m['distance_x_m']:>8.2f}", flush=True)
    json.dump(rows, open(OUT_JSON, "w"), indent=2)
    print(f"\ndata -> {OUT_JSON}")
    return rows


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # --- left: stride and survival vs feedback gain, at step_length = 0 ---
    base = sorted([r for r in rows if r["step_length"] == 0.0],
                  key=lambda r: r["k_vx"])
    ks = [r["k_vx"] for r in base]
    st = [r["stride_m"] for r in base]
    ok = [r["survived"] for r in base]

    ax1.plot(ks, st, "-", color="0.65", zorder=1, lw=1.5)
    ax1.scatter([k for k, o in zip(ks, ok) if o],
                [s for s, o in zip(st, ok) if o],
                s=95, c="#2a9d5c", marker="o", zorder=3,
                label="stays upright", edgecolors="white", linewidths=1.2)
    ax1.scatter([k for k, o in zip(ks, ok) if not o],
                [s for s, o in zip(st, ok) if not o],
                s=130, c="#c0392b", marker="X", zorder=3, label="falls over")
    ax1.set_xlabel(r"Raibert feedback gain  $k_{vx}$")
    ax1.set_ylabel("stride length (m)")
    ax1.set_title("Weaker feedback gives longer strides —\n"
                  "and the robot falls over", fontsize=10)
    ax1.legend(fontsize=8, loc="best")
    ax1.grid(alpha=0.3)

    # --- right: stride over the whole grid, survivors marked ------------
    # Showing stride for EVERY cell (not just survivors) is the point: the
    # cells that fall over are the ones with the LONGER strides.
    grid = np.full((len(STEP_LEN), len(K_VX)), np.nan)
    for r in rows:
        i, j = STEP_LEN.index(r["step_length"]), K_VX.index(r["k_vx"])
        grid[i, j] = max(r["stride_m"], 0.0)
    im = ax2.imshow(grid, origin="lower", aspect="auto", cmap="viridis",
                    vmin=0.0, vmax=0.10)
    ax2.set_xticks(range(len(K_VX)))
    ax2.set_xticklabels([f"{k:g}" for k in K_VX])
    ax2.set_yticks(range(len(STEP_LEN)))
    ax2.set_yticklabels([f"{s:g}" for s in STEP_LEN])
    ax2.set_xlabel(r"$k_{vx}$")
    ax2.set_ylabel("commanded step_length (m)")
    ax2.set_title("Stride over the whole grid\n"
                  "green ring = stayed upright, × = fell over", fontsize=10)
    for r in rows:
        i, j = STEP_LEN.index(r["step_length"]), K_VX.index(r["k_vx"])
        ax2.text(j, i - 0.26, f"{max(r['stride_m'], 0):.3f}", ha="center",
                 va="center", color="white", fontsize=7)
        if r["survived"]:
            ax2.scatter([j], [i + 0.12], s=190, facecolors="none",
                        edgecolors="#39ff88", linewidths=2.4)
        else:
            ax2.text(j, i + 0.12, "×", ha="center", va="center",
                     color="#ff6b6b", fontsize=15, fontweight="bold")
    fig.colorbar(im, ax=ax2, label="stride (m)")

    fig.suptitle("Stride saturation: the feedback that keeps the G1 upright "
                 "also caps its step length", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"plot -> {OUT_PNG}")


if __name__ == "__main__":
    if "--plot-only" in sys.argv and os.path.exists(OUT_JSON):
        plot(json.load(open(OUT_JSON)))
    else:
        plot(run())
