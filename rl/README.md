# RL stage — learned walking policy

The classical controller in this repo reaches 0.21 m/s and gets its forward
motion from **foot slip** rather than push-off (see `PROJECT.md`, finding 5).
This folder trains a learned policy to beat it.

## `train_g1_colab.ipynb`

A self-contained Google Colab notebook. Nothing is installed locally — no GPU
needed on your own machine.

1. Open <https://colab.research.google.com> → **File → Upload notebook** →
   pick `train_g1_colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.** This is the free tier.
3. **Runtime → Run all.**

It trains `G1JoystickFlatTerrain` from
[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) with
Brax PPO on MJX — thousands of simulations in parallel on the GPU (8192 envs
on a T4). `QUICK = True` in cell 5 keeps the first run short; the full
schedule takes several hours on a T4.

### Why the install cell looks strange

MuJoCo Playground was rewritten in 2026 on top of `reaf-sim` and MuJoCo Warp.
The current `playground>=1.0` on PyPI has **no locomotion tasks and no
`registry`** — its task list is manipulation, teleop, sysid, whole-body and
agentic only. `from mujoco_playground import registry` raises `ImportError`
against it.

The JAX/MJX environments from the RSS 2025 release, which are the ones holding
`G1JoystickFlatTerrain`, still live in the repo under `rss2025/` but are no
longer published to PyPI after `playground==0.2.0`. So the notebook installs
that subdirectory straight from GitHub:

```bash
pip uninstall -y playground
pip install "git+https://github.com/google-deepmind/mujoco_playground.git#subdirectory=rss2025"
```

That package needs Python ≥3.12; Colab is on 3.13, so it is fine.

The notebook checkpoints to `/content/ckpt` at every evaluation and downloads
the final policy in cell 7. **Colab deletes the machine on disconnect, so run
that cell before closing the tab.**

## Why this environment specifically

`G1JoystickFlatTerrain` is a velocity-command walker — the same interface as
`vx_cmd` here — and its reward config contains `feet_slip: -0.25`, an explicit
**foot-slip penalty** (confirmed by printing the config in cell 4). That makes it
a direct test of this project's central finding: if the learned policy walks
without the stance foot sliding, the diagnosis of the classical controller was
correct.

## What to bring back

Cell 8 prints achieved speed, for the line next to the baseline's 0.21 m/s.
Cell 9 renders a video — the thing to look at is **whether the stance foot
slides**.

## Relation to `residual/`

`residual/` is the CPU-only fallback: a ~780-parameter network trained with an
Evolution Strategy that outputs *corrections* to this controller's leg
targets, zero-initialised so it starts out reproducing the baseline exactly.
It needs no GPU but is bounded by the baseline's architecture — it cannot add
a push-off that the baseline has no mechanism for. The Colab route replaces
the controller rather than patching it, which is why it is the one expected to
actually walk.
