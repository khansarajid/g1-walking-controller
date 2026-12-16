# Training the G1 with mjlab on a Kaggle T4

Replaces the Playground / JAX / Brax route in `train_g1_colab.ipynb`, which
is broken against current library versions (see `README.md` in this folder).
[mjlab](https://github.com/mujocolab/mjlab) runs its physics on MuJoCo Warp
and ships a G1 velocity-tracking task.

## 0. Hardware check — do this first

mjlab needs **Turing or newer** and driver **580+** (or 525+ with the
`cu126` extra). Kaggle offers both T4 and P100: **a T4 is Turing, a P100 is
not.** Pick T4 ×2 or T4 ×1 in the accelerator menu, never P100.

```bash
nvidia-smi
```

Confirm the name says **Tesla T4** and the driver is 580+ before anything
else. This is the single cheapest check in the whole process.

## 1. Weights & Biases first, training second

Checkpoints upload to W&B as they are written, which is the fix for the
failure that lost the last trained policy (Colab died, Drive mount had
failed, nothing survived).

```bash
pip install -q wandb
wandb login          # paste your API key from wandb.ai/authorize
```

Do not start a long run before this works.

## 2. Install

```bash
git clone https://github.com/mujocolab/mjlab.git && cd mjlab
```

## 3. Short run, then prove the resume works

A 100-iteration run exists to test the plumbing, not to produce a walker.

```bash
uv run train Mjlab-Velocity-Flat-Unitree-G1 \
  --env.scene.num-envs 2048 \
  --agent.max-iterations 100
```

Then, in a **fresh session**, resume it:

```bash
uv run train Mjlab-Velocity-Flat-Unitree-G1 \
  --env.scene.num-envs 2048 \
  --agent.resume True \
  --wandb-run-path YOUR_NAME/mjlab/RUN_ID
```

**Only start the long run once the resume has worked.** Every previous
attempt at this project died mid-run; resume is what makes that survivable.

When it resumes, check that the **velocity curriculum has not reset** — see
below for why that matters.

## 4. Two settings to change, in this order

### Foot slip

The default weight is **−0.1**:

```python
"foot_slip": RewardTermCfg(func=mdp.feet_slip, weight=-0.1, ...)
```

Train a baseline at the default **first**, then measure slip with the
harness in step 5. Only raise it if the policy skates: try **−0.25**, then
**−0.5**. Raising it pre-emptively confounds the comparison — the point is
to find out what weight is needed, not to assume one.

### Speed

Forward commands are curriculum-staged by *environment step*:

| stage | step | `lin_vel_x` |
|---|---|---|
| 0 | 0 | (−1.0, 1.0) |
| 1 | 5000 × 24 | (−1.5, 2.0) |
| 2 | 10000 × 24 | (−2.0, 3.0) |

So a **1.2 m/s** target is outside the starting range and only becomes
reachable after stage 1. Either run past 5000 iterations, or widen the
initial range. **Confirm after every resume that the curriculum stage
carried over** — if the step counter restarts, the policy silently drops
back to a ≤1.0 m/s command range.

## 5. Judge it with this project's own harness

mjlab already covers part of the realism gap: foot friction is randomised
over **0.3–1.2**, the robot is shoved on an interval, and observations carry
noise. That does not remove the need to test it the way this controller was
tested.

Evaluate at **μ = 0.6 and μ = 1.0**, from several start states, with at
least **8 push phases** — the project learned the hard way that 4 phases
miss failures, and that the worst case is the only honest number.

Pass marks:

| check | target | this controller |
|---|---|---|
| stance-foot slip | **< 5%** of distance | 86% |
| drift at zero command, 20 s | **< 0.1 m** | 1.18 m |
| speed error at 0.4 / 0.8 / 1.2 m/s | **within 10%** | command has ~no authority |
| lateral drift | **< 5%** of forward distance | — |

The slip and zero-command-drift rows are the ones that decide whether the
skating diagnosis is answered.

## Why not keep patching the model-based controller

Sections 1, 2 and 5 of the problem list in `PROJECT.md` — no propulsion
mechanism, the symptoms that follow from it, and the broken RL toolchain —
largely disappear on this route. The classical controller stays as a
measured baseline to beat, not as the thing being fixed.
