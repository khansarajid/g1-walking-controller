# Residual policy — work in progress

A small network (35 inputs → 16 hidden → 12 outputs, ~780 parameters) that
outputs **corrections** to the 12 leg joint targets the gait controller already
produces. The arms and waist stay under the baseline controller.

```bash
python residual/train.py --iters 200 --pop 16 --workers 12
```

## Why residual, and why an Evolution Strategy

Learning 29 joint targets from scratch needs millions of timesteps and a GPU.
Correcting a controller that already walks is a far smaller problem, which is
what makes it feasible on a laptop CPU.

The output layer is **initialised to zero**, so at iteration 0 the residual is
exactly zero and the policy reproduces the baseline gait bit-for-bit (verified).
Any improvement reported is improvement over the hand-tuned controller.

Training uses an **Evolution Strategy** (Salimans et al., 2017), not PPO: no
value function, no policy gradient. ES was chosen because the fitness is a
whole non-differentiable episode, it parallelises perfectly across CPU cores,
and it needs no deep-learning framework — numpy only.

## What is verified, and what is not

A 12-iteration run on 2 cores took the score from **10.99 to 15.02**, stride
0.051 → 0.060 m, speed 0.110 → 0.133 m/s. The machinery learns.

It has **not** been trained to convergence, and it has not yet beaten the
baseline on a long run. Two known issues:

- The mean score per generation is strongly negative: most perturbations fall
  over, because this gait is marginal. `sigma` was reduced from 0.05 to 0.02
  and `MAX_RESIDUAL` from 0.20 to 0.15 rad in response.
- A population of 4–6 is far too small for ~780 parameters; the update
  direction is mostly noise. Use `--pop 16` or more and hundreds of iterations.

## What it is expected to fix

The repo's main finding is that stride length is capped by the Raibert velocity
feedback, and that a **fixed** gait clock cannot escape this: taking a longer
step means adapting *when* the next foot lands. A policy that sees the robot's
state can modulate the targets within a step, which is the mechanism a fixed
clock lacks. Whether ~780 parameters and a bounded residual are enough is an
open question, not a claim.
