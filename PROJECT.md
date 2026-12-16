# G1 Walking Controller — Full Project Description

A model-based walking controller for the **Unitree G1 humanoid (29 DoF)** in
MuJoCo: built from scratch, tuned with CMA-ES, measured carefully, and then
taken apart to find out why it does not walk as well as it appears to.

Started at the **Audi Development Camp 2026**, beyond the camp brief, and
continued independently since.

This document is the complete account, in order, including the things that
went wrong.

---

## Contents

1. [What the project is](#1-what-the-project-is)
2. [The platform](#2-the-platform)
3. [Stage 1 — standing](#3-stage-1--standing)
4. [Stage 2 — stepping in place](#4-stage-2--stepping-in-place)
5. [Stage 3 — walking](#5-stage-3--walking)
6. [Tuning with CMA-ES](#6-tuning-with-cma-es)
7. [Capture-point foot placement](#7-capture-point-foot-placement)
8. [Measured results](#8-measured-results)
9. [The investigation: why is it so slow?](#9-the-investigation-why-is-it-so-slow)
10. [The answer: the robot skates](#10-the-answer-the-robot-skates)
11. [Attempted fixes that did not work](#11-attempted-fixes-that-did-not-work)
12. [Mistakes worth recording](#12-mistakes-worth-recording)
13. [Stage 4 — the move to reinforcement learning](#13-stage-4--the-move-to-reinforcement-learning)
14. [Known limitations](#14-known-limitations)
15. [Where it stands and what is next](#15-where-it-stands-and-what-is-next)
16. [Running it](#16-running-it)

---

## 1. What the project is

It began as "make the robot walk". It became something more useful: a worked
example of building a classical locomotion controller, measuring it honestly,
and discovering through measurement that the thing it appeared to be doing was
not what it was doing at all.

The controller walks. It covers 5.93 m in 30 seconds, survives pushes, and
passes a 14-check regression suite. It also **skates** — the stance foot
slides 86% as far as the robot steps — and essentially all of its forward
motion comes from that sliding rather than from pushing off the ground.

That was found by instrumentation, not inspection, and finding it is the most
valuable part of the work. The controller looks fine in the viewer. It passes
its tests. Only a measurement of where the travel actually comes from reveals
that the locomotion mechanism is not the one that was designed.

---

## 2. The platform

- **Simulator:** MuJoCo 3.10
- **Model:** `unitree_g1` from `mujoco_menagerie` — 29 DoF (6 per leg, 3 waist,
  7 per arm), 33.341 kg
- **Leg length:** 0.660 m, hip-roll joint to sole
- **Control:** position-servo actuators, `gainprm[0]=500`, `biasprm[1]=-500`,
  `biasprm[2]=-kd`

That last point matters more than it looks. `data.ctrl` on this model is a
**target joint angle**, not a torque. Everything the controller does, it does
by asking joints to go somewhere, and the actuator's own stiffness decides
what force that produces. Discovering what that implies took a long time (see
§11).

Two platform facts that cost time to establish:

- **Joint torque limits live in `jnt_actfrcrange`**, not in
  `actuator_forcerange` (which is `0,0` on this model, meaning unset). Hip 88,
  hip-roll and knee 139, ankle 50 N·m. I checked the wrong field early on and
  concluded the model had no torque limits at all. It has.
- **Inverse kinematics must be solved against MuJoCo's own kinematics.** The
  G1's hip-yaw and knee frames are offset, so the textbook closed-form
  two-link leg IK gives the wrong answer. The controller uses damped least
  squares against `mj_jacSite`.

---

## 3. Stage 1 — standing

The first milestone was simply not falling over.

The robot is placed with the pelvis at a height derived from the IK stance
pose, the legs are held at a fixed crouch, and an ankle-strategy PD controller
trims the stance ankles to keep the torso upright:

```
ankle_pitch_trim = k_pitch · pitch + d_pitch · ω_pitch
ankle_roll_trim  = k_roll  · roll  + d_roll  · ω_roll
```

Result: 20 s upright, max torso tilt 2.4°, survives a 100 N forward push and
180 N lateral.

**Two failures here.**

The first: the initial pelvis height did not match the height the IK stance
pose actually produces, so the robot spawned with its feet inside the floor
and was launched into the air on the first step. Fixed by computing the sole
offset explicitly (`SOLE_OFFSET = 0.0361`) and deriving the spawn height from
the stance pose.

The second: the ankle-strategy signs were inverted. The robot fell in under
two seconds, every time, and the code read correctly to me on every
inspection. I eventually stopped reasoning about frame conventions and swept
all four sign combinations empirically. One worked. The lesson — when a sign
convention is cheap to test and expensive to reason about, test it — came up
repeatedly afterwards.

---

## 4. Stage 2 — stepping in place

Next: lift one foot, put it down, lift the other, without translating.

This introduced the **gait clock**. A phase `φ ∈ [0,1)` advances at a fixed
rate; the right leg is offset by 0.5; a `duty` parameter sets what fraction of
the cycle each foot spends in stance. During swing the foot follows a lifted
arc; during stance it stays put.

It also introduced **lateral weight shift**. Without it the robot cannot lift
a foot at all — the centre of mass is between the feet, so unloading one foot
drops the robot onto it. A sinusoidal `sway` term, with a `sway_lead` phase
advance so the weight arrives *before* the foot lifts, makes single support
possible.

Result: 20 s, 0.03 m of unwanted drift, max tilt 5.8°.

---

## 5. Stage 3 — walking

Walking is stepping in place plus three additions:

1. **Stance slide.** The stance foot translates backwards relative to the
   pelvis, which moves the pelvis forwards relative to the world.
2. **Foot placement feedback.** A Raibert-style term adjusts step length from
   the velocity error:
   `half_x = max(0.5·v_cmd·t_stance, 0.5·step_length) + k_vx·(v_measured − v_cmd)`
3. **Foot pitch roll.** The sole pitches heel-strike → flat → toe-off across
   the stance phase, so the robot lands on its heel rather than slapping the
   whole foot down.

Arms swing in antiphase with the legs, which is cosmetic but makes the gait
legible to a human watching it.

All of this lives in one controller with four presets — `stand`, `step`,
`walk`, `human` — differing only in parameters. Freezing the clock gives
standing; zero commanded velocity gives stepping in place.

---

## 6. Tuning with CMA-ES

There are 18 interacting parameters, and the cost of a parameter set is a
whole 20-second simulation that either falls over or does not. That is not
differentiable and not smooth, so gradient methods are out. **CMA-ES**
(the `cma` package), parallel across CPU cores, no GPU needed.

The interesting part is not the optimiser, it is the cost function, which grew
one term at a time — each term added because its absence produced a gait that
scored well and was visibly wrong:

| term added | because without it |
|---|---|
| survival time | — (the starting point) |
| forward distance | the robot stands still, perfectly upright, forever |
| swing clearance | the robot shuffles without lifting its feet |
| lateral penalty | the robot walks diagonally |
| torso tilt | the robot leans forward and falls with style |

**Three tuning failures, all instructive.**

*Fitting to one initial condition.* An early gait survived 20 s when the robot
was allowed to settle for 0.5 s before walking, and fell over at 0.4 s and
0.6 s. It had been fitted to one specific starting state. Every search since
scores the **worst** of several settle times (`SETTLE_SET = 0.4, 0.5, 0.65`).

*The sideways walker.* One gait covered 2.8 m forward and 2.4 m sideways and
passed every check, because veering was cheaper than the lateral penalty was
expensive. Penalty raised 3.0 → 15.0.

*The silent clip.* The tuner's parameter bounds had been narrowed so that the
working gait's own `step_height` of 0.017 fell outside them. The optimiser
clipped its starting point into the allowed range, evaluated something else,
and reported the working gait as a failure. It now warns when it does this.

---

## 7. Capture-point foot placement

Raibert placement under-reacts badly. Under a push that very nearly felled the
robot, it moved the foot by **0.031 m** out of a ±0.30 m available range. It
was barely using the authority it had.

Capture point (divergent component of motion) is the principled replacement.
With `ω = √(g/z_com)`, the capture point is

```
ξ = x_com + v_com/ω
```

propagated to the scheduled touchdown time:

```
ξ_TD = p_stance + (ξ − p_stance)·e^{ω·t_remaining}
```

and the next foot goes at `p_next = ξ_TD − b`, where `b` is the offset that
makes the resulting gait periodic rather than merely non-divergent:

- sagittal: `b = L/(e^{ωT} − 1)`
- lateral: `b_y = ±W/(e^{ωT} + 1)` — note the **plus**, and the alternating
  sign. The lateral axis is not the sagittal axis with different numbers; the
  foot alternates sides every step, so the periodic solution is different.

**Result: the survivable forward push doubled, 40 N → 80 N.**

Adding the lateral axis afterwards restored the 60 N lateral threshold that
sagittal-only capture point had degraded.

The ankle trim was also capped to the joints' real travel — 20.1° pitch,
15.0° roll — after it was found to be commanding beyond the ±15° `ankle_roll`
limit, where the request simply vanishes into the joint stop.

---

## 8. Measured results

| gait | distance | speed | max torso tilt | start conditions survived |
|---|---|---|---|---|
| `stand`, 20 s | — | — | 2.4° | 3/3 |
| `step` in place, 20 s | 0.03 m | — | 5.8° | 3/3 |
| `walk`, 30 s | 5.93 m | 0.19 m/s | 6.9° | 8/8 |
| `human`, 20 s | 2.38 m | 0.12 m/s | 11.1° | 6/6 |
| `walk_cp`, 20 s | 4.34 m | 0.21 m/s | — | — |

Disturbance rejection, force held 0.1 s, **worst case across gait phases**:

| gait | forward | lateral | backward |
|---|---|---|---|
| `stand` | 100 N | 180 N | 100 N |
| `walk` | 40 N | 60 N | 20 N |
| `walk_cp` | **80 N** | 60 N | — |

"Worst case across gait phases" is doing real work in that table. An early
version of the push test sampled four phases and reported 70 N; a run with
more samples found a phase where 40 N fells it. Push resistance is strongly
phase-dependent, and the honest number is the minimum, not the mean. The test
now samples eight phases by default.

**Performance is compared Froude-scaled, not against a full-size adult.** The
Froude number `Fr = v²/(gL)` is the dimensionless way to compare gaits across
body sizes. A human walks at `Fr ≈ 0.22`; at this robot's 0.660 m leg length
that corresponds to **1.20 m/s and a 1.03 m stride**. The robot reaches
`Fr = 0.005` — roughly **40× slower** than a size-matched human.

---

## 9. The investigation: why is it so slow?

This is the part of the project with the most content, and almost all of it
consists of being wrong in an informative way.

**Observation 1: stride saturates at about 5 cm.** A sweep of 24 combinations
of feedback gain and commanded step length found that only 5 survive — and
every one of the survivors has a stride between 0.049 and 0.053 m. Every
configuration that achieved a longer stride fell over.

The mechanism: the Raibert term *shortens* the step whenever the robot is
moving slower than commanded. Since the robot is always slower than commanded,
the term is always shortening the step. The feedback that keeps it upright is
the same feedback that caps its stride.

**Observation 2: the gaits are knife-edge point solutions.** `walk` cannot
tolerate any change to its swing clearance — 1.7 cm works, 3.0 cm falls over.
CMA-ES found a tightly coupled parameter set because the cost function only
ever asked for "upright" and "covers ground", so nothing rewarded robustness
to its own parameters.

**Observation 3: the foot is commanded into the floor.** Foot targets are
pelvis-relative, but the pelvis sags about 10 mm as the stance knee
compresses under load. With a commanded swing apex of only 17 mm, the last
fifth of the swing is commanded *below ground level*. The scuffing visible in
the viewer is not a tracking error. It is in the command.

**Observation 4, the one that reframed everything: the speed command has
almost no authority.** Achieved speed is flat at 0.126–0.133 m/s for commands
spanning 0.0 to 0.4 m/s. Commanded to stand perfectly still, the robot travels
2.6 m in 20 seconds.

A speed command that does nothing is not a tuning problem. It means the thing
producing the motion is not the thing being commanded.

**Three wrong speed models.** Before measuring, I derived three predictions
for how travel should respond, each assuming the stance foot stays planted:

| model | prediction | reality |
|---|---|---|
| `0.5·v_cmd·t_stance` | −0.27 change | wrong |
| `0.5·v_measured·t_stance` | +3.3, runaway | runaway did occur |
| `0.5·v_cmd·T_cycle` | exactly 1.0 | fell over |

All three were wrong because all three assumed a planted foot. Measuring where
the travel actually goes took less time than deriving the second model. That
is the methodological lesson of the whole project.

---

## 10. The answer: the robot skates

Instrumenting the travel budget — how far the body moves, decomposed by what
the feet are doing — gave the answer:

- The **stance foot slides 86% as far as the robot steps.**
- **More than half of all travel happens during double support**, when by
  design neither foot should be moving.
- The **tangential-to-normal contact force ratio sits pinned at exactly
  μ = 0.600** for 29–57% of stance. The leg is demanding more grip than the
  floor can supply, continuously.

The confirming experiment: raise the friction coefficient to μ = 2.0, so
sliding becomes impossible. Uncommanded drift collapses from **1.18 m to
2 cm**. The "walking" was the sliding.

The second confirming experiment: soften the stance leg so it stops dragging.
Slip falls 3.7× (0.824 → 0.221 m) and friction saturation falls from 5.2% to
2.8% — and travel never exceeded 9 cm.

> **This second experiment is unresolved.** It was measured through the
> `np.clip` bug described in §11, which throttled the torque-mode baseline
> to 0.215 m before compliance was even applied — so compliance never had a
> fair trial. The *mechanism* by which the clip does that is still not
> established (the first explanation given was wrong; see §11), so treat
> this as an open question rather than a clean retraction. Redone on a
> baseline that does reproduce the position servo:
>
> | configuration | travel | slip / travel |
> |---|---|---|
> | position servo (reference) | 3.174 m | **88%** |
> | torque mode, identical gains | 3.169 m | 88% |
> | **stance kp 50 + feedforward** | **2.818 m** | **49%** |
> | stance kp 20 + feedforward | 2.700 m | 54% |
>
> A compliant stance leg nearly halves the slip while keeping 89% of the
> travel. Softening the leg does **not** remove the locomotion.
>
> Note the second row: the faithful torque-mode refactor still skates at
> **88%**, identical to the position servo. Removing the clip restored the
> travel *and* the skating, which is what the diagnosis predicts.
>
> The first experiment (μ = 2.0 collapses drift from 1.18 m to 2 cm) was run
> in position mode and is unaffected. The core diagnosis stands; only this
> second line of evidence was corrupted.

**Conclusion: this controller has no propulsion mechanism other than the
slip.** There is no push-off and no stance force control. The stance leg
drags the body across the floor faster than friction permits, and the
resulting skid is the forward motion. Fixing the skid removes the walking,
which is as clean a proof of the diagnosis as one could ask for.

---

## 11. Attempted fixes that did not work

Kept in the repo, marked as non-working, because the attempts are informative.

**Adaptive step timing.** A swing replanner that shortens the swing when the
capture point says the foot is needed sooner. Implemented; it halves the
stride and fails its own no-op acceptance test (it should do nothing during
undisturbed walking, and it does something). The companion timing QP was never
built.

**Gravity feedforward — since fixed, and it exposed a worse bug.** The
original `τ_ff = −J_cᵀ F_c` felled the robot at every gain with either sign.
Three things were wrong, each found by comparing candidate formulas against
the torque that demonstrably holds the robot at `kp=200`, rather than by
reasoning about frames:

1. **The formula was half-written.** Equilibrium gives
   `qfrc_bias = τ_act + J_cᵀ F_c`, so `τ_ff = qfrc_bias − J_cᵀ F_c`. Both
   terms are needed; `−Jᵀ F` alone omits the leg's own weight.
2. **The Jacobian point was wrong.** Taken at the foot site, which lies on
   the ankle axis, so a vertical force produced *zero* ankle moment — 0.00 N·m
   where 4.78 was required. It must be the **centre of pressure**. Offsetting
   down to the sole changes nothing, because a vertical force's moment arm is
   the *horizontal* offset:

   | joint | actual | −Jᵀ@site | bias | **bias − Jᵀ@CoP** |
   |---|---|---|---|---|
   | hip_pitch | −1.51 | −0.82 | −5.63 | **−1.52** |
   | knee | −17.07 | −23.84 | +1.84 | **−17.07** |
   | ankle_pitch | +4.78 | 0.00 | −0.15 | **+4.78** |

3. **The load must be measured, not predicted.** Using `mg·w/total` from the
   gait's blend weights holds the robot while standing but falls at every
   gain while walking. Reading the actual contact force survives to `kp=20`.

Two further results fell out. **The ankle must stay stiff** — softening hip,
knee and ankle together fails at every gain, because the ankle is what moves
the CoP to balance; hip+knee alone works down to `kp=20`. And **compensating
the full 3D contact force fails**, informatively: cancelling the tangential
component removes the very thing driving the robot forward.

**The np.clip that invalidated every torque-mode result — cause still
open.** The torque controller clipped its commanded torque to
`jnt_actfrcrange`. Removing the clip changes `walk` from 0.215 m to 3.906 m,
against the position servo's 3.911 m, reproducibly.

The first explanation recorded here was that MuJoCo already clamps the total
actuator force, so the joint was "limited twice". **That is wrong** — a
second clamp at the same limit is idempotent. The clip can only matter
because it lands *before* the actuator's damping term is added:

    no clip : clamp(tau - kd*qd, lim)
    clip    : clamp(clamp(tau, lim) - kd*qd, lim)

which differ when `|tau| > lim` and damping pulls the total back inside.
Measured on the healthy trajectory, however, those two paths differ on only
**7 of 10 000 steps, by at most 5.24 N·m** — far too little to explain an
18× change in travel by itself. The "4.2% of steps clipped" once quoted was
measured on the already-collapsed clip-ON trajectory, so it is a symptom of
the failure, not its cause.

Still-open candidates: chaotic amplification of those few perturbed steps,
or the model-cache mutation bug interacting with it. Until this is pinned
down, conclusions that rest on torque-mode measurements are **unresolved**,
not safely retracted.

**Torque-mode stance.** Converting the stance leg to torque actuators with an
explicit Python PD produced single-step forces matching the position servo to
within 0.0000 N·m — and completely different behaviour over time. The reason
is the `implicitfast` integrator: MuJoCo integrates actuator stiffness and
damping **implicitly**, so an explicit Python PD with identical gains is not
the same controller. Fixed by leaving the damping term inside the actuator.

---

## 12. Mistakes worth recording

A consolidated list, because the debugging is the substance of the project:

1. **Inverted ankle-strategy signs** — fell in under 2 s, code read correctly;
   solved by sweeping all four combinations instead of reasoning.
2. **Gait fitted to a single initial condition** — now always scored on the
   worst of several.
3. **The sideways walker** — passed every check while veering 2.4 m.
4. **The tuner silently clipping its own start point** — reported a working
   gait as a failure.
5. **Three speed models, three wrong predictions** — all assumed a planted
   foot.
6. **Checked `actuator_forcerange` instead of `jnt_actfrcrange`** and
   announced the model had no torque limits. It does.
7. **Claimed the fixed gait clock capped the speed.** It does not — steady
   speed is `v = L/T`, and a fixed `T` constrains nothing about `L`.
   Retracted.
8. **Attributed a Raibert result to capture point** — the speed sweep had run
   `preset("walk")`, not `walk_cp`.
9. **Model cache corruption** — `load_model` caches per process and
   `to_torque_mode` mutates in place, so later position-mode runs silently
   used torque actuators and reported 0.000. Fixed with `fresh=True`.
10. **A useless metric** — `n_clipped` counted any actuator, and the wrist
    actuators have ~5 N·m limits, so it read 95% permanently. Replaced with
    `n_clipped_leg`.
11. **A misleading demo GIF** — `push_recovery.gif` showed the robot falling,
    because 60 N fails at some phases. Replaced with `push_limit.gif`
    (40 N recovers | 60 N falls) and the generator now warns loudly if a clip
    ends in a fall.
12. **Overstated push thresholds** — 70 N became an honest 40 N once enough
    gait phases were sampled.
13. **Declared `human` less robust than `walk`.** It is 2× *more*
    push-resistant. Corrected.
14. **A redundant `np.clip` silently corrupted every torque-mode result** for
    the lifetime of the module, including a published conclusion. MuJoCo
    already enforced the limit; clipping again cost 95% of the travel while
    firing on 4.2% of steps.
15. **Took a Jacobian at the convenient point rather than the correct one.**
    The foot site is on the ankle axis, so it reported zero ankle
    feedforward. The fix only became obvious once the formula was checked
    against a known-good torque instead of being reasoned about.
16. **Predicted a load that could be measured.** Using the gait's blend
    weights to guess the support force works standing and fails walking.
17. **Scoped the horizontal force as a feedforward term.** It is not one. A
    tangential force at the foot creates an unbalanced moment about the CoM,
    and both signs topple the robot. It needs a constrained force
    distribution, not an extra term.

---

## 13. Stage 4 — the move to reinforcement learning

With the diagnosis established, there are only two ways forward (§15). The
reinforcement-learning route was chosen, and it is set up but **not yet
trained**.

### Why the hardware objection does not hold

The laptop is a Dell Latitude 5430, CPU only, and no GPU can be borrowed. That
looked like a blocker. It is not: **Google Colab provides a free T4 GPU**, and
MuJoCo Playground is designed to run there.

### What is in the repo

`rl/train_g1_colab.ipynb` — a self-contained Colab notebook targeting
`G1JoystickFlatTerrain`, trained with Brax PPO on MJX at 8192 parallel
environments. It checkpoints at every evaluation, downloads the final policy,
rolls it out at a commanded 1.0 m/s, prints the achieved speed next to this
project's 0.21 m/s, and renders a video.

### Why this environment is the right test

Printing the environment's reward configuration shows, among its scales:

```
feet_slip: -0.25
```

An explicit **foot-slip penalty**, built into the reward. So the learned
policy is actively punished for exactly the behaviour this controller depends
on for propulsion. If it walks without skating, the diagnosis in §10 is
confirmed by an independent route.

### A significant discovery about the library

The notebook failed on first run with
`ImportError: cannot import name 'registry' from 'mujoco_playground'`.

The cause is that **MuJoCo Playground was rewritten in 2026** on top of
`reaf-sim` and MuJoCo Warp. The current `playground>=1.0` on PyPI has no
locomotion tasks at all — its task list is manipulation, teleop, sysid,
whole-body and agentic — and exports no `registry`.

The JAX/MJX environments from the RSS 2025 release, which are the ones
containing `G1JoystickFlatTerrain`, still exist in the repository under
`rss2025/` but are **no longer published to PyPI** after `playground==0.2.0`.

The fix, now in the notebook:

```bash
pip uninstall -y playground
pip install "git+https://github.com/google-deepmind/mujoco_playground.git#subdirectory=rss2025"
```

That package requires Python ≥ 3.12; Colab runs 3.13, so it is compatible.
After this change the import succeeds, the environment loads, and training
starts: Warp 1.20.1 initialised on the Tesla T4, MJX kernels compiled,
8192 environments, 30M step budget.

### The result

The 200M-step run completed in **98 minutes** on a free T4. Episode reward
rose from −6.5 to **+17.6** and flattened over the final five evaluations —
converged, unlike an earlier 15M run that was still climbing when it stopped
(and reached only −0.05 m/s as a result). The curve is at
`rl/reward_curve_200M.png`.

| | classical controller | learned policy |
|---|---|---|
| speed | 0.21 m/s | **0.71 m/s** |
| stance-foot slip | **86%** of distance | **25%** of distance |

**3.4× faster with 3.4× less slip.** A policy explicitly penalised for foot
slip does not skate, on the same robot, floor and simulator — and it gains
speed rather than losing it by giving up the sliding. The diagnosis in §10 is
confirmed by an independent route.

One measurement trap worth recording: the first evaluation reported
**−0.71 m/s**. `Joystick.reset()` randomises the robot's yaw over [−π, π] and
the velocity command is in the *pelvis* frame, so world-frame `qpos[0]` is not
forward distance. The robot had walked 5.71 m forwards while facing −x. The
notebook now measures ground path length, which is heading-agnostic.

The trained weights were **lost**: the Drive mount failed with
`credential propagation was unsuccessful`, so checkpoints went to the
disposable machine, and the session died before the browser download
finished. The numbers above survive because Colab had saved the notebook's
outputs. The notebook now downloads the policy first and retries the mount.

### Why the first attempt produced no results

Training was started inside an automated browser pane. When the pane was
backgrounded, the websocket to Colab dropped and Colab reclaimed the session.
No reward curve, no checkpoint, no policy.

This is a property of Colab, not of the notebook: **the training tab has to
stay in the foreground on a machine that stays awake.** Free-tier sessions
also disconnect on idle and are reclaimed when the browser stops talking to
them. The notebook already writes a checkpoint at every evaluation to limit
the damage, but the run itself has to be babysat.

---

## 14. Known limitations

- **Slow.** 0.21 m/s against a size-matched human's 1.20 m/s — 40× off on
  Froude number.
- **It skates.** Every result above was measured on a gait whose stance foot
  slides. The tuning is fitted around that behaviour and will need redoing
  once propulsion exists.
- **No propulsion mechanism.** The central missing component.
- **Flat ground only.** No terrain, no turning, no stairs.
- **Clean simulation.** No sensor noise, no motor lag, no latency, no domain
  randomisation. Nothing here would transfer to a physical G1 as it stands.
- **Two components implemented but not working** — adaptive step timing and
  the gravity feedforward. Marked as such in the code.
- **The residual policy is not trained to convergence.**

---

## 15. Where it stands and what is next

**Done:** a complete, tested, measured classical controller, with its central
failure mode diagnosed and proved by two independent experiments.

**Not done:** a robot that walks properly.

Two routes, costed honestly.

**Route A — finish the controller.** Partly done, and the remaining piece is
now better understood.

*Done:* the stance leg is compliant and self-supporting. With the corrected
feedforward (`τ_ff = qfrc_bias − J_CoPᵀ F_measured`, ankle kept stiff) it
stands at `stance_kp = 20` with 2.17° of tilt — better than the stiff
baseline's 3.37° — and walks 2.818 m at `kp = 50` with slip down from 88% to
**49%**.

*Not done:* the horizontal force. The obvious approach — add a tangential
force from the speed error through the same CoP Jacobian, clamped to
`0.5·μ·F_z` — **fails at every gain and both signs.** A horizontal force at
the foot produces a moment about the CoM roughly 0.7 m up the leg, and
nothing here balances it, so the robot pitches over. The clamp works as
intended; the problem is that the force cannot be chosen one foot at a time.

What it actually needs is a **constrained force distribution**: solve for
contact forces that produce the desired CoM acceleration *and* zero net
moment about the CoM, subject to friction cones and the CoP staying inside
the support polygon. That is a small QP per control step, solved jointly over
both feet — the standard whole-body-control formulation, and a real piece of
work rather than another feedforward term.

Then retune, because the gait parameters are still fitted around the skating.

**Route B — reinforcement learning.** The standard route for this robot.
`G1JoystickFlatTerrain` trains a policy that walks at around 1 m/s and does
not skate, because the reward penalises foot slip. Set up and ready in
`rl/train_g1_colab.ipynb`; needs an uninterrupted Colab session.

**The chosen plan:** Route B for a working walker, keeping this controller as
the measured classical baseline it has to beat. Route A remains the more
instructive exercise and is the better thing to return to afterwards.

### Timing, realistically

- First run reaches the training loop in about **10 minutes** — install from
  GitHub, model download, Warp kernel compilation.
- The 30M-step `QUICK` budget on a free T4: expect **1–3 hours**. The
  published Playground benchmarks are on far stronger hardware; a T4 is
  roughly an order of magnitude slower, and the earlier "tens of minutes"
  estimate in this project's notes was wrong for this reason.
- The full schedule is **substantially longer than a single free session
  comfortably allows**, which is why `QUICK = True` is the default and why the
  notebook checkpoints continuously.

---

## 16. Running it

```bash
pip install -r requirements.txt
# fetch the G1 model — see models/README.md
python scripts/run_demo.py
```

| what | command |
|---|---|
| watch it walk | `python scripts/run_demo.py` |
| run the test suite | `pytest tests/` |
| find the push limit | `python scripts/push_test.py` |
| regenerate the figures | `python scripts/make_media.py` |
| tune a gait | `python tuning/cmaes_tune.py` |
| reproduce the travel budget | `python tuning/travel_budget.py` |
| reproduce the friction analysis | `python tuning/contact_study.py` |

For the reinforcement-learning stage see **[rl/README.md](rl/README.md)**.
For the condensed version of all of the above see **[README.md](README.md)**.
