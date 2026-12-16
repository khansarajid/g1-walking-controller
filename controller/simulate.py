"""Run one episode and return metrics. Shared by tests, tuning and scripts.

Pushes are specified as a FORCE in newtons applied to the pelvis for a short
window, which is how disturbance-rejection results are normally reported. An
earlier version applied an instantaneous velocity change, which is harder to
compare against anything in the literature. The two are related by

    impulse (N s) = force (N) x window (s) = mass (kg) x delta_v (m/s)

and the robot's mass is 33.3 kg, so a 10 N push held for 0.1 s is 1.0 N s,
about 0.03 m/s of velocity change.
"""
import numpy as np
import mujoco

from .ik import G1
from . import preset as _preset  # re-exported from __init__
from .metrics import LocomotionMetrics

PELVIS_BODY = 1

# default start conditions. A gait is only called robust if it survives all of
# them: an early version survived 20 s from a 0.5 s settle and fell from 0.4 s
# and 0.6 s, i.e. it was fitted to one initial condition.
SETTLE_SET = (0.4, 0.5, 0.65)


def rollout(stage="walk", speed=None, duration=20.0, settle=0.5, model=None,
            push_force=(0.0, 0.0), push_time=None, push_window=0.1,
            params=None, policy=None, on_step=None,
            torque_mode=False, stance_kp=None, gravity_ff=True, mu=None):
    """Simulate one episode.

    stage        preset name from params.yaml
    speed        overrides vx_cmd (m/s)
    push_force   (fx, fy) in newtons, applied to the pelvis
    push_time    when the push starts (s); None means no push
    push_window  how long the push is held (s)
    params       a GaitParams to use instead of the named preset
    policy       optional residual policy with .apply_to(q, obs)
    on_step      callback(robot, i) each physics step, for rendering
    """
    from . import WalkController          # local import avoids a cycle

    # anything that edits the model needs its own copy, not the shared cache
    robot = G1(model, fresh=(torque_mode or mu is not None))
    if mu is not None:                       # test surface friction
        for g in range(robot.model.ngeom):
            robot.model.geom_friction[g][0] = mu
    p = params if params is not None else _preset(stage)
    if speed is not None:
        p.vx_cmd = speed
    ctrl = WalkController(robot, p)

    q0 = ctrl.initial_pose()
    robot.reset(q=q0, height=ctrl.initial_height())
    robot.settle(q0, settle)      # uses the position servos, before the swap

    tc = None
    if torque_mode:
        from .torque import TorqueController
        tc = TorqueController(robot, stance_kp=stance_kp, gravity_ff=gravity_ff)

    met = LocomotionMetrics(robot.model, robot.data)
    dt = robot.model.opt.timestep
    dec = p.control_decimation
    n = int(duration / dt)

    push_on, push_off = None, None
    if push_time is not None and (push_force[0] or push_force[1]):
        push_on = int(push_time / dt)
        push_off = push_on + int(push_window / dt)

    obs_fn = None
    if policy is not None:
        from residual.policy import observe as obs_fn      # noqa: E402

    target = q0.copy()
    for i in range(n):
        if i % dec == 0:
            target = ctrl.update(dt * dec)
            if policy is not None:
                target = robot.clip(
                    policy.apply_to(target, obs_fn(robot, ctrl, p.vx_cmd)))

        if push_on is not None:
            if i == push_on:
                robot.data.xfrc_applied[PELVIS_BODY, 0] = push_force[0]
                robot.data.xfrc_applied[PELVIS_BODY, 1] = push_force[1]
            elif i == push_off:
                robot.data.xfrc_applied[PELVIS_BODY, :3] = 0.0

        if tc is None:
            robot.data.ctrl[:] = target
        else:
            robot.data.ctrl[:] = tc.compute(target, ctrl.clock, dt)
        mujoco.mj_step(robot.model, robot.data)
        met.record()
        if on_step is not None:
            on_step(robot, i)
        if met.fell_at is not None:
            break

    out = met.summary(target_speed=p.vx_cmd if p.step_freq > 0 else None)
    if push_on is not None:
        imp = float(np.hypot(*push_force) * push_window)
        out["push_force_N"] = [float(push_force[0]), float(push_force[1])]
        out["push_impulse_Ns"] = round(imp, 3)
        out["push_delta_v_mps"] = round(imp / float(robot.model.body_mass.sum()), 4)
    return out


def robust(stage="walk", settles=SETTLE_SET, **kw):
    """Run every start condition. Returns (all_survived, worst_episode)."""
    runs = [rollout(stage, settle=t, **kw) for t in settles]
    worst = min(runs, key=lambda m: m["distance_x_m"])
    return all(r["survived"] for r in runs), worst, runs
