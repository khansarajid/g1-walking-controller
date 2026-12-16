"""Rollout and fitness for the residual policy.

WORK IN PROGRESS - see residual/README.md.

The policy is scored with the SAME cost function the CMA-ES tuner uses, on the
worst of several start conditions, so a learned policy and a hand-tuned gait
are directly comparable.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import preset                              # noqa: E402
from controller.simulate import rollout as sim_rollout, SETTLE_SET   # noqa: E402
from tuning.cmaes_tune import score                        # noqa: E402
from residual.policy import Policy                         # noqa: E402

# Observation normalisation stats, shared with worker processes.
_STATS = {}


def set_obs_stats(mean, var):
    _STATS["mean"], _STATS["var"] = mean, var


def rollout(flat_params, stage="human", speed=0.3, duration=12.0, settle=0.5,
            model=None, hidden=16, collect_obs=False):
    """One episode. flat_params=None runs the pure baseline for comparison."""
    pol, obs_log = None, []
    if flat_params is not None:
        pol = Policy(hidden=hidden).set_flat(np.asarray(flat_params, float))
        if "mean" in _STATS:
            pol.obs_mean, pol.obs_var = _STATS["mean"], _STATS["var"]

    if collect_obs:
        from residual.policy import observe
        from controller import G1, WalkController
        import mujoco

        robot = G1(model)
        p = preset(stage)
        p.vx_cmd = speed
        ctrl = WalkController(robot, p)
        q0 = ctrl.initial_pose()
        robot.reset(q=q0, height=ctrl.initial_height())
        robot.settle(q0, settle)
        from controller.metrics import LocomotionMetrics
        met = LocomotionMetrics(robot.model, robot.data)
        dt = robot.model.opt.timestep
        target = q0.copy()
        for i in range(int(duration / dt)):
            if i % p.control_decimation == 0:
                base = ctrl.update(dt * p.control_decimation)
                obs = observe(robot, ctrl, speed)
                obs_log.append(obs)
                target = robot.clip(pol.apply_to(base, obs)) if pol else base
            robot.data.ctrl[:] = target
            mujoco.mj_step(robot.model, robot.data)
            met.record()
            if met.fell_at is not None:
                break
        return met.summary(target_speed=speed), np.array(obs_log)

    p = preset(stage)
    p.vx_cmd = speed
    return sim_rollout(params=p, duration=duration, settle=settle,
                       model=model, policy=pol)


def fitness(flat_params, stage="human", speed=0.3, duration=12.0, model=None,
            hidden=16, settles=None):
    """Worst-case score across start conditions."""
    settles = settles or SETTLE_SET
    scores, worst = [], None
    for t in settles:
        m = rollout(flat_params, stage, speed, duration, t, model, hidden)
        s = score(m, speed)
        scores.append(s)
        if worst is None or s < worst[0]:
            worst = (s, m)
    return float(np.min(scores)), worst[1]


def _job(args):
    try:
        return fitness(*args)
    except Exception as e:
        return -1e9, {"error": str(e)}
