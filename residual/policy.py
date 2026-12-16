"""Residual policy: a small network that corrects the hand-written gait.

WORK IN PROGRESS - see residual/README.md for what is and is not verified.

Why residual
------------
Learning 29 joint targets from scratch means millions of timesteps and a GPU.
Here the network only outputs small *corrections* to the leg targets the gait
controller already produces. Training starts from something that walks, so most
of the exploration problem disappears - which is what makes this feasible on a
laptop CPU.

The baseline is also a floor: with zero-initialised output weights the policy
does nothing and the robot walks exactly as it does now. Training can only be
judged against that.

Numpy only - no torch. Torch is ~900 MB and unnecessary for a network this size.
"""
import json

import numpy as np

from controller.ik import IDX, LEG

# leg joints only. The arms and waist stay under the baseline controller: they
# matter far less for balance and every extra output is more to learn.
ACTION_JOINTS = LEG["left"] + LEG["right"]          # 12
N_ACT = len(ACTION_JOINTS)

# how far the policy may move a joint from the baseline target (radians)
MAX_RESIDUAL = 0.15


def observe(robot, ctrl, v_cmd):
    """Proprioception the real robot could actually measure, plus gait phase."""
    d = robot.data
    rpy = robot.pelvis_rpy
    w = d.cvel[1][0:3]
    v = robot.base_vel_local
    ph = 2 * np.pi * ctrl.phase
    q = d.qpos[7:7 + 29][ACTION_JOINTS]
    dq = d.qvel[6:6 + 29][ACTION_JOINTS]
    return np.concatenate([
        [rpy[0], rpy[1]],          # roll, pitch (yaw is not needed)
        w,                          # angular velocity
        v,                          # linear velocity, body frame
        [np.sin(ph), np.cos(ph)],   # gait phase
        q, dq * 0.1,                # leg state (velocities scaled down)
        [v_cmd],
    ]).astype(np.float64)


OBS_DIM = 2 + 3 + 3 + 2 + N_ACT * 2 + 1      # 35


class Policy:
    """Two-layer tanh MLP. Small on purpose: ~800 parameters."""

    def __init__(self, hidden=16, seed=0):
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.w1 = rng.normal(0, 1 / np.sqrt(OBS_DIM), (OBS_DIM, hidden))
        self.b1 = np.zeros(hidden)
        # zero output layer => zero residual => identical to the baseline gait.
        # Training therefore starts from a working walker, never from noise.
        self.w2 = np.zeros((hidden, N_ACT))
        self.b2 = np.zeros(N_ACT)
        # running observation statistics, so inputs of different scales
        # (radians vs rad/s) do not swamp each other
        self.obs_mean = np.zeros(OBS_DIM)
        self.obs_var = np.ones(OBS_DIM)
        self.meta = {}

    # ------------------------------------------------------------- flat views
    @property
    def n_params(self):
        return self.w1.size + self.b1.size + self.w2.size + self.b2.size

    def get_flat(self):
        return np.concatenate([self.w1.ravel(), self.b1,
                               self.w2.ravel(), self.b2])

    def set_flat(self, x):
        i = 0
        for arr in (self.w1, self.b1, self.w2, self.b2):
            n = arr.size
            arr[...] = x[i:i + n].reshape(arr.shape)
            i += n
        return self

    # ------------------------------------------------------------------ apply
    def act(self, obs):
        z = (obs - self.obs_mean) / np.sqrt(self.obs_var + 1e-8)
        z = np.clip(z, -10, 10)
        h = np.tanh(z @ self.w1 + self.b1)
        return MAX_RESIDUAL * np.tanh(h @ self.w2 + self.b2)

    def apply_to(self, q_target, obs):
        """Add the residual to the baseline joint targets."""
        q = q_target.copy()
        q[ACTION_JOINTS] += self.act(obs)
        return q

    # ------------------------------------------------------------- save/ load
    def save(self, path, **meta):
        """Store the training conditions alongside the weights.

        A policy trained on 8 s episodes is not obliged to survive 15 s. Saving
        stage/speed/duration lets play_rl.py default to the conditions the
        policy was actually trained for instead of silently changing them.
        """
        self.meta = {**getattr(self, "meta", {}), **meta}
        np.savez(path, hidden=self.hidden, w1=self.w1, b1=self.b1,
                 w2=self.w2, b2=self.b2,
                 obs_mean=self.obs_mean, obs_var=self.obs_var,
                 # stored as a JSON string, not a pickled object: np.load
                 # refuses object arrays without allow_pickle, and the failure
                 # was silent enough to lose the metadata unnoticed
                 meta=np.array(json.dumps(self.meta)))

    @staticmethod
    def load(path):
        z = np.load(path)
        p = Policy(hidden=int(z["hidden"]))
        p.w1, p.b1, p.w2, p.b2 = z["w1"], z["b1"], z["w2"], z["b2"]
        p.obs_mean, p.obs_var = z["obs_mean"], z["obs_var"]
        try:
            p.meta = json.loads(str(z["meta"]))
        except Exception as e:
            print(f"warning: could not read policy metadata ({e})")
            p.meta = {}
        return p
