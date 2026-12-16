"""Robot model, joint bookkeeping, and numerical leg inverse kinematics.

The G1's leg chain has offset joint frames (the hip yaw and knee links are not
co-linear), so closed-form 2-link IK is inaccurate. We instead solve damped
least squares against MuJoCo's own forward kinematics on a scratch model whose
floating base is pinned - cheap enough to run every control step.
"""
import os
import numpy as np
import mujoco

# actuator / hinge-joint order as defined in g1.xml
JOINT_NAMES = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
    "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
IDX = {n: i for i, n in enumerate(JOINT_NAMES)}
LEG = {"left": [IDX[f"left_{j}"] for j in
                ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")],
       "right": [IDX[f"right_{j}"] for j in
                 ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]}

# arms slightly out to the side, elbows bent - matches the model's "stand" keyframe
# vertical distance from the foot site to the sole contact points
SOLE_OFFSET = 0.0361

ARM_POSE = {
    "left_shoulder_pitch": 0.2, "left_shoulder_roll": 0.2, "left_elbow": 1.28,
    "right_shoulder_pitch": 0.2, "right_shoulder_roll": -0.2, "right_elbow": 1.28,
}


def find_scene(path=None):
    """Locate scene.xml: explicit path, cwd, or a mujoco_menagerie next door."""
    if path:
        return path
    rel = ("scene.xml",
           "models/unitree_g1/scene.xml",
           "unitree_g1/scene.xml",
           "assets/unitree_g1/scene.xml",
           "mujoco_menagerie/unitree_g1/scene.xml",
           "external/mujoco_menagerie/unitree_g1/scene.xml")
    # search the cwd and then walk up from this file towards the repo root
    roots = [os.getcwd()]
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        roots.append(here)
        here = os.path.dirname(here)
    for root in roots:
        for cand in rel:
            p = os.path.join(root, cand)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(
        "scene.xml not found. Pass --model /path/to/mujoco_menagerie/unitree_g1/scene.xml")


_MODEL_CACHE = {}


def load_model(path, fresh=False):
    """Parse scene.xml once per process - it pulls in ~38 MB of meshes.

    `fresh=True` bypasses the cache. Required by anything that MUTATES the
    model: switching the actuators to torque mode, or changing friction.
    Without it those edits leak into every later run in the same process -
    a position-mode rollout silently ran torque actuators fed position
    commands and reported zero distance.
    """
    if fresh:
        return mujoco.MjModel.from_xml_path(path)
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = mujoco.MjModel.from_xml_path(path)
    return _MODEL_CACHE[path]


class G1:
    def __init__(self, xml_path=None, fresh=False):
        self.path = find_scene(xml_path)
        self.model = load_model(self.path, fresh=fresh)
        self.data = mujoco.MjData(self.model)
        assert self.model.nu == 29, f"expected 29 actuators, got {self.model.nu}"

        # scratch copy used only for IK (base pinned at the origin)
        self._ik_data = mujoco.MjData(self.model)
        self._site = {s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot")
                      for s in ("left", "right")}
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))

        self.jnt_range = self.model.jnt_range[1:1 + 29].copy()  # skip free joint

    # ------------------------------------------------------------------ pose
    def default_pose(self, knee_bend=0.0):
        """Nominal joint vector. knee_bend crouches the legs symmetrically."""
        q = np.zeros(29)
        for name, v in ARM_POSE.items():
            q[IDX[name]] = v
        for side in ("left", "right"):
            q[IDX[f"{side}_hip_pitch"]] = -knee_bend / 2
            q[IDX[f"{side}_knee"]] = knee_bend
            q[IDX[f"{side}_ankle_pitch"]] = -knee_bend / 2
        return q

    def clip(self, q):
        return np.clip(q, self.jnt_range[:, 0], self.jnt_range[:, 1])

    # -------------------------------------------------------------------- IK
    def foot_fk(self, q, side):
        """Foot site position in the pelvis frame for joint vector q."""
        d = self._ik_data
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0                    # identity base orientation
        d.qpos[7:7 + 29] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self._site[side]].copy()

    def foot_ik(self, side, target_pos, q_init=None, foot_pitch=0.0, foot_roll=0.0,
                iters=25, tol=1e-4, damping=1e-3):
        """Solve the 6 leg joints so the foot site sits at target_pos (pelvis
        frame) with the sole held at (foot_roll, foot_pitch).

        Returns (leg_angles[6], position_error_m).
        """
        m, d = self.model, self._ik_data
        legs = LEG[side]
        q = (self.default_pose(0.3) if q_init is None else np.asarray(q_init, float).copy())
        dof = [6 + i for i in legs]        # velocity-space indices

        # desired foot orientation as a rotation matrix (roll about x, pitch about y)
        cr, sr, cp, sp = np.cos(foot_roll), np.sin(foot_roll), np.cos(foot_pitch), np.sin(foot_pitch)
        R_des = np.array([[cp, sp * sr, sp * cr],
                          [0.0, cr, -sr],
                          [-sp, cp * sr, cp * cr]])

        err_p = np.zeros(3)
        for _ in range(iters):
            d.qpos[:] = 0.0
            d.qpos[3] = 1.0
            d.qpos[7:7 + 29] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

            err_p = target_pos - d.site_xpos[self._site[side]]

            R_cur = d.site_xmat[self._site[side]].reshape(3, 3)
            R_err = R_des @ R_cur.T
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, R_err.flatten())
            err_r = np.zeros(3)
            mujoco.mju_quat2Vel(err_r, quat, 1.0)

            if np.linalg.norm(err_p) < tol and np.linalg.norm(err_r) < 10 * tol:
                break

            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self._site[side])
            J = np.vstack([self._jacp[:, dof], self._jacr[:, dof]])   # 6x6
            e = np.concatenate([err_p, err_r])
            dq = np.linalg.solve(J.T @ J + damping * np.eye(6), J.T @ e)
            dq = np.clip(dq, -0.4, 0.4)
            q[legs] += dq
            q[legs] = np.clip(q[legs], self.jnt_range[legs, 0], self.jnt_range[legs, 1])

        return q[legs].copy(), float(np.linalg.norm(err_p))

    # ------------------------------------------------------------ simulation
    def reset(self, q=None, height=None):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        if q is not None:
            self.data.qpos[7:7 + 29] = q
            self.data.ctrl[:] = q
        if height is not None:
            self.data.qpos[2] = height
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def settle(self, q, seconds=0.5):
        """Let the robot settle onto the ground before a trial starts."""
        self.data.ctrl[:] = q
        for _ in range(int(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

    # ------------------------------------------------------------- base info
    @property
    def pelvis_rpy(self):
        R = self.data.xmat[1].reshape(3, 3)
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
        yaw = np.arctan2(R[1, 0], R[0, 0])
        return np.array([roll, pitch, yaw])

    @property
    def base_vel_local(self):
        """Pelvis linear velocity expressed in the yaw-aligned body frame."""
        v = self.data.cvel[1][3:6].copy()
        yaw = self.pelvis_rpy[2]
        c, s = np.cos(-yaw), np.sin(-yaw)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])
