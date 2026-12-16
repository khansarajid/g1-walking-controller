"""Torque-level control: run the PD loop here instead of in the actuator.

The G1 model ships with position servos (kp = 500, per-joint damping). That
is convenient, but it means the stance leg *forces* the pelvis along its
commanded sweep rather than pushing on the floor, and the measured result is
a stance foot that slides 86% as far as the robot steps, with the contact
pinned at the friction limit for a third of stance.

Fixing that needs per-phase gains and a feedforward term, so the PD has to
move out of the actuator and into Python. `to_torque_mode` rewrites the
actuators as plain torque sources with the model's own kp and kd preserved,
so the first step is a pure refactor: same gains, same behaviour, and the
regression test in tests/ should not move.

STATUS: working. The leg holds the body up at stance_kp = 20 (a 25x
reduction from the model's 500) with 2.17 deg of torso tilt, which is better
than the stiff baseline's 3.37 deg. Two fixes were needed, and both were
found by comparing candidate formulas against a known-good torque rather
than by reasoning about frames:

1. THE FEEDFORWARD FORMULA. An earlier version used `tau_ff = -J^T F` alone
   and fell over with either sign. The correct expression comes from the
   equation of motion at equilibrium (qddot = 0):

       qfrc_bias = tau_act + J_c^T F_c   =>   tau_ff = qfrc_bias - J_c^T F_c

   BOTH terms are needed. `qfrc_bias` alone misses the body weight carried
   through the contact; `-J^T F` alone misses the leg's own weight.

2. THE JACOBIAN POINT. It must be evaluated at the CENTRE OF PRESSURE, not
   at the foot site. The foot site sits on the ankle axis, and a vertical
   force through that axis exerts no ankle moment, so the site form returned
   0.00 N m of ankle feedforward where 4.78 was required. Offsetting the
   point straight down to the sole changes nothing either - the moment arm
   of a vertical force is the HORIZONTAL offset, and the CoP is forward of
   the ankle. Measured against the torque that demonstrably holds the robot
   at kp = 200:

       joint        actual   -J^T@site   bias   bias - J^T@CoP
       hip_pitch     -1.51       -0.82  -5.63           -1.52
       knee         -17.07      -23.84   1.84          -17.07
       ankle_pitch    4.78        0.00  -0.15            4.78

THE ANKLE MUST STAY STIFF. Softening hip, knee and ankle together falls over
at every gain tried, because the ankle is what regulates the CoP to balance;
at low stiffness it cannot move the CoP far enough. Softening hip and knee
only works down to kp = 20. Hence SAGITTAL_STANCE excludes ankle_pitch.
"""
import numpy as np
import mujoco

from .ik import IDX, LEG

# fore-aft chain: the slip is sagittal, so these are the joints to soften.
# Hip roll and yaw stay stiff - lateral balance is already fragile with a
# +/-15 deg ankle roll.
#
# ankle_pitch is DELIBERATELY excluded. It was in this list and made every
# gain fall over: the ankle is the joint that regulates the centre of
# pressure, and a soft ankle cannot shift the CoP far enough to balance.
# With it stiff, hip and knee soften to kp = 20 and the robot stands better
# than it does at 500. Measured, not assumed - see the module docstring.
SAGITTAL_STANCE = ["hip_pitch", "knee"]


def to_torque_mode(model):
    """Rewrite the position servos as torque sources, keeping kp and kd.

    Returns (kp, kd) arrays, one entry per actuator, read out of the model so
    the Python PD starts life identical to the actuator it replaces.
    """
    kp = model.actuator_gainprm[:, 0].copy()
    kd = -model.actuator_biasprm[:, 2].copy()
    for i in range(model.nu):
        model.actuator_gainprm[i, 0] = 1.0      # ctrl is now a torque
        model.actuator_biasprm[i, 0] = 0.0
        model.actuator_biasprm[i, 1] = 0.0      # drop the position term only
        # biasprm[2] (the -kd * qvel damping) is DELIBERATELY left in place.
        # MuJoCo's implicitfast integrator treats that velocity term
        # implicitly, which is far more stable than recomputing it in Python
        # from the previous state: an explicit version at kd = 43 and
        # dt = 2 ms felled every gait. So the actuator keeps the damping and
        # Python supplies stiffness and feedforward.
        model.actuator_ctrlrange[i] = [-1e6, 1e6]
        model.actuator_ctrllimited[i] = 0
    return kp, kd


def torque_limits(model):
    """Per-actuator torque limit, read from whichever field the model uses.

    VERSION TRAP. Menagerie moved the G1's limits from `jnt_actfrcrange` to
    `actuator_forcerange` on 2026-11-02. Whichever field is unused reads
    [0, 0]. Reading only one field therefore silently returns "no limit" on
    half the model versions, and an earlier version of this function did
    exactly that (`abs(...) or 1e6`), so an un-pinned Menagerie update would
    have quietly removed all torque limiting with no error.

    The copy this repo was developed against is the 2025-08-07 model, where
    `jnt_actfrcrange` is populated and `actuator_forcerange` is all zeros.
    Pin your Menagerie commit; see models/README.md.
    """
    jnt = np.array([abs(model.jnt_actfrcrange[i + 1][1])
                    for i in range(model.nu)])
    act = np.array([abs(model.actuator_forcerange[i][1])
                    for i in range(model.nu)])
    if jnt.any() and act.any():
        lim = np.minimum(np.where(jnt > 0, jnt, np.inf),
                         np.where(act > 0, act, np.inf))
    elif jnt.any():
        lim = jnt
    elif act.any():
        lim = act
    else:
        raise ValueError(
            "This model declares no actuator torque limits in either "
            "jnt_actfrcrange or actuator_forcerange. Refusing to guess - "
            "check the Menagerie version (see models/README.md)."
        )
    return np.where(np.isfinite(lim) & (lim > 0), lim, 1e6)


class TorqueController:
    """PD + feedforward, with separate stance and swing stiffness."""

    def __init__(self, robot, stance_kp=None, blend_s=0.04,
                 gravity_ff=True):
        self.r = robot
        self.kp0, self.kd0 = to_torque_mode(robot.model)
        self.lim = torque_limits(robot.model)
        self.stance_kp = stance_kp          # None = keep the original stiffness
        self.blend_s = blend_s              # gain blend around phase changes
        self.gravity_ff = gravity_ff
        self.soft = [IDX[f"{s}_{j}"] for s in ("left", "right")
                     for j in SAGITTAL_STANCE]
        # count leg clipping separately: the wrists have ~5 N m limits
        # against kp = 500, so they saturate constantly and a single
        # "any actuator clipped" counter reads 95% and says nothing.
        self.n_clipped = 0
        self.n_clipped_leg = 0
        self.n_steps = 0
        self._leg_idx = np.array(LEG["left"] + LEG["right"])
        self._w = {"left": 0.0, "right": 0.0}   # per-leg stance weighting
        self._sid = {s: mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_SITE,
                                          f"{s}_foot")
                     for s in ("left", "right")}

    # ------------------------------------------------------------------
    def _blend(self, side, in_stance, dt):
        """Ramp a leg's stance weight over `blend_s`, never step it.

        Switching gains instantly at touchdown jolts the robot; the whole
        point of the change is to stop the leg arguing with the floor.
        """
        target = 1.0 if in_stance else 0.0
        rate = dt / max(self.blend_s, 1e-3)
        w = self._w[side]
        self._w[side] = float(np.clip(target, w - rate, w + rate))
        return self._w[side]

    def _foot_cop(self, side):
        """Centre of pressure under one foot, or None if it is airborne.

        The Jacobian for the support feedforward MUST be taken here and not
        at the foot site: the site lies on the ankle axis, and a vertical
        force through that axis has no ankle moment arm.
        """
        m, d = self.r.model, self.r.data
        bid = m.site_bodyid[self._sid[side]]
        num = np.zeros(3)
        den = 0.0
        for c in range(d.ncon):
            con = d.contact[c]
            if bid not in (m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]):
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, c, f)
            num += con.pos * abs(f[0])
            den += abs(f[0])
        return None if den < 1e-9 else num / den

    def _gravity_ff(self, weights):
        """tau_ff = qfrc_bias - J_cop^T F_measured.

        Both terms are required, and the Jacobian is taken at the centre of
        pressure. Reproduces the holding torque at every sagittal leg joint
        to 0.01 N m - see the module docstring for the comparison table.

        The support force is MEASURED from the contacts, not predicted from
        the gait's stance weights. Predicting it as mg * w / total holds the
        robot up while standing but falls over at every gain while walking,
        because the real load swings about far more than the blend weight
        does. Measuring it survives down to kp = 20.

        Only the VERTICAL component is compensated. Feeding back the full 3D
        contact force also fails, and informatively: cancelling the
        tangential force removes the very thing driving the robot forward.
        """
        del weights                 # load is measured, not predicted
        m, d = self.r.model, self.r.data
        nu = m.nu
        tau = d.qfrc_bias[6:6 + nu].copy()     # leg's own weight, Coriolis
        jacp = np.zeros((3, m.nv))
        for side in ("left", "right"):
            bid = m.site_bodyid[self._sid[side]]
            num = np.zeros(3)
            den = 0.0
            fz = 0.0
            for c in range(d.ncon):
                con = d.contact[c]
                if bid not in (m.geom_bodyid[con.geom1],
                               m.geom_bodyid[con.geom2]):
                    continue
                f6 = np.zeros(6)
                mujoco.mj_contactForce(m, d, c, f6)
                fz += abs((con.frame.reshape(3, 3).T @ f6[:3])[2])
                num += con.pos * abs(f6[0])
                den += abs(f6[0])
            if den < 1e-9:                     # airborne: nothing to support
                continue
            mujoco.mj_jac(m, d, jacp, None, num / den, bid)
            jtf = jacp.T @ np.array([0.0, 0.0, fz])
            for i in LEG[side]:
                tau[i] -= jtf[6 + i]
        return tau

    # ------------------------------------------------------------------
    def compute(self, q_des, clock, dt):
        """Joint torques for the commanded joint angles."""
        m, d = self.r.model, self.r.data
        q = d.qpos[7:7 + m.nu]
        qd = d.qvel[6:6 + m.nu]

        kp = self.kp0.copy()
        if self.stance_kp is not None:
            w = {s: self._blend(s, clock.in_stance(s), dt)
                 for s in ("left", "right")}
            for side in ("left", "right"):
                for j in SAGITTAL_STANCE:
                    i = IDX[f"{side}_{j}"]
                    # interpolate stiffness by how much of a stance this is
                    kp[i] = self.kp0[i] * (1 - w[side]) + self.stance_kp * w[side]
        else:
            w = {s: (1.0 if clock.in_stance(s) else 0.0)
                 for s in ("left", "right")}

        # damping is still applied by the actuator (see to_torque_mode), so
        # only the stiffness and feedforward are commanded here
        tau = kp * (q_des - q)
        if self.gravity_ff and self.stance_kp is not None:
            tau = tau + self._gravity_ff(w)

        # DO NOT CLIP HERE - but the reason is NOT the one first recorded.
        #
        # Observed, and reproducible: with the clip `walk` covers 0.215 m in
        # 20 s; without it, 3.906 m, against the position servo's 3.911 m.
        #
        # The first explanation given - "MuJoCo already clamps the total, so
        # this limits the joint twice" - is WRONG. Clipping twice at the same
        # limit is idempotent and cannot change anything. The clip only
        # matters because it lands BEFORE the actuator's damping term is
        # added (to_torque_mode deliberately leaves damping in the actuator):
        #
        #     no clip : clamp(tau - kd*qd, lim)
        #     clip    : clamp(clamp(tau, lim) - kd*qd, lim)
        #
        # These differ whenever |tau| > lim and the damping term pulls the
        # total back inside the limit. Measured on the healthy (clip-off)
        # trajectory, though, they differ on only 7 of 10000 steps, by at
        # most 5.24 N m - far too little to explain an 18x change in travel
        # on its own.
        #
        # The "4.2% of steps clipped" figure once quoted here was measured on
        # the already-degraded clip-ON trajectory, so it is a consequence of
        # the collapse, not its cause.
        #
        # STATUS: the clip is a real cause of the 0.215 m result, the exact
        # mechanism is NOT established, and the compliance conclusion that
        # depended on it is UNRESOLVED rather than cleanly retracted. Other
        # candidates not yet ruled out: the model-cache mutation bug, and
        # chaotic amplification of those few perturbed steps.
        #
        # The counters are kept, as diagnostics only.
        clipped = np.abs(tau) > self.lim
        self.n_clipped += int(clipped.any())
        self.n_clipped_leg += int(clipped[self._leg_idx].any())
        self.n_steps += 1
        return tau
