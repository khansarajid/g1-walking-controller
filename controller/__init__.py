"""Walking controller for the Unitree G1: gait clock + feedback + IK.

One control step, at 100 Hz:

    phase  ->  foot targets        (gait.py,    open loop)
           ->  modified by feedback (balance.py, closed loop)
           ->  joint angles         (ik.py,      damped least squares)
           ->  ankle trim applied to the stance foot

The actuators in the G1 model are position servos (kp = 500 with per-joint
damping baked into the XML), so `data.ctrl` is a target joint ANGLE. There is
no torque-level PD loop to write - a common surprise coming from textbook
examples.
"""
import os

import numpy as np

from .ik import G1, IDX, LEG, ARM_POSE, SOLE_OFFSET, find_scene, load_model
from .gait import (GaitParams, GaitClock, foot_pitch, foot_target, HIP_Y,
                   swing_quintic, swing_height)
from . import balance
from .metrics import LocomotionMetrics, print_summary

__all__ = ["G1", "GaitParams", "WalkController", "LocomotionMetrics",
           "print_summary", "load_params", "preset", "PRESETS"]


# --------------------------------------------------------------------- params
def _params_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "params.yaml")


def load_params(path=None):
    """Load the tuned parameter sets from params.yaml.

    PyYAML is used when available; otherwise a small parser handles the flat
    `key: value` format this file uses, so the repo runs with numpy + mujoco
    alone.
    """
    path = path or _params_path()
    text = open(path).read()
    try:
        import yaml
        doc = yaml.safe_load(text)
        return {k: v for k, v in doc.items() if isinstance(v, dict)}
    except ImportError:
        pass

    out, current = {}, None
    for raw in text.splitlines():
        line = raw.split("#")[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" "):
            current = line.rstrip(":").strip()
            out[current] = {}
        elif current is not None and ":" in line:
            k, v = line.split(":", 1)
            out[current][k.strip()] = float(v.strip())
    return out


PRESETS = load_params()


def preset(name, **overrides):
    """Build GaitParams from a named preset in params.yaml."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset '{name}'. Available: {list(PRESETS)}")
    p = GaitParams(**PRESETS[name])
    for k, v in overrides.items():
        if v is not None:
            setattr(p, k, v)
    return p


# ----------------------------------------------------------------- controller
class WalkController:
    def __init__(self, robot: G1, params: GaitParams):
        self.r = robot
        self.p = params
        self.clock = GaitClock(params)
        self.q = robot.default_pose(params.knee_bend)
        # warm-start seeds for the IK, one per leg: starting each solve from
        # the previous answer makes it converge in a couple of iterations
        self._seed = {s: self.q.copy() for s in ("left", "right")}
        self.required_x, self.required_y, self.reachable = 0.0, 0.0, True
        self.early_steps = 0
        # diagnostics, so a sweep can say WHY a gait failed
        self.ik_error = 0.0        # worst leg IK residual this tick (m)
        self.clipped = 0.0         # worst joint-limit overshoot this tick (rad)
        self.clip_vec = np.zeros(29)
        # per-leg swing state for the replanner
        self._sw_elapsed = {"left": 0.0, "right": 0.0}
        self._sw_prev_p = {"left": None, "right": None}
        self._sw_prev_v = {"left": None, "right": None}
        self._was_swing = {"left": False, "right": False}
        import mujoco as _mj
        self._foot_bid = {
            s: _mj.mj_name2id(robot.model, _mj.mjtObj.mjOBJ_BODY,
                              f"{s}_ankle_roll_link")
            for s in ("left", "right")}
        self._foot_sid = {
            s: _mj.mj_name2id(robot.model, _mj.mjtObj.mjOBJ_SITE, f"{s}_foot")
            for s in ("left", "right")}
        self._foot_z_prev = {s: 0.0 for s in ("left", "right")}
        # the ankle trim cannot exceed the joint's own travel
        rng = robot.jnt_range
        self._trim_cap = {
            "pitch": min(params.max_ankle_trim,
                         float(min(abs(rng[IDX["left_ankle_pitch"]][0]),
                                   abs(rng[IDX["left_ankle_pitch"]][1])))),
            "roll": min(params.max_ankle_trim,
                        float(min(abs(rng[IDX["left_ankle_roll"]][0]),
                                  abs(rng[IDX["left_ankle_roll"]][1])))),
        }

    # kept so existing code and tests can still read controller.phase
    @property
    def phase(self):
        return self.clock.phase

    @phase.setter
    def phase(self, value):
        self.clock.phase = value % 1.0

    # ----------------------------------------------------------------- start
    def initial_pose(self):
        """Joint vector with both feet at the nominal stance target."""
        p = self.p
        q = self.r.default_pose(p.knee_bend)
        for side in ("left", "right"):
            y = HIP_Y if side == "left" else -HIP_Y
            tgt = np.array([0.0, y, -p.stance_height])
            ang, _ = self.r.foot_ik(side, tgt, q_init=q, iters=40)
            q[LEG[side]] = ang
            self._seed[side][LEG[side]] = ang
        return self.r.clip(q)

    def initial_height(self):
        """Pelvis height that puts the soles exactly on the floor.

        Getting this wrong spawns the robot inside the ground and contact
        forces launch it. SOLE_OFFSET is the foot site -> sole distance.
        """
        return self.p.stance_height + SOLE_OFFSET

    # --------------------------------------------------------------- control
    def update(self, dt):
        """One control step. Returns the 29 joint targets."""
        r, p, clock = self.r, self.p, self.clock
        rpy = r.pelvis_rpy
        omega = r.data.cvel[1][0:3]
        v = r.base_vel_local

        q = r.default_pose(p.knee_bend)

        # --- feedback-modified foot targets -> joint angles ---------------
        sway = balance.lateral_sway(clock, p)
        half_x, half_y = balance.half_stride(p, v, clock.stance_time)
        half_x_swing, self.required_x, self.reachable = half_x, half_x, True
        if p.use_capture_point:
            half_x_swing, self.required_x, self.reachable = \
                balance.capture_point_half_stride(r, clock, p, v)
        half_y_swing = None
        if p.cp_lateral:
            hy, self.required_y, ok_y = \
                balance.capture_point_lateral(r, clock, p, v, sway, HIP_Y)
            if hy is not None:                   # None during double support
                half_y_swing = hy
                self.reachable = self.reachable and ok_y
        for side in ("left", "right"):
            tgt = foot_target(clock, side, half_x, half_y, sway,
                              half_x_swing=half_x_swing,
                              half_y_swing=half_y_swing)
            if p.ground_ref_swing and not clock.in_stance(side):
                tgt = self._enforce_clearance(side, tgt)
            if p.swing_replan:
                # the quintic must aim at the LANDING point, not at the
                # current point on the nominal arc - aiming at a target that
                # is itself moving along the arc double-interpolates and the
                # foot never arrives (measured: stride 0.086 -> 0.053, fell)
                y_nom = HIP_Y if side == "left" else -HIP_Y
                landing = np.array([half_x_swing,
                                    y_nom + half_y + sway,
                                    -p.stance_height])
                # match the stance slide rate at touchdown, so the foot is
                # not braking against the ground when it lands
                ts = max(clock.stance_time, 1e-3)
                vf = np.array([-2.0 * half_x / ts, -2.0 * half_y / ts, 0.0])
                tgt = self._replan_swing(side, tgt, landing, vf, dt)
            ang, err = r.foot_ik(side, tgt, q_init=self._seed[side],
                                 foot_pitch=foot_pitch(clock, side),
                                 foot_roll=0.0, iters=12)
            self.ik_error = max(self.ik_error, err)
            self._seed[side][LEG[side]] = ang
            q[LEG[side]] = ang

        # --- ankle strategy, stance foot only -----------------------------
        trim_p, trim_r = balance.ankle_trim(p, rpy, omega, self._trim_cap)
        for side in ("left", "right"):
            if clock.in_stance(side):
                q[IDX[f"{side}_ankle_pitch"]] += trim_p
                q[IDX[f"{side}_ankle_roll"]] += trim_r

        # --- upper body ----------------------------------------------------
        a = balance.arm_swing(p, clock.phase)
        q[IDX["left_shoulder_pitch"]] = ARM_POSE["left_shoulder_pitch"] - a
        q[IDX["right_shoulder_pitch"]] = ARM_POSE["right_shoulder_pitch"] + a
        q[IDX["waist_pitch"]] = p.torso_pitch

        # --- Step 2: the scheduled step cannot arrest the fall, so take it
        # sooner. Without this the capture point can demand a footfall that is
        # simply out of reach, and no amount of placement authority helps.
        if p.early_touchdown and not self.reachable and clock.phase_in_swing():
            clock.trigger_early_touchdown()
            self.early_steps += 1

        # how far the commanded joints had to be pulled back to stay legal.
        # Per-joint, so a sweep can name WHICH range is binding.
        self.clip_vec = np.abs(q - r.clip(q))
        self.clipped = float(self.clip_vec.max())

        clock.advance(dt)

        # --- Step 3: resync the clock to reality. An early step desynchronises
        # a free-running timer, so the phase is snapped on measured contact.
        if p.phase_reset_on_contact:
            c, dn = self._contacts(r)
            clock.resync_to_contact(c, dn)

        self.q = r.clip(q)
        return self.q

    def _enforce_clearance(self, side, tgt):
        """Stop the swing target from being commanded below the floor.

        The target is pelvis-relative; the floor is not. As the stance knee
        compresses the pelvis drops, so a fixed pelvis-relative height walks
        the foot into the ground. This converts a world-frame clearance back
        into the pelvis frame each tick.
        """
        p, r, clock = self.p, self.r, self.clock
        other = "right" if side == "left" else "left"
        ground = float(r.data.site_xpos[self._foot_sid[other]][2]) - SOLE_OFFSET
        pelvis_z = float(r.data.xpos[1][2])

        ph = clock.leg_phase(side)
        s_prog = (ph - p.duty) / max(1.0 - p.duty, 1e-6)
        if s_prog >= p.clearance_release:      # let it land at the end
            return tgt
        # targets are FOOT SITE positions, and the site sits SOLE_OFFSET
        # above the sole - omitting it made the clamp 36 mm too low to ever
        # bind, so this silently did nothing
        floor_rel = (ground + p.min_clearance + SOLE_OFFSET) - pelvis_z
        out = tgt.copy()
        out[2] = max(out[2], floor_rel)
        return out

    def _replan_swing(self, side, nominal, landing, vf, dt):
        """Quintic swing from the measured foot state to the nominal target.

        During stance this is a no-op. During swing it returns the point one
        control step along a quintic that starts where the foot actually is
        and ends at the commanded landing position with zero velocity.
        """
        p, clock, r = self.p, self.clock, self.r
        swinging = not clock.in_stance(side)
        if not swinging:
            self._was_swing[side] = False
            self._sw_elapsed[side] = 0.0
            self._sw_prev_p[side] = None
            self._sw_prev_v[side] = None
            return nominal

        # Seed from the MEASURED foot at the start of the swing, then replan
        # from the previous REFERENCE point, not from the measurement.
        #
        # Re-anchoring to the measurement every tick stalls the trajectory:
        # a position servo always trails its command, so each tick restarts
        # from a point behind where the plan was, and the foot never catches
        # up. Measured: stride collapsed 0.086 -> 0.036 m and the robot fell.
        # The reference is what must stay smooth; the measurement only sets
        # where the swing begins.
        if not self._was_swing[side]:            # first tick of this swing
            p_meas = r.foot_fk(r.data.qpos[7:7 + 29], side)
            self._was_swing[side] = True
            self._sw_elapsed[side] = 0.0
            self._sw_prev_p[side] = p_meas.copy()
            self._sw_prev_v[side] = np.zeros(3)
            return nominal

        p_ref = self._sw_prev_p[side]
        v_ref = self._sw_prev_v[side]
        self._sw_elapsed[side] += dt

        t_rem = max(self.swing_time_remaining(side), p.min_swing_time * 0.25)
        elapsed = self._sw_elapsed[side]
        s_prog = elapsed / max(elapsed + t_rem, 1e-6)

        out = nominal.copy()
        for ax in (0, 1):
            out[ax] = swing_quintic(p_ref[ax], v_ref[ax], landing[ax],
                                    vf[ax], t_rem, dt)
        out[2] = swing_height(p, s_prog)
        self._sw_prev_v[side] = (out - p_ref) / max(dt, 1e-6)
        self._sw_prev_p[side] = out.copy()
        return out

    def swing_time_remaining(self, side):
        """Seconds until this leg is scheduled to touch down."""
        p, clock = self.p, self.clock
        if p.step_freq <= 0:
            return 1.0
        return max((1.0 - clock.leg_phase(side)) / p.step_freq, 1e-3)

    def _contacts(self, r):
        """Ground contact per foot, plus whether the foot is descending."""
        out, down = {}, {}
        for side in ("left", "right"):
            bid = self._foot_bid[side]
            hit = False
            for i in range(r.data.ncon):
                con = r.data.contact[i]
                if bid in (r.model.geom_bodyid[con.geom1],
                           r.model.geom_bodyid[con.geom2]):
                    hit = True
                    break
            out[side] = hit
            z = r.data.site_xpos[self._foot_sid[side]][2]
            down[side] = (z - self._foot_z_prev[side]) < 0.0
            self._foot_z_prev[side] = z
        return out, down
