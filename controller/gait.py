"""Gait clock and foot trajectories.

The clock is a single phase variable, phi in [0, 1), advanced at `step_freq`
cycles per second. The right leg runs half a cycle behind the left. A leg is in
stance while its own phase is below `duty`, and in swing above it.

From that phase each foot gets a target position in a yaw-aligned pelvis frame:

    stance   the foot slides backwards in a straight line, carrying the body
             forward over it
    swing    the foot follows a sine arc forwards, lifted by `step_height`

and a target pitch, which rolls the sole heel-strike -> flat -> toe-off the way
a human foot does.

This module is deliberately open-loop: everything here is a function of phase
alone. All feedback lives in balance.py, which modifies these targets.
"""
from dataclasses import dataclass, asdict

import numpy as np

# lateral offset of each foot from the pelvis centre line, in metres
HIP_Y = 0.1185


@dataclass
class GaitParams:
    """Every tunable number in the controller.

    These are what tuning/cmaes_tune.py searches over, and what params.yaml
    stores. Defaults here are deliberately plain; the tuned values live in
    params.yaml.
    """

    # --- posture ---------------------------------------------------------
    stance_height: float = 0.70    # foot target depth below the pelvis (m)
    knee_bend: float = 0.30        # crouch used as the IK seed

    # --- gait clock ------------------------------------------------------
    step_freq: float = 1.6         # gait cycles per second (Hz); 0 freezes it
    duty: float = 0.65             # fraction of the cycle a foot is on the ground
    step_height: float = 0.06      # commanded swing clearance (m)

    # --- stride ----------------------------------------------------------
    # Independent base half-stride. Step length used to be derived purely from
    # vx_cmd * stance_time, so when the robot failed to reach the commanded
    # speed the steps stayed tiny no matter how the cadence was tuned.
    step_length: float = 0.0

    # --- velocity command ------------------------------------------------
    vx_cmd: float = 0.0            # forward (m/s)
    vy_cmd: float = 0.0            # lateral (m/s)

    # --- lateral weight shift --------------------------------------------
    sway: float = 0.035            # foot y offset amplitude (m)
    sway_lead: float = 0.06        # phase lead so the shift precedes the lift

    # --- feedback gains ---------------------------------------------------
    k_vx: float = 0.10             # Raibert foot placement, sagittal
    k_vy: float = 0.12             # Raibert foot placement, lateral
    k_pitch: float = 0.8           # ankle strategy, torso pitch P
    d_pitch: float = 0.08          # ankle strategy, torso pitch D
    k_roll: float = 0.8
    d_roll: float = 0.08
    max_ankle_trim: float = 0.35   # saturation on the ankle trim (rad)

    # --- heel-toe roll through stance -------------------------------------
    heel_strike: float = 0.0       # foot pitch at touchdown (rad)
    toe_off: float = 0.0           # foot pitch at the end of stance (rad)
    swing_clear: float = 0.0       # extra foot pitch mid-swing

    # --- capture-point foot placement (opt-in; see balance.py) ------------
    # Raibert placement under-reacts to large pushes: it used only 0.031 m of
    # its +/-0.30 m range for a 70 N push. Capture-point placement propagates
    # the divergent component of motion to the scheduled touchdown instead.
    use_capture_point: bool = False
    cp_offset: float = 0.10        # fixed fallback when cp_auto_offset is off
    # derive b from the commanded step length and period instead of fixing it
    cp_auto_offset: bool = False
    cp_offset_scale: float = 1.0   # trim on the analytic value
    cp_max: float = 0.30           # reachable half-stride (m)
    cp_lateral: bool = False       # capture point on the lateral axis too
    cp_max_y: float = 0.12         # reachable lateral half-step (m)
    # Step 2a: regenerate the swing trajectory every tick instead of reading
    # a point off a fixed phase-indexed arc, so a shortened swing is actually
    # executable.
    #
    # NOT YET USABLE. It runs, and three bugs were found and fixed getting it
    # there, but it still does not reproduce the nominal gait: stride drops
    # from 0.086 m to ~0.046 m. Until replanning is a no-op during undisturbed
    # walking it is not a safe base for the timing QP, so that is unbuilt.
    #   bug 1  re-anchoring to the MEASURED foot each tick stalls the
    #          trajectory - a position servo always trails its command, so
    #          every tick restarts behind the plan (stride 0.086 -> 0.036,
    #          fell). Replan from the reference; seed from the measurement.
    #   bug 2  the quintic must aim at the LANDING point, not at the current
    #          point on the nominal arc, which is itself moving.
    #   bug 3  terminal velocity is not zero. The stance foot slides backwards
    #          at -2*half_x/t_stance and the swing foot must match it at
    #          touchdown, or it brakes against the ground.
    swing_replan: bool = False
    min_swing_time: float = 0.12   # s; floor set by joint speed limits
    # Step 2b: if the required placement exceeds cp_max, step down early.
    # IMPLEMENTED BUT NOT YET EFFECTIVE - it never fires during normal walking
    # (harmless) and gave no measured benefit at 100 N, where placement
    # saturates. Most likely because jumping the phase teleports the foot
    # target and the swing leg cannot physically reach it in the time left.
    # The proper version solves placement and timing together (Khadiv 2016).
    early_touchdown: bool = False
    # Reference the swing height to the GROUND rather than the pelvis.
    # Foot targets are pelvis-relative, but the pelvis sags ~10 mm under load
    # during the swing. With only 17 mm of commanded apex that drives the last
    # fifth of 'walk's trajectory BELOW the floor - the foot is commanded into
    # the ground, which is the scuffing. Measured: commanded sole z reaches
    # -0.0089 m at 95% of swing.
    ground_ref_swing: bool = False
    min_clearance: float = 0.012   # m held until late swing
    clearance_release: float = 0.90  # swing fraction after which it relaxes
    min_air_ms: float = 50.0       # flight time before a contact counts
    resync_window: float = 0.15    # only correct phase errors below this
    # Step 3: resync the gait clock to measured foot contact.
    # WORKING - a no-op during undisturbed walking for all three gaits, which
    # is the acceptance test. It does not yet improve push survival (2/4 at
    # 90 N either way), because placement, not timing, is still the binding
    # constraint there. See tuning/contact_study.py for the measurements the
    # gates are derived from.
    phase_reset_on_contact: bool = False

    # --- upper body --------------------------------------------------------
    arm_swing: float = 0.25        # shoulder pitch amplitude, counter-phase
    torso_pitch: float = 0.0       # constant waist lean (rad)

    # --- runtime ------------------------------------------------------------
    control_decimation: int = 5    # physics steps per control update (5 x 2 ms)

    def to_dict(self):
        return asdict(self)


class GaitClock:
    """Phase bookkeeping for the two legs."""

    def __init__(self, params: GaitParams):
        self.p = params
        self.phase = 0.0
        self._contact_prev = {"left": False, "right": False}
        self._air = {"left": 0, "right": 0}
        self._air_prev = {"left": 0, "right": 0}

    def advance(self, dt):
        self.phase = (self.phase + self.p.step_freq * dt) % 1.0

    def leg_phase(self, side):
        """Phase of one leg. The right leg trails the left by half a cycle."""
        return (self.phase + (0.5 if side == "right" else 0.0)) % 1.0

    def in_stance(self, side):
        return self.leg_phase(side) < self.p.duty

    def phase_in_swing(self):
        """True while at least one leg is mid-swing and could land early."""
        return not (self.in_stance("left") and self.in_stance("right"))

    def trigger_early_touchdown(self):
        """Jump the clock to the end of the current swing (Step 2).

        The simple version of adaptive step timing: rather than solving for
        the optimal touchdown time, end the swing now. Crude, but it is the
        difference between "the foot lands too late to help" and "the foot
        lands".
        """
        self.phase = 0.0 if self.leg_phase("left") >= self.p.duty else 0.5

    def resync_to_contact(self, contacts, descending=None):
        """Snap the phase to a *genuine* touchdown (Step 3).

        Gating, derived from tuning/contact_study.py rather than guessed:

        * airborne for at least `min_air_ms` first. Measured, real touchdowns
          follow 92-201 ms of flight while contact chatter follows 2-6 ms, so
          this separates them cleanly.
        * the foot must be moving downwards.
        * the measured landing phase must already be close to the scheduled
          one. This is the gate that was missing. With only 1.1 cm of swing
          clearance the 'walk' gait scuffs down at phase 0.80 instead of 1.00,
          and snapping the clock to the scheduled touchdown yanked it back a
          fifth of a cycle every step - which is what felled the robot, not
          false contacts. A gait whose foot genuinely clears the ground
          ('human', 5.8 cm) lands at phase 1.00 and needs no correction.
        """
        p = self.p
        for side in ("left", "right"):
            was = self._contact_prev.get(side, False)
            air_ms = self._air_prev.get(side, 0) * 1000.0 * 0.002
            if contacts[side]:
                self._air[side] = 0
            else:
                self._air[side] += 1

            if (contacts[side] and not was
                    and air_ms >= p.min_air_ms
                    and (descending is None or descending.get(side, True))):
                want = 0.0 if side == "left" else 0.5
                err = (self.leg_phase(side) + 0.5) % 1.0 - 0.5
                if p.resync_window > abs(err) > 0.02:
                    self.phase = (self.phase - err) % 1.0
            self._air_prev[side] = self._air[side]
        self._contact_prev = dict(contacts)

    @property
    def stance_time(self):
        """How long one foot spends on the ground per cycle (s)."""
        T = 1.0 / self.p.step_freq if self.p.step_freq > 0 else 1.0
        return self.p.duty * T


def foot_pitch(clock: GaitClock, side):
    """Heel strike -> flat -> toe off -> clearance, as a function of phase."""
    p = clock.p
    if p.step_freq <= 0:
        return 0.0
    ph = clock.leg_phase(side)
    if ph < p.duty:                                   # stance: roll heel to toe
        s = ph / p.duty
        return p.heel_strike * (1.0 - s) ** 2 + p.toe_off * s ** 2
    s = (ph - p.duty) / (1.0 - p.duty)                # swing: toe back to heel
    return ((1.0 - s) * p.toe_off + s * p.heel_strike
            + p.swing_clear * np.sin(np.pi * s))


def swing_quintic(p0, v0, pf, vf, T, t):
    """Position at time `t` on a quintic from (p0, v0, a0=0) to (pf, vf, 0).

    Replanned from the foot's MEASURED state every control tick. Advancing the
    gait phase to force an early step jumps the target from one point on the
    nominal arc to another, and the leg cannot follow a step change; a quintic
    regenerated from where the foot actually is bends smoothly instead, so a
    shrinking `T` produces a faster but still trackable step.

    `vf` is NOT zero for walking. The stance foot slides backwards in the
    pelvis frame at -2*half_x/t_stance, and the swing foot must match that at
    touchdown or it brakes against the ground. Terminating at zero velocity
    shortened the stride from 0.086 m to 0.048 m (measured).
    """
    T = max(float(T), 1e-3)
    # unknowns c3..c5 with c0=p0, c1=v0, c2=0
    A = np.array([[T ** 3, T ** 4, T ** 5],
                  [3 * T ** 2, 4 * T ** 3, 5 * T ** 4],
                  [6 * T, 12 * T ** 2, 20 * T ** 3]])
    b = np.array([pf - p0 - v0 * T, vf - v0, 0.0])
    try:
        c3, c4, c5 = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return pf
    t = min(float(t), T)
    return p0 + v0 * t + c3 * t ** 3 + c4 * t ** 4 + c5 * t ** 5


def swing_height(params, s):
    """Vertical arc as a function of swing PROGRESS, not phase.

    Progress is elapsed / (elapsed + remaining), so when the remaining time is
    cut short the foot comes down sooner instead of being left in the air.
    """
    return -params.stance_height + params.step_height * np.sin(np.pi * s)


def foot_target(clock: GaitClock, side, half_x, half_y, sway,
                half_x_swing=None, half_y_swing=None):
    """Foot position in the yaw-aligned pelvis frame.

    half_x / half_y are half-strides supplied by balance.py (nominal stride
    plus velocity feedback); `sway` is the lateral weight-shift offset.

    `half_x_swing` overrides the half-stride for the SWING foot only. The
    stance foot is planted: driving it with a large placement command tells
    the controller to slide the foot the robot is standing on, which topples
    it. Capture-point placement produces exactly such large values, so it must
    not reach the stance leg.
    """
    p = clock.p
    # with the clock frozen (step_freq = 0) we hold mid-stance: this is what
    # turns the same controller into a standing controller
    ph = clock.leg_phase(side) if p.step_freq > 0 else 0.5 * p.duty

    if ph < p.duty:                                   # stance: slide backwards
        s = ph / p.duty
        x = half_x * (1.0 - 2.0 * s)
        y = half_y * (1.0 - 2.0 * s)
        z = -p.stance_height
    else:                                             # swing: lifted arc
        s = (ph - p.duty) / (1.0 - p.duty)
        hx = half_x if half_x_swing is None else half_x_swing
        hy = half_y if half_y_swing is None else half_y_swing
        x = -half_x + (half_x + hx) * s
        y = -half_y + (half_y + hy) * s
        z = -p.stance_height + p.step_height * np.sin(np.pi * s)

    y_nom = HIP_Y if side == "left" else -HIP_Y
    return np.array([x, y_nom + y + sway, z])
