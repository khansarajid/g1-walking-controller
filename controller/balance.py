"""The three feedback laws that keep the robot upright.

Everything in gait.py is a function of phase alone and would fall over on its
own. These are the terms that close the loop:

1. `lateral_sway`     - shifts the pelvis over the stance foot before the other
                        foot lifts. Without it the robot topples sideways the
                        first time it tries to take a step.
2. `half_stride`      - Raibert-style foot placement. Step length is corrected
                        by the velocity error, which is the main thing stopping
                        the walk from running away or stalling.
3. `ankle_trim`       - an ankle-strategy PD on torso attitude, applied to the
                        stance foot only.

A note on `half_stride`, because it is the subject of the repo's main finding:
the `k_vx * (v - vx_cmd)` term *shortens* the step whenever the robot is slower
than commanded. That is correct stabilising behaviour, and it is also exactly
what caps the stride length. See the README section "Key finding".
"""
import numpy as np
import mujoco

GRAVITY = 9.81


def capture_point_half_stride(robot, clock, params, v_meas):
    """Sagittal foot placement from the capture point (divergent component
    of motion), replacing the Raibert term in x.

    The Raibert law corrects proportionally to velocity error and, measured on
    this robot, used only ~0.031 m of its +/-0.30 m range even for a push that
    was close to felling it. It has no model of where the centre of mass is
    actually heading, so it under-reacts to large disturbances.

    The capture point is where the foot must land for the robot to come to
    rest, under the linear inverted pendulum model:

        omega   = sqrt(g / z_com)
        xi      = x_com + v_com / omega
        xi_TD   = p_stance + (xi - p_stance) * exp(omega * t_remaining)
        p_next  = xi_TD - b

    Propagating xi forward to the scheduled touchdown means a bigger push
    automatically demands a bigger step, so the available range gets used.

    Returns (half_x, required_x, reachable). `required_x` is the step the
    model asks for BEFORE clipping - when that exceeds the reachable range the
    scheduled step cannot arrest the fall, which is the signal Step 2 uses to
    trigger an early touchdown.
    """
    m, d = robot.model, robot.data
    mujoco.mj_subtreeVel(m, d)

    com = d.subtree_com[1]
    com_v = d.subtree_linvel[1]

    # yaw-align, so this works when the robot is not facing +x
    yaw = robot.pelvis_rpy[2]
    c, s = np.cos(-yaw), np.sin(-yaw)

    def rot_x(vx, vy):
        return c * vx - s * vy

    # stance foot: the one currently on the ground. In double support take the
    # one further back, which is the one still carrying the push-off.
    sides = [sd for sd in ("left", "right") if clock.in_stance(sd)]
    if not sides:
        sides = ["left", "right"]
    sid = {sd: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{sd}_foot")
           for sd in sides}
    p_st_x = min(rot_x(d.site_xpos[i][0], d.site_xpos[i][1])
                 for i in sid.values())

    com_x = rot_x(com[0], com[1])
    com_vx = rot_x(com_v[0], com_v[1])

    z_com = max(float(com[2] - d.site_xpos[list(sid.values())[0]][2]), 0.20)
    omega = np.sqrt(GRAVITY / z_com)

    xi = com_x + com_vx / omega

    # time left until this swing foot is scheduled to touch down
    ph = clock.leg_phase("left" if clock.in_stance("right") else "right")
    T = 1.0 / params.step_freq if params.step_freq > 0 else 1.0
    t_rem = max((1.0 - ph) * T, 1e-3)

    xi_td = p_st_x + (xi - p_st_x) * np.exp(omega * t_rem)

    # where the foot should land, expressed relative to the pelvis at the
    # moment of touchdown (the controller's foot targets are pelvis-relative)
    pel_x = rot_x(d.xpos[1][0], d.xpos[1][1])
    pel_x_td = pel_x + v_meas[0] * t_rem

    b = dcm_offset(params, omega)
    required_x = float(xi_td - b - pel_x_td)
    half_x = float(np.clip(required_x, -params.cp_max, params.cp_max))
    return half_x, required_x, abs(required_x) <= params.cp_max


def capture_point_lateral(robot, clock, params, v_meas, sway, hip_y):
    """Lateral foot placement from the capture point.

    The sagittal law aims to bring the robot to rest. Lateral walking is not
    like that: the centre of mass oscillates side to side and is *meant* to,
    so the reference offset alternates with the stance foot. For a periodic
    gait the lateral DCM offset is

        b_y = +/- W / (exp(omega * T_step) + 1)

    with W the nominal step width and the sign following which foot is about
    to land. Note the PLUS in the denominator, where the sagittal version has
    a minus - that is what makes the solution alternate instead of converge.

    This matters more than the sagittal axis on this robot: lateral balance
    cannot fall back on the ankle, because ankle_roll travels only +/-15 deg
    against ankle_pitch's 80 deg.

    Returns (half_y_swing, required, reachable).
    """
    m, d = robot.model, robot.data
    mujoco.mj_subtreeVel(m, d)
    com, com_v = d.subtree_com[1], d.subtree_linvel[1]

    yaw = robot.pelvis_rpy[2]
    c, s_ = np.cos(-yaw), np.sin(-yaw)

    def rot_y(vx, vy):
        return s_ * vx + c * vy

    swing = "left" if clock.in_stance("right") else "right"
    stance = "right" if swing == "left" else "left"
    # During double support no leg is swinging, and the "time until this leg
    # lands" becomes a whole gait cycle. exp(omega * 0.43) is ~5, which blew
    # the propagated DCM out to 0.52 m. Only run the law on a leg that is
    # genuinely in swing.
    if clock.in_stance(swing):
        return None, 0.0, True
    sid = {sd: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{sd}_foot")
           for sd in ("left", "right")}

    p_st_y = rot_y(d.site_xpos[sid[stance]][0], d.site_xpos[sid[stance]][1])
    com_y = rot_y(com[0], com[1])
    com_vy = rot_y(com_v[0], com_v[1])

    z_com = max(float(com[2] - d.site_xpos[sid[stance]][2]), 0.20)
    omega = np.sqrt(GRAVITY / z_com)

    t_step = 0.5 / params.step_freq if params.step_freq > 0 else 1.0
    ph = clock.leg_phase(swing)
    T = 1.0 / params.step_freq if params.step_freq > 0 else 1.0
    t_rem = max((1.0 - ph) * T, 1e-3)

    xi_y = com_y + com_vy / omega
    xi_td = p_st_y + (xi_y - p_st_y) * np.exp(omega * t_rem)

    width = 2.0 * hip_y
    b_y = width / (np.exp(omega * t_step) + 1.0)
    # The foot must land OUTBOARD of the capture point, so the offset is
    # subtracted away from the body centre line: negative for the left foot.
    # With the sign the other way the law placed the left foot 3.7 cm to the
    # RIGHT of centre - a cross-over step, every step.
    b_y = -b_y if swing == "left" else b_y

    pel_y = rot_y(d.xpos[1][0], d.xpos[1][1])
    pel_y_td = pel_y + v_meas[1] * t_rem

    y_nom = hip_y if swing == "left" else -hip_y
    required = float(xi_td - b_y - pel_y_td - y_nom - sway)
    half_y = float(np.clip(required, -params.cp_max_y, params.cp_max_y))
    return half_y, required, abs(required) <= params.cp_max_y


def dcm_offset(params, omega):
    """The nominal DCM offset `b` for a periodic LIPM gait.

        b = L_step / (exp(omega * T_step) - 1)

    This was a hard-coded constant (0.06), tuned at 0.3 m/s. The correct value
    depends on the commanded step length and period, and over a 0.2-1.0 m/s
    sweep it ranges 0.018 to 0.115 - so a fixed value is 3x too large at the
    bottom of that range and 2x too small at the top. That miscalibration, not
    the controller itself, was producing placement demands of 2-12x the
    reachable step off-nominal.
    """
    if not params.cp_auto_offset:
        return params.cp_offset
    if params.step_freq <= 0:
        return params.cp_offset
    t_step = 0.5 / params.step_freq          # one step = half a gait cycle
    l_step = params.vx_cmd * t_step
    denom = np.exp(omega * t_step) - 1.0
    if denom < 1e-6:
        return params.cp_offset
    return float(params.cp_offset_scale * l_step / denom)


def lateral_sway(clock, params):
    """Lateral offset applied to BOTH foot targets.

    Shifting both feet in +y moves the pelvis in -y relative to them, which is
    how the centre of mass gets over the stance foot. The 0.325 offset puts the
    peak shift over the middle of the opposite leg's swing; `sway_lead` moves
    the shift earlier so the weight transfer precedes the lift.
    """
    return -params.sway * np.cos(
        2 * np.pi * (clock.phase - 0.325 + params.sway_lead))


def half_stride(params, v_meas, stance_time):
    """Half-stride in x and y: nominal stride plus Raibert velocity feedback.

    Returns (half_x, half_y), each clipped to the leg's reachable range.
    """
    # NOTE: the speed command has almost no authority here. Measured, with
    # the period that survives a zero command, achieved speed is flat at
    # 0.126-0.133 m/s for commands from 0.0 to 0.4 m/s.
    #
    # Two principled corrections were tried and BOTH made it worse, so the
    # simple relation they assume does not describe this controller:
    #
    #   feedforward on measured v  -> predicted v = 3.3 * vx_cmd (runaway);
    #                                 observed: falls above vx_cmd 0.1
    #   feedforward on full cycle  -> predicted v = vx_cmd exactly;
    #                                 observed: falls above vx_cmd 0.1
    #
    # Both predictions came from modelling the body as advancing 2*half_x per
    # cycle. It does not: the foot target is pelvis-relative and the robot
    # does not rigidly follow the kinematic plan. Until there is a model of
    # the speed response that survives contact with the simulator, the
    # original form stays - it is the only one that walks to 0.4 m/s of
    # command without falling, even though its command gain is near zero.
    half_x = (max(0.5 * params.vx_cmd * stance_time, 0.5 * params.step_length)
              + params.k_vx * (v_meas[0] - params.vx_cmd))
    half_y = (0.5 * params.vy_cmd * stance_time
              + params.k_vy * (v_meas[1] - params.vy_cmd))
    return (float(np.clip(half_x, -0.30, 0.30)),
            float(np.clip(half_y, -0.12, 0.12)))


def ankle_trim(params, rpy, omega, cap=None):
    """Ankle-strategy PD on torso attitude. Returns (pitch_trim, roll_trim).

    The sign was established empirically, by sweeping all four sign
    combinations: a forward lean needs a POSITIVE ankle-pitch trim on the
    stance foot to push the body back upright. With the sign inverted the
    robot fell within two seconds, every time, and the code looked correct.

    `cap` limits each axis to what the joint can physically deliver. This
    matters: max_ankle_trim defaults to 0.35 rad (20 deg) but ankle_roll only
    travels +/-15 deg, so the controller was commanding up to 15 deg past the
    hardware and believing it had applied the correction. ankle_pitch spans
    -50 to +30 deg, so only roll is affected.
    """
    lim_p = lim_r = params.max_ankle_trim
    if cap is not None:
        lim_p, lim_r = cap["pitch"], cap["roll"]
    trim_pitch = np.clip(params.k_pitch * rpy[1] + params.d_pitch * omega[1],
                         -lim_p, lim_p)
    trim_roll = np.clip(params.k_roll * rpy[0] + params.d_roll * omega[0],
                        -lim_r, lim_r)
    return float(trim_pitch), float(trim_roll)


def arm_swing(params, phase):
    """Counter-phase shoulder pitch, which cancels the legs' yaw momentum."""
    return params.arm_swing * np.sin(2 * np.pi * phase)
