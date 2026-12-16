"""Locomotion metrics harness for the Unitree G1 (29 DoF).

Every controller stage logs through this module so that stages are comparable
and so the RL reward function later reuses exactly these signals.
"""
import json
import numpy as np
import mujoco


class LocomotionMetrics:
    """Accumulates per-step state and produces a summary dict."""

    def __init__(self, model, data, fall_height=0.45, max_tilt_deg=50.0):
        self.m, self.d = model, data
        self.fall_height = fall_height          # pelvis z below this => fallen
        self.max_tilt = np.deg2rad(max_tilt_deg)  # torso tilt above this => fallen
        self.sid = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s)
                    for s in ("left_foot", "right_foot")}
        self.foot_bid = {
            s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link")
            for s in ("left", "right")}
        self.reset()

    def reset(self):
        self.t = []
        self.com = []          # centre of mass, world
        self.pelvis_z = []
        self.tilt = []         # angle between torso up-axis and world up
        self.vel = []          # com linear velocity, world
        self.contacts = []     # (left_in_contact, right_in_contact)
        self.foot_z = []       # (left, right) foot site height above the floor
        self.foot_xy = []      # (left, right) foot site (x, y) in the world
        self.power = []        # sum |tau * qvel| over actuated joints
        self.ctrl_rate = []    # ||ctrl_t - ctrl_{t-1}||
        self._prev_ctrl = None
        self.fell_at = None

    # ---------------------------------------------------------------- record
    def record(self):
        d, m = self.d, self.m
        self.t.append(d.time)

        com = d.subtree_com[1].copy()          # subtree com of the pelvis = whole robot
        self.com.append(com)
        self.pelvis_z.append(d.qpos[2])

        # torso tilt: angle of body z-axis from world z
        R = d.xmat[1].reshape(3, 3)            # pelvis rotation
        up = R[:, 2]
        self.tilt.append(float(np.arccos(np.clip(up[2], -1.0, 1.0))))

        self.vel.append(d.cvel[1][3:6].copy())

        self.contacts.append(self._foot_contacts())
        self.foot_z.append((float(d.site_xpos[self.sid["left_foot"]][2]),
                            float(d.site_xpos[self.sid["right_foot"]][2])))
        self.foot_xy.append((d.site_xpos[self.sid["left_foot"]][:2].copy(),
                             d.site_xpos[self.sid["right_foot"]][:2].copy()))

        tau = d.actuator_force
        qv = d.qvel[6:6 + m.nu]
        self.power.append(float(np.abs(tau * qv).sum()))

        c = d.ctrl.copy()
        self.ctrl_rate.append(0.0 if self._prev_ctrl is None
                              else float(np.linalg.norm(c - self._prev_ctrl)))
        self._prev_ctrl = c

        if self.fell_at is None and self.has_fallen():
            self.fell_at = d.time

    def _foot_contacts(self):
        left = right = False
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            b1 = self.m.geom_bodyid[con.geom1]
            b2 = self.m.geom_bodyid[con.geom2]
            for b in (b1, b2):
                if b == self.foot_bid["left"]:
                    left = True
                elif b == self.foot_bid["right"]:
                    right = True
        return (left, right)

    # ---------------------------------------------------------------- checks
    def has_fallen(self):
        return (self.d.qpos[2] < self.fall_height) or (self.tilt[-1] > self.max_tilt)

    # --------------------------------------------------------------- summary
    def summary(self, target_speed=None):
        com = np.array(self.com)
        t = np.array(self.t)
        tilt = np.array(self.tilt)
        contacts = np.array(self.contacts)

        survived = self.fell_at is None
        duration = float(t[-1]) if survived else float(self.fell_at)

        dist_x = float(com[-1, 0] - com[0, 0])
        dist_y = float(com[-1, 1] - com[0, 1])
        mean_speed = dist_x / duration if duration > 0 else 0.0

        # how much of the time was each foot on the ground
        duty_left = float(contacts[:, 0].mean())
        duty_right = float(contacts[:, 1].mean())
        double_support = float((contacts[:, 0] & contacts[:, 1]).mean())
        flight = float((~contacts[:, 0] & ~contacts[:, 1]).mean())

        # --- stride length --------------------------------------------------
        # Distance a foot travels between consecutive touchdowns. This is what
        # makes a walk read as strides rather than a fast shuffle: the previous
        # gait took 4.5 steps/s of 2.7 cm each. Measured from real touchdown
        # events, not inferred from speed/frequency.
        foot_x = np.array([[p[0] for p in pair] for pair in self.foot_xy])
        dt_log = float(np.mean(np.diff(t))) if len(t) > 1 else 1e-3
        min_air = max(1, int(0.05 / dt_log))   # ignore contact chatter < 50 ms
        strides, cadence = [], []
        for j in range(2):
            c = contacts[:, j].astype(int)
            td_all = np.where(np.diff(c) == 1)[0] + 1
            # keep only touchdowns preceded by a genuine airborne phase
            td = [k for k in td_all
                  if k >= min_air and not c[k - min_air:k].any()]
            if len(td) >= 2:
                td = np.array(td)
                strides += list(np.diff(foot_x[td, j]))
                cadence += list(np.diff(np.array(t)[td]))
        stride_len = float(np.mean(strides)) if strides else 0.0
        step_period = float(np.mean(cadence)) if cadence else 0.0
        steps_per_s = (2.0 / step_period) if step_period > 0 else 0.0

        # --- swing foot clearance -----------------------------------------
        # How high the foot actually gets while airborne. Commanded step_height
        # is not the same thing: the leg sags under load and the real clearance
        # is smaller. This is what makes a gait look like walking rather than
        # shuffling.
        foot_z = np.array(self.foot_z)
        ground = foot_z.min(axis=0)          # foot height when flat on the floor
        clearance = {}
        for j, side in enumerate(("left", "right")):
            airborne = ~contacts[:, j]
            clearance[side] = (float((foot_z[airborne, j] - ground[j]).max())
                               if airborne.any() else 0.0)

        # cost of transport = energy / (m g d)
        mass = float(self.m.body_mass.sum())
        energy = float(np.trapezoid(self.power, t)) if len(t) > 1 else 0.0
        # CoT is only meaningful once the robot has actually travelled
        cot = (energy / (mass * 9.81 * abs(dist_x))
               if abs(dist_x) > 0.25 else float("nan"))

        out = {
            "survived": survived,
            "duration_s": round(duration, 3),
            "fell_at_s": None if survived else round(self.fell_at, 3),
            "distance_x_m": round(dist_x, 3),
            "lateral_drift_y_m": round(dist_y, 3),
            "mean_speed_mps": round(mean_speed, 3),
            "pelvis_z_mean_m": round(float(np.mean(self.pelvis_z)), 3),
            "pelvis_z_min_m": round(float(np.min(self.pelvis_z)), 3),
            "tilt_mean_deg": round(float(np.rad2deg(tilt.mean())), 2),
            "tilt_max_deg": round(float(np.rad2deg(tilt.max())), 2),
            "duty_factor_left": round(duty_left, 3),
            "duty_factor_right": round(duty_right, 3),
            "double_support_frac": round(double_support, 3),
            "swing_clearance_left_m": round(clearance["left"], 4),
            "swing_clearance_right_m": round(clearance["right"], 4),
            "swing_clearance_m": round(min(clearance["left"], clearance["right"]), 4),
            "stride_length_m": round(stride_len, 4),
            "steps_per_s": round(steps_per_s, 2),
            "flight_frac": round(flight, 3),
            "energy_J": round(energy, 1),
            "cost_of_transport": None if np.isnan(cot) else round(cot, 3),
            "mean_ctrl_rate": round(float(np.mean(self.ctrl_rate)), 4),
        }
        if target_speed is not None:
            out["target_speed_mps"] = target_speed
            out["speed_error_mps"] = round(mean_speed - target_speed, 3)
        return out

    def save(self, path, extra=None, target_speed=None):
        s = self.summary(target_speed=target_speed)
        if extra:
            s["config"] = extra
        with open(path, "w") as f:
            json.dump(s, f, indent=2)
        return s


def print_summary(s):
    print("\n=== metrics " + "=" * 46)
    for k, v in s.items():
        if k == "config":
            continue
        print(f"  {k:<24} {v}")
    print("=" * 58 + "\n")
