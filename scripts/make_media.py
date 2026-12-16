"""Produce every image and clip the README needs.

    python scripts/make_media.py           # all of them
    python scripts/make_media.py --only walk

Writes into media/:
    walk.gif               8 s side-on view of the walking gait
    human.gif              8 s of the human-like gait cycle
    push_recovery.gif      a 60 N push at t = 3 s, and the recovery
    stride_saturation.png  the key-finding figure (delegates to tuning/)

GIFs need a working OpenGL context, which every normal desktop has. If you are
on a headless box, set MUJOCO_GL=egl or osmesa first.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA = os.path.join(ROOT, "media")

# GIFs are big. 640x360 at 20 fps for 8 s came out at ~10-12 MB, which GitHub
# renders badly. 480x270 at 15 fps for 6 s lands around 3 MB and still reads
# clearly at README width.
GIF = dict(fps=15, width=480, height=270)
CLIP_SECONDS = 6.0


def _run_demo(out, gait, duration, azimuth, push=None):
    import mujoco
    from controller import G1, WalkController, preset
    from controller.metrics import LocomotionMetrics
    from scripts.run_demo import Recorder

    robot = G1(None)
    p = preset(gait)
    ctrl = WalkController(robot, p)
    q0 = ctrl.initial_pose()
    robot.reset(q=q0, height=ctrl.initial_height())
    robot.settle(q0, 0.5)

    met = LocomotionMetrics(robot.model, robot.data)
    dt = robot.model.opt.timestep
    every = max(1, int(round(1.0 / (GIF["fps"] * dt))))
    rec = Recorder(robot.model, out, GIF["width"], GIF["height"],
                   1.0 / (every * dt), azimuth, 3.0, -12.0)

    on, off = None, None
    if push:
        force, t_push, window = push
        on = int(t_push / dt)
        off = on + int(window / dt)

    target = q0.copy()
    for i in range(int(duration / dt)):
        if i % p.control_decimation == 0:
            target = ctrl.update(dt * p.control_decimation)
        if on is not None:
            if i == on:
                robot.data.xfrc_applied[1, 0] = force
            elif i == off:
                robot.data.xfrc_applied[1, :3] = 0.0
        robot.data.ctrl[:] = target
        mujoco.mj_step(robot.model, robot.data)
        met.record()
        if i % every == 0:
            rec.capture(robot.data)
    rec.close()
    s = met.summary()
    print(f"  survived={s['survived']} dx={s['distance_x_m']:.2f} m "
          f"tilt_max={s['tilt_max_deg']:.1f} deg")
    if not s["survived"]:
        print("  WARNING: the robot FELL in this clip. An earlier version of "
              "this script recorded a 'push recovery' GIF of a faceplant. "
              "Do not publish it - lower the force or change the push time.")


def _run_pair(out, gait, duration, azimuth, force_ok, force_fail, t_push):
    """Two runs rendered side by side: one recovers, one does not.

    A single "push recovery" clip is useless for this controller: a survivable
    push adds about 1 degree of torso tilt, so it looks identical to normal
    walking. Showing the survivable push NEXT TO the one that fells it is both
    more honest and more informative - it shows the limit, not just a claim.
    """
    import numpy as np
    import mujoco
    from controller import G1, WalkController, preset
    from controller.metrics import LocomotionMetrics

    frames, labels = [], []
    for force in (force_ok, force_fail):
        robot = G1(None)
        p = preset(gait)
        ctrl = WalkController(robot, p)
        q0 = ctrl.initial_pose()
        robot.reset(q=q0, height=ctrl.initial_height())
        robot.settle(q0, 0.5)
        met = LocomotionMetrics(robot.model, robot.data)
        dt = robot.model.opt.timestep
        every = max(1, int(round(1.0 / (GIF["fps"] * dt))))

        if robot.model.vis.global_.offwidth < GIF["width"]:
            robot.model.vis.global_.offwidth = GIF["width"]
        if robot.model.vis.global_.offheight < GIF["height"]:
            robot.model.vis.global_.offheight = GIF["height"]
        r = mujoco.Renderer(robot.model, GIF["height"], GIF["width"])
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = 1
        cam.distance, cam.azimuth, cam.elevation = 3.0, azimuth, -12.0

        on = int(t_push / dt)
        off = on + int(0.1 / dt)
        shots, target = [], q0.copy()
        for i in range(int(duration / dt)):
            if i % p.control_decimation == 0:
                target = ctrl.update(dt * p.control_decimation)
            if i == on:
                robot.data.xfrc_applied[1, 0] = force
            elif i == off:
                robot.data.xfrc_applied[1, :3] = 0.0
            robot.data.ctrl[:] = target
            mujoco.mj_step(robot.model, robot.data)
            met.record()
            if i % every == 0:
                r.update_scene(robot.data, camera=cam)
                shots.append(r.render().copy())
        r.close()
        sm = met.summary()
        labels.append((force, sm["survived"], sm["tilt_max_deg"]))
        frames.append(shots)
        print(f"  {force:.0f} N -> survived={sm['survived']} "
              f"tilt_max={sm['tilt_max_deg']:.1f} deg")

    n = min(len(frames[0]), len(frames[1]))
    pair = [np.concatenate([frames[0][i], frames[1][i]], axis=1)
            for i in range(n)]
    try:
        import imageio.v2 as imageio
        imageio.mimsave(out, pair, fps=GIF["fps"])
        print(f"  -> {out}  (left {labels[0][0]:.0f} N recovers, "
              f"right {labels[1][0]:.0f} N falls)")
    except Exception as e:
        print(f"  could not write {out}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    choices=["walk", "human", "push", "compare", "plot"])
    a = ap.parse_args()
    os.makedirs(MEDIA, exist_ok=True)
    want = (lambda n: a.only is None or a.only == n)

    if want("walk"):
        print("media/walk.gif  (side-on, 6 s)")
        _run_demo(os.path.join(MEDIA, "walk.gif"), "walk", CLIP_SECONDS,
                  azimuth=90)

    if want("human"):
        print("media/human.gif  (side-on, 6 s)")
        _run_demo(os.path.join(MEDIA, "human.gif"), "human", CLIP_SECONDS,
                  azimuth=90)

    if want("push"):
        print("media/push_recovery.gif  (40 N forward push at t = 3 s)")
        _run_demo(os.path.join(MEDIA, "push_recovery.gif"), "walk",
                  CLIP_SECONDS, azimuth=120, push=(40.0, 3.0, 0.1))

    if want("compare"):
        print("media/push_limit.gif  (40 N recovers | 60 N falls)")
        _run_pair(os.path.join(MEDIA, "push_limit.gif"), "walk",
                  CLIP_SECONDS, azimuth=120, force_ok=40.0, force_fail=60.0,
                  t_push=2.0)

    if want("plot"):
        print("media/stride_saturation.png")
        subprocess.run([sys.executable,
                        os.path.join(ROOT, "tuning", "stride_study.py")],
                       cwd=ROOT, check=True)

    print("\ndone. Check the GIF sizes - GitHub READMEs get unhappy above "
          "about 10 MB:")
    for f in sorted(os.listdir(MEDIA)):
        p = os.path.join(MEDIA, f)
        print(f"  {f:<26}{os.path.getsize(p) / 1e6:>6.2f} MB")


if __name__ == "__main__":
    main()
