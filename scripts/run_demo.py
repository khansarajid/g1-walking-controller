"""Make the robot walk. One command, nothing to configure.

    python scripts/run_demo.py                 # watch it walk
    python scripts/run_demo.py --gait human    # the human-like gait cycle
    python scripts/run_demo.py --no-view       # just print the numbers
    python scripts/run_demo.py --record walk.mp4

Gaits:
    stand   hold a standing posture
    step    step in place
    walk    forward walking, most robust
    human   forward walking with real single support and heel-toe roll
"""
import argparse
import os
import sys
import time

import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import G1, WalkController, preset, PRESETS      # noqa: E402
from controller.metrics import LocomotionMetrics, print_summary  # noqa: E402


class Recorder:
    """Offscreen render to mp4/gif, with a camera tracking the pelvis."""

    def __init__(self, model, path, width, height, fps, azimuth, distance,
                 elevation):
        self.path, self.fps, self._n = path, fps, 0
        self.frames_dir = None
        # the offscreen framebuffer defaults to 640x480 and the renderer
        # refuses anything larger; this is the XML's <visual><global offwidth>
        if model.vis.global_.offwidth < width:
            model.vis.global_.offwidth = width
        if model.vis.global_.offheight < height:
            model.vis.global_.offheight = height
        try:
            self.renderer = mujoco.Renderer(model, height, width)
        except ValueError as e:
            w, h = int(model.vis.global_.offwidth), int(model.vis.global_.offheight)
            print(f"cannot render at {width}x{height} ({e}); using {w}x{h}")
            width, height = w, h
            self.renderer = mujoco.Renderer(model, height, width)
        self.width, self.height = width, height

        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = 1
        self.cam.distance, self.cam.azimuth, self.cam.elevation = (
            distance, azimuth, elevation)

        self.writer = None
        try:
            import imageio.v2 as imageio
            self.writer = imageio.get_writer(path, fps=round(fps, 2))
        except Exception as e:
            self.frames_dir = os.path.splitext(path)[0] + "_frames"
            os.makedirs(self.frames_dir, exist_ok=True)
            print(f"no video writer ({e}); writing PNG frames to "
                  f"{self.frames_dir}/\n  for a video file: "
                  f"pip install imageio imageio-ffmpeg")

    @staticmethod
    def _png(path, px):
        """Standard-library PNG writer, so the fallback needs no packages."""
        import struct, zlib
        h, w, _ = px.shape
        raw = b"".join(b"\x00" + px[y].tobytes() for y in range(h))

        def chunk(tag, data):
            c = tag + data
            return (struct.pack(">I", len(data)) + c
                    + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF))

        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
            f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
            f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
            f.write(chunk(b"IEND", b""))

    def capture(self, data):
        self.renderer.update_scene(data, camera=self.cam)
        px = self.renderer.render()
        if self.writer is not None:
            self.writer.append_data(px)
        else:
            self._png(f"{self.frames_dir}/frame_{self._n:05d}.png", px)
        self._n += 1

    def close(self):
        if self.writer is not None:
            self.writer.close()
        self.renderer.close()
        where = self.path if self.writer else self.frames_dir
        print(f"\nrecorded {self._n} frames at {self.fps:.1f} fps "
              f"({self._n / self.fps:.1f} s) -> {where}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default="walk", choices=list(PRESETS))
    ap.add_argument("--model", default=None,
                    help="path to the G1 scene.xml (auto-detected if omitted)")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--settle", type=float, default=0.5)
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--record", default=None, help="write an .mp4 or .gif")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--cam-azimuth", type=float, default=135.0,
                    help="90 is side-on, the best angle for showing a gait")
    ap.add_argument("--cam-distance", type=float, default=3.0)
    ap.add_argument("--cam-elevation", type=float, default=-15.0)
    ap.add_argument("--out", default=None, help="write metrics to this JSON")
    a = ap.parse_args()

    robot = G1(a.model)
    p = preset(a.gait, vx_cmd=a.speed)
    ctrl = WalkController(robot, p)

    q0 = ctrl.initial_pose()
    robot.reset(q=q0, height=ctrl.initial_height())
    robot.settle(q0, a.settle)

    met = LocomotionMetrics(robot.model, robot.data)
    dt = robot.model.opt.timestep
    dec = p.control_decimation

    viewer = None
    if not a.no_view and not a.record:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(robot.model, robot.data)

    rec, every = None, 1
    if a.record:
        # frames land on whole physics steps, so the achievable rate is
        # 1/(n*dt). Encode at THAT rate or playback drifts off real time.
        every = max(1, int(round(1.0 / (a.fps * dt))))
        true_fps = 1.0 / (every * dt)
        rec = Recorder(robot.model, a.record, a.width, a.height, true_fps,
                       a.cam_azimuth, a.cam_distance, a.cam_elevation)
        print(f"recording {rec.width}x{rec.height} @ {true_fps:.1f} fps "
              f"-> {a.record}")

    t0 = time.time()
    target = q0.copy()
    for i in range(int(a.duration / dt)):
        if i % dec == 0:
            target = ctrl.update(dt * dec)
        robot.data.ctrl[:] = target
        mujoco.mj_step(robot.model, robot.data)
        met.record()
        if rec is not None and i % every == 0:
            rec.capture(robot.data)
        if viewer is not None:
            if not viewer.is_running():
                break
            if i % 10 == 0:
                viewer.sync()
            lag = robot.data.time - (time.time() - t0)   # play at real speed
            if lag > 0:
                time.sleep(lag)

    if rec is not None:
        rec.close()
    if viewer is not None:
        if viewer.is_running():
            print("\nRun finished - close the viewer window to see the metrics.")
            try:
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(1 / 60)
            except KeyboardInterrupt:
                pass
        viewer.close()

    s = met.summary(target_speed=p.vx_cmd if p.step_freq > 0 else None)
    print_summary(s)
    if a.out:
        import json
        json.dump(s, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
