#!/usr/bin/env python3
"""Showcase renders of the G1 dancing, for the README media in docs/media/.

Plays back recorded poses (no physics here) in a dark studio scene: MuJoCo offscreen (EGL) with GMR's G1 model,
a glossy floor, a warm key light and a cool rim light. Two sources:

  --states  a policy rollout recorded by ``eval_policy.py --save_states`` (the robot as simulated in Isaac Lab)
  --motion  a reference motion ``motion.npz`` (what the policy was trained to track)

Modes:
  video   an MP4 of a time range, the camera following the robot with a slow swing
  lineup  one PNG with the robot at several moments, side by side in one scene, with optional captions

Run with the GMR venv:
    G=third_party/ViMoS/retarget/GMR/.venv/bin/python
    $G scripts/render_showcase.py video --states <out>/<ckpt>_states.npz --start 38 --end 47 --out hero.mp4
    $G scripts/render_showcase.py lineup --states <...>_states.npz --times 1.5 40.4 65.6 \\
        --labels "Araimandi|0:01" "Leg lift|0:40" "Muzhumandi|1:06" --out poses.png

The XML in third_party is not changed: the scene is built in memory from it.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # before importing mujoco

import argparse
import math
from dataclasses import dataclass

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROBOT_XML = os.path.join(ROOT, "third_party/ViMoS/retarget/GMR/assets/unitree_g1/g1_mocap_29dof.xml")
FONTS = {
    "title": ["/usr/share/fonts/truetype/lato/Lato-Semibold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "sub": ["/usr/share/fonts/truetype/lato/Lato-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
}
FLOOR = "0.075 0.08 0.10"
GRID = "0.15 0.17 0.26"
BG = (8, 9, 13)  # caption band, close to the floor seen at a grazing angle

# The skybox fades from a deep blue at the top to black below the horizon.
SCENE = """
  <statistic center="0 0 0.8" extent="{extent}"/>
  <visual>
    <headlight diffuse="0.22 0.22 0.25" ambient="0.10 0.10 0.13" specular="0.05 0.05 0.05"/>
    <rgba haze="0.06 0.065 0.11 1"/>
    <quality shadowsize="8192" offsamples="8"/>
    <global offwidth="4096" offheight="2304" fovy="{fovy}"/>
    <map znear="0.05" zfar="200" shadowclip="{shadowclip}"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.10 0.11 0.19" rgb2="0.0 0.0 0.0" width="512" height="3072"/>
    <texture type="2d" name="stage" builtin="checker" mark="edge" rgb1="{floor}" rgb2="{floor}"
      markrgb="{grid}" width="512" height="512"/>
    <material name="stage" texture="stage" texuniform="true" texrepeat="1 1" reflectance="0.2" specular="0.4"
      shininess="0.8"/>
    <material name="robot" specular="0.55" shininess="0.75"/>
  </asset>
  <worldbody>
    <geom name="floor" size="0 0 0.05" type="plane" material="stage" contype="0" conaffinity="0"/>
    <light name="key" type="spot" pos="0 0 4" dir="0 0 -1" diffuse="1.0 0.86 0.72" specular="0.6 0.5 0.4"
      cutoff="{cutoff}" exponent="{exponent}" castshadow="true"/>
    <light name="rim" type="spot" pos="0 0 4" dir="0 0 -1" diffuse="0.40 0.52 1.0" specular="0.5 0.6 0.9"
      cutoff="{cutoff}" exponent="4" castshadow="false"/>
    <light name="fill" type="spot" pos="0 0 4" dir="0 0 -1" diffuse="0.20 0.20 0.24" specular="0 0 0"
      cutoff="60" exponent="1" castshadow="false"/>
  </worldbody>
</mujoco>
"""
# light offsets in the camera frame (forward from the camera to the robot, right, up), scaled per mode
LIGHTS = {"key": (-2.2, -2.0, 3.6), "rim": (2.6, 1.8, 3.0), "fill": (-1.5, 2.6, 1.8)}
LIGHT_AIM_Z = 0.8


def build_model(robot_xml: str, copies: int = 1, grid: bool = True, fovy: float = 32.0, wide: float = 1.0):
    """GMR's G1 MJCF with its scene replaced by the studio scene, built in memory. With copies > 1 the robot is
    repeated with name prefixes r0_, r1_, ...; actuators and sensors are dropped (display only)."""
    xml = open(robot_xml).read()
    mesh_dir = os.path.join(os.path.dirname(os.path.abspath(robot_xml)), "meshes")
    xml = xml.replace('meshdir="meshes"', f'meshdir="{mesh_dir}"', 1)
    start, end = xml.find("<worldbody>"), xml.find("</worldbody>")
    if start < 0 or end < 0 or "<!-- setup scene -->" not in xml:
        raise SystemExit(f"{robot_xml}: unexpected layout (worldbody / '<!-- setup scene -->' marker not found)")
    head, robot = xml[:start], xml[start + len("<worldbody>"):end]
    head = head.replace("<default>", '<default>\n    <geom material="robot"/>', 1)
    bodies = robot if copies == 1 else "".join(robot.replace('name="', f'name="r{k}_') for k in range(copies))
    scene = (SCENE.replace("{floor}", FLOOR).replace("{grid}", GRID if grid else FLOOR)
             .replace("{fovy}", f"{fovy:g}").replace("{extent}", f"{2 * wide:g}")
             .replace("{shadowclip}", f"{max(1.0, wide):g}").replace("{cutoff}", f"{min(70, 34 * wide):g}")
             .replace("{exponent}", "6" if wide <= 1 else "2"))
    model = mujoco.MjModel.from_xml_string(head + "<worldbody>" + bodies + "</worldbody>" + scene)
    # a slightly warmer white and a deeper black than GMR's greys
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != 0:
            model.geom_rgba[g, :3] = (0.86, 0.86, 0.88) if model.geom_rgba[g, 0] > 0.5 else (0.10, 0.10, 0.12)
    return model


@dataclass
class Poses:
    dt: float
    pos: np.ndarray  # (T, 3) pelvis position
    quat: np.ndarray  # (T, 4) pelvis orientation, w x y z (MuJoCo order)
    names: list[str]  # joint names
    q: np.ndarray  # (T, J) joint angles

    def frame(self, t: float) -> int:
        return min(len(self.q) - 1, max(0, int(round(t / self.dt))))


def load_poses(a) -> Poses:
    if bool(a.states) == bool(a.motion):
        raise SystemExit("give exactly one of --states or --motion")
    d = np.load(a.states or a.motion)
    names = [str(n) for n in d["joint_names"]]
    if a.states:
        dt, pos, quat = float(d["dt"]), d["root_pos"], d["root_quat_xyzw"]
    else:
        dt = 1.0 / float(np.ravel(d["fps"])[0])
        root = [str(n) for n in d["body_names"]].index("pelvis")
        pos, quat = d["body_pos_w"][:, root], d["body_quat_w"][:, root]  # x, y, z, w (Isaac Lab 3)
    return Poses(dt, np.asarray(pos, float), np.asarray(quat, float)[:, [3, 0, 1, 2]], names, np.asarray(d["joint_pos"]))


def heading_deg(quat_wxyz: np.ndarray) -> float:
    """Median direction the pelvis faces (its +x axis), in degrees."""
    w, x, y, z = quat_wxyz.T
    fx, fy = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    return math.degrees(math.atan2(np.median(fy), np.median(fx)))


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average along axis 0 (edges padded), for a calm camera."""
    if window <= 1:
        return x
    k = np.ones(window) / window
    pad = np.pad(x, ((window // 2, window - 1 - window // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], axis=1)


def camera_axes(azimuth: float) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal forward (camera to scene) and right vectors for a MuJoCo free camera."""
    az = math.radians(azimuth)
    return np.array([math.cos(az), math.sin(az), 0.0]), np.array([math.sin(az), -math.cos(az), 0.0])


class Studio:
    def __init__(self, model: mujoco.MjModel, width: int, height: int, light_scale: float = 1.0):
        self.model, self.data = model, mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.lights = {n: model.light(n).id for n in LIGHTS}
        self.light_scale = light_scale

    def set_pose(self, p: Poses, i: int, prefix: str = "", xy: np.ndarray | None = None) -> None:
        m, d = self.model, self.data
        a = m.jnt_qposadr[m.joint(prefix + "pelvis").id]
        d.qpos[a:a + 3] = p.pos[i]
        if xy is not None:
            d.qpos[a:a + 2] = xy
        d.qpos[a + 3:a + 7] = p.quat[i]
        for j, n in enumerate(p.names):
            d.qpos[m.jnt_qposadr[m.joint(prefix + n).id]] = p.q[i, j]

    def render(self, lookat: np.ndarray, azimuth: float, elevation: float, distance: float) -> np.ndarray:
        m, d, cam = self.model, self.data, self.cam
        cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = lookat, azimuth, elevation, distance
        fwd, right = camera_axes(azimuth)
        aim = np.array([lookat[0], lookat[1], LIGHT_AIM_Z])
        for name, (f, r, u) in LIGHTS.items():
            p = aim + self.light_scale * (f * fwd + r * right) + u * np.array([0, 0, 1.0]) * max(1.0, self.light_scale * 0.8)
            m.light_pos[self.lights[name]] = p
            m.light_dir[self.lights[name]] = (aim - p) / np.linalg.norm(aim - p)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        self.renderer.update_scene(d, camera=cam)
        return self.renderer.render()


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    for f in FONTS[kind]:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def cmd_video(a) -> None:
    p = load_poses(a)
    studio = Studio(build_model(a.robot_xml, grid=True, fovy=a.fovy), a.width, a.height)
    first = p.frame(a.start)
    last = len(p.q) if a.end is None else p.frame(a.end)
    step = max(1, int(round(1.0 / (a.fps * p.dt))))  # e.g. 50 Hz poses at 25 fps: every second pose
    centre = smooth(p.pos[:, :2], int(1.5 / p.dt))
    if a.fixed:  # a still camera on the segment's mean position (small GIFs: only the robot changes)
        centre[:] = p.pos[first:last, :2].mean(axis=0)
    base = heading_deg(p.quat) + 180  # camera in front of the robot, looking at it
    fps = 1.0 / (step * p.dt)
    writer = imageio.get_writer(a.out, fps=fps, codec="libx264", quality=9, macro_block_size=1,
                                ffmpeg_params=["-preset", "slow"])
    frames = range(first, last, step)
    for i in frames:
        t = (i - first) * p.dt
        studio.set_pose(p, i)
        az = base + (0.0 if a.fixed else a.orbit * math.sin(2 * math.pi * t / a.orbit_period))
        writer.append_data(studio.render(np.array([centre[i, 0], centre[i, 1], a.look_z]), az, a.elevation, a.distance))
    writer.close()
    print(f"wrote {a.out}: {len(frames)} frames at {fps:g} fps")


def cmd_lineup(a) -> None:
    p = load_poses(a)
    n = len(a.times)
    if a.labels and len(a.labels) != n:
        raise SystemExit("--labels needs one label per --times entry")
    width_m = n * a.spacing + 2 * a.margin  # the row of robots plus room for outstretched arms, in metres
    aspect = a.width / a.height
    half_h = math.radians(a.fovy) / 2
    half_w = math.atan(aspect * math.tan(half_h))
    distance = max((width_m / 2) / math.tan(half_w), (a.frame_h / 2) / math.tan(half_h))
    model = build_model(a.robot_xml, copies=n, grid=False, fovy=a.fovy, wide=width_m / 2.5)
    studio = Studio(model, a.width, a.height, light_scale=max(1.0, width_m / 3.0))
    base = heading_deg(p.quat) + 180
    _, right = camera_axes(base)
    xs = [(k - (n - 1) / 2) * a.spacing for k in range(n)]
    for k, t in enumerate(a.times):
        i = p.frame(t)
        studio.set_pose(p, i, prefix=f"r{k}_", xy=xs[k] * right[:2])
    img = Image.fromarray(studio.render(np.array([0.0, 0.0, a.look_z]), base, a.elevation, distance))
    if a.labels:
        band = int(a.height * a.band)
        out = Image.new("RGB", (a.width, a.height + band), BG)
        out.paste(img, (0, 0))
        fade = int(a.height * 0.10)  # the floor fades into the caption band
        ramp = np.linspace(0, 1, fade)[:, None, None]
        tail = np.asarray(out.crop((0, a.height - fade, a.width, a.height)), float)
        tail = tail * (1 - ramp) + np.array(BG, float) * ramp
        out.paste(Image.fromarray(tail.astype(np.uint8)), (0, a.height - fade))
        draw = ImageDraw.Draw(out)
        f_title, f_sub = font("title", int(band * 0.36)), font("sub", int(band * 0.24))
        px_per_m = (a.width / 2) / (distance * math.tan(half_w))
        for k, label in enumerate(a.labels):
            title, _, sub = label.partition("|")
            cx = a.width / 2 + xs[k] * px_per_m
            draw.text((cx, a.height + band * 0.46), title, font=f_title, fill=(236, 236, 242), anchor="ms")
            if sub:
                draw.text((cx, a.height + band * 0.80), sub, font=f_sub, fill=(140, 150, 185), anchor="ms")
        img = out
    img.save(a.out, optimize=True)
    print(f"wrote {a.out}: {img.size[0]}x{img.size[1]}, camera {distance:.1f} m away")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("video", "lineup"):
        p = sub.add_parser(name)
        p.add_argument("--states", help="rollout from eval_policy.py --save_states")
        p.add_argument("--motion", help="reference motion.npz")
        p.add_argument("--out", required=True)
        p.add_argument("--robot_xml", default=ROBOT_XML)
        p.add_argument("--width", type=int, default=1920)
        p.add_argument("--height", type=int, default=1080)
        p.add_argument("--elevation", type=float, default=-5.0)
        p.add_argument("--look_z", type=float, default=0.72)
    v = sub.choices["video"]
    v.add_argument("--start", type=float, default=0.0, help="s")
    v.add_argument("--end", type=float, default=None, help="s (default: the end)")
    v.add_argument("--fps", type=float, default=25.0)
    v.add_argument("--fovy", type=float, default=32.0, help="vertical field of view, degrees")
    v.add_argument("--distance", type=float, default=3.2, help="camera distance, m")
    v.add_argument("--orbit", type=float, default=15.0, help="camera swing either side of the front, degrees")
    v.add_argument("--orbit_period", type=float, default=18.0, help="s per swing")
    v.add_argument("--fixed", action="store_true", help="still camera (no follow, no swing)")
    ln = sub.choices["lineup"]
    ln.add_argument("--times", type=float, nargs="+", required=True, help="s")
    ln.add_argument("--labels", nargs="+", help="one per time; 'Title|subtitle'")
    ln.add_argument("--spacing", type=float, default=1.25, help="m between robots")
    ln.add_argument("--margin", type=float, default=0.45, help="m of room at each end of the row")
    ln.add_argument("--fovy", type=float, default=12.0, help="vertical field of view (a long lens), degrees")
    ln.add_argument("--frame_h", type=float, default=1.9, help="m of height to keep in view")
    ln.add_argument("--band", type=float, default=0.14, help="caption band height, share of the image height")
    a = ap.parse_args()
    {"video": cmd_video, "lineup": cmd_lineup}[a.mode](a)


if __name__ == "__main__":
    main()
