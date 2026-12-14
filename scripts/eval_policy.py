"""Evaluate motion-tracking checkpoints on one full pass of the reference clip (Phase 5 and 7 metrics).

Each checkpoint plays the whole clip from frame 0 in --num_envs parallel environments. The training startup
randomisation (friction, torso CoM, default joint offsets) is kept, so the environments differ slightly.
There are no pushes and no start noise (``whole_body_tracking.utils.full_clip``).

Training terminations are off. A fall is flagged with the same thresholds instead; the first
``SETTLE_STEPS`` steps after the reset are ignored. Errors are averaged over all steps before an
environment's first fall.

Metrics per checkpoint:
- **Completion:** share of environments that never fall.
- **Tracking error:** joint angle (mean absolute), body position and orientation relative to the anchor
  (as in the tracker's metrics), and anchor (torso) position.
- **Stance:** pelvis height and knee bend, robot vs reference, over araimandi frames (both reference
  knees > 60 deg).
- **Feet:** per-foot contact agreement. A foot is in contact when its ankle_roll_link origin is within
  2 cm of the lowest height that link reaches in the reference.

Run it through the Isaac Lab wrapper:

  scripts/isaaclab_run.sh scripts/eval_policy.py --task=Tracking-Flat-G1-v0 --headless \
      --motion_file data/g1_motion/Thattadavu1/motion.npz --num_envs 64 \
      --checkpoints logs/rsl_rl/g1_flat/<run>/model_5000.pt logs/rsl_rl/g1_flat/<run>/model_17249.pt \
      --out_dir logs/rsl_rl/g1_flat/<run>/eval

Writes ``<out_dir>/<checkpoint stem>.json``, per-step error curves in ``<checkpoint stem>_curves.npz``,
and a ``report.md`` table with one row per checkpoint.
"""

import argparse
import importlib.metadata as metadata
import json
import math
import os
import pathlib
import sys

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.utils import resolve_callable

from isaaclab.envs import ManagerBasedRLEnvCfg

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli
from isaaclab_tasks.utils.hydra import hydra_task_config

import whole_body_tracking.tasks  # noqa: F401

SETTLE_STEPS = 3  # ignore fall checks right after the reset (body poses can read stale for a step on beta2)
FALL_Z = 0.25  # m, as the training terminations anchor_pos and ee_body_pos
FALL_ORI = 0.8  # projected-gravity z difference, as the anchor_ori termination
EE_BODIES = ["left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
KNEES = ["left_knee_joint", "right_knee_joint"]
CONTACT_MARGIN = 0.02  # m above the lowest reference ankle height
ARAIMANDI_KNEE = math.radians(60.0)

parser = argparse.ArgumentParser(description="Evaluate tracking checkpoints on the full reference clip.")
parser.add_argument("--task", type=str, default="Tracking-Flat-G1-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--motion_file", type=str, required=True)
parser.add_argument("--checkpoints", type=str, nargs="+", required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out_dir", type=str, required=True)
parser.add_argument("--save_states", action="store_true",
                    help="also write <checkpoint>_states.npz: the first environment's root pose and joint angles per "
                         "step (for renders such as scripts/render_showcase.py)")
add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + remaining_args
installed_version = metadata.version("rsl-rl-lib")


def t(x):
    """Isaac Lab 3 data fields are warp-backed; return the torch view."""
    return getattr(x, "torch", x)


def run_clip(env, policy, n_steps: int, save_states: bool = False) -> dict:
    """Run one pass of the clip in every env and return per-env, per-step arrays (numpy). With save_states, also
    the first environment's root position (relative to its origin), root quaternion and joint angles."""
    from isaaclab.utils.math import quat_apply_inverse

    unwrapped = env.unwrapped
    cmd = unwrapped.command_manager.get_term("motion")
    robot = cmd.robot
    motion = cmd.motion
    body_names = list(cmd.cfg.body_names)
    ee = torch.tensor([body_names.index(b) for b in EE_BODIES], device=unwrapped.device)
    feet = torch.tensor([body_names.index(b) for b in FEET], device=unwrapped.device)
    knees = torch.tensor([robot.joint_names.index(j) for j in KNEES], device=unwrapped.device)
    pelvis = body_names.index("pelvis")
    anchor = cmd.motion_anchor_body_index
    g = t(robot.data.GRAVITY_VEC_W)
    g = g / g.norm(dim=-1, keepdim=True)
    foot_contact_z = motion.body_pos_w[:, feet, 2].min(dim=0).values + CONTACT_MARGIN  # per foot

    keys = ["fallen", "joint_abs", "body_pos", "body_rot", "anchor_pos", "pelvis_z", "ref_pelvis_z",
            "knee", "ref_knee", "contact", "ref_contact"]
    if save_states:
        keys += ["root_pos", "root_quat_xyzw", "joint_pos"]
    out = {k: [] for k in keys}
    # the reset must run in inference mode too: the previous clip left inference tensors in the env buffers
    with torch.inference_mode():
        obs, _ = env.reset()
        for step in range(n_steps):
            obs, _, _, _ = env.step(policy(obs))
            # the policy acted on the frame before the command update; compare against that frame
            # (the tracker's rewards and terminations do the same)
            ts = cmd.time_steps - 1
            q = t(robot.data.joint_pos)
            body_pos = cmd.robot_body_pos_w
            ref_body_pos = motion.body_pos_w[ts] + unwrapped.scene.env_origins[:, None, :]
            ref_anchor_quat = motion.body_quat_w[ts, anchor]
            robot_anchor_quat = cmd.robot_anchor_quat_w

            ori_gap = (quat_apply_inverse(ref_anchor_quat, g)[:, 2] - quat_apply_inverse(robot_anchor_quat, g)[:, 2]).abs()
            z_gap = (ref_body_pos[..., 2] - body_pos[..., 2]).abs()
            fallen = (z_gap[:, anchor] > FALL_Z) | (z_gap[:, ee] > FALL_Z).any(dim=-1) | (ori_gap > FALL_ORI)
            if step < SETTLE_STEPS:
                fallen[:] = False

            out["fallen"].append(fallen)
            out["joint_abs"].append((motion.joint_pos[ts] - q).abs().mean(dim=-1))
            out["body_pos"].append(cmd.metrics["error_body_pos"].clone())
            out["body_rot"].append(cmd.metrics["error_body_rot"].clone())
            out["anchor_pos"].append(cmd.metrics["error_anchor_pos"].clone())
            out["pelvis_z"].append(body_pos[:, pelvis, 2])
            out["ref_pelvis_z"].append(ref_body_pos[:, pelvis, 2])
            out["knee"].append(q[:, knees])
            out["ref_knee"].append(motion.joint_pos[ts][:, knees])
            out["contact"].append(body_pos[:, feet, 2] < foot_contact_z)
            out["ref_contact"].append(ref_body_pos[:, feet, 2] < foot_contact_z)
            if save_states:
                out["root_pos"].append(t(robot.data.root_pos_w)[0] - unwrapped.scene.env_origins[0])
                out["root_quat_xyzw"].append(t(robot.data.root_quat_w)[0].clone())  # Isaac Lab 3: x, y, z, w
                out["joint_pos"].append(q[0].clone())
    # stack to (steps, envs, ...)
    return {k: torch.stack(v).cpu().numpy() for k, v in out.items()}


def summarise(d: dict, step_dt: float) -> tuple[dict, dict]:
    """Collapse the per-step arrays into a metrics dict and per-step mean curves."""
    n_steps, n_envs = d["fallen"].shape
    ever = d["fallen"].any(axis=0)
    first = np.where(ever, d["fallen"].argmax(axis=0), n_steps)
    alive = np.arange(n_steps)[:, None] < first[None, :]  # steps before each env's first fall

    def mean_alive(x):
        return float(x[alive].mean()) if alive.any() else float("nan")

    araimandi = (d["ref_knee"] > ARAIMANDI_KNEE).all(axis=-1) & alive
    contact_ok = (d["contact"] == d["ref_contact"])[alive]  # (n, 2)
    m = {
        "envs": int(n_envs),
        "steps": int(n_steps),
        "clip_s": round(n_steps * step_dt, 2),
        "completion": float(1.0 - ever.mean()),
        "falls": int(ever.sum()),
        "first_fall_s": [round(float(f) * step_dt, 2) for f in sorted(first[ever])][:10],
        "joint_err_deg": math.degrees(mean_alive(d["joint_abs"])),
        "body_pos_err_cm": 100 * mean_alive(d["body_pos"]),
        "body_rot_err_deg": math.degrees(mean_alive(d["body_rot"])),
        "anchor_pos_err_cm": 100 * mean_alive(d["anchor_pos"]),
        "araimandi_share": float(araimandi.sum() / max(alive.sum(), 1)),
        "pelvis_z_cm": 100 * float(d["pelvis_z"][araimandi].mean()) if araimandi.any() else float("nan"),
        "ref_pelvis_z_cm": 100 * float(d["ref_pelvis_z"][araimandi].mean()) if araimandi.any() else float("nan"),
        "knee_deg": [math.degrees(float(d["knee"][araimandi][:, i].mean())) for i in range(2)] if araimandi.any() else [],
        "ref_knee_deg": [math.degrees(float(d["ref_knee"][araimandi][:, i].mean())) for i in range(2)] if araimandi.any() else [],
        "contact_agreement": [float(contact_ok[:, i].mean()) for i in range(2)],
    }
    curves = {
        "t_s": np.arange(n_steps) * step_dt,
        "alive_share": alive.mean(axis=1),
        "joint_err_rad": np.where(alive, d["joint_abs"], np.nan),
        "body_pos_err_m": np.where(alive, d["body_pos"], np.nan),
        "pelvis_z_m": d["pelvis_z"],
        "ref_pelvis_z_m": d["ref_pelvis_z"][:, 0],
    }
    return m, curves


def write_report(out_dir: pathlib.Path, motion_file: str, rows: list[tuple[str, dict]]):
    lines = [
        f"# Full-clip evaluation: {motion_file}",
        "",
        f"One pass of the clip from frame 0 in {rows[0][1]['envs']} environments (startup randomisation on, no pushes, "
        "no start noise). Errors are averaged over steps before an environment's first fall; stance over "
        "araimandi frames (both reference knees > 60 deg). Foot contact: ankle link within 2 cm of its lowest "
        "reference height.",
        "",
        "| checkpoint | completion | falls (first, s) | joint err | body pos err | body rot err | anchor pos err "
        "| pelvis z robot / ref | knee L/R robot (ref) | contact agreement L/R |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in rows:
        falls = f"{m['falls']} ({', '.join(str(x) for x in m['first_fall_s'][:3])})" if m["falls"] else "0"
        knee = (
            f"{m['knee_deg'][0]:.0f} / {m['knee_deg'][1]:.0f} ({m['ref_knee_deg'][0]:.0f} / {m['ref_knee_deg'][1]:.0f})"
            if m["knee_deg"] else "–"
        )
        lines.append(
            f"| {name} | {100 * m['completion']:.0f}% | {falls} | {m['joint_err_deg']:.1f}° | {m['body_pos_err_cm']:.1f} cm "
            f"| {m['body_rot_err_deg']:.1f}° | {m['anchor_pos_err_cm']:.1f} cm "
            f"| {m['pelvis_z_cm']:.1f} / {m['ref_pelvis_z_cm']:.1f} cm | {knee} "
            f"| {100 * m['contact_agreement'][0]:.0f}% / {100 * m['contact_agreement'][1]:.0f}% |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    with launch_simulation(env_cfg, args_cli):
        from whole_body_tracking.utils.full_clip import configure_full_clip, start_from_frame_zero

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        motion_file = os.path.abspath(args_cli.motion_file)
        env_cfg.commands.motion.motion_file = motion_file
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        n_steps = configure_full_clip(env_cfg, motion_file)
        start_from_frame_zero()

        env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = resolve_callable(agent_cfg.class_name)(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

        out_dir = pathlib.Path(args_cli.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for ckpt in args_cli.checkpoints:
            name = pathlib.Path(ckpt).stem
            # name checkpoints from another run by their run folder too
            run_dir = pathlib.Path(ckpt).resolve().parent
            label = name if run_dir == out_dir.resolve().parent else f"{run_dir.name}/{name}"
            runner.load(ckpt)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            d = run_clip(env, policy, n_steps, args_cli.save_states)
            m, curves = summarise(d, env.unwrapped.step_dt)
            m["checkpoint"] = os.path.abspath(ckpt)
            safe = label.replace("/", "__")
            (out_dir / f"{safe}.json").write_text(json.dumps(m, indent=2))
            np.savez_compressed(out_dir / f"{safe}_curves.npz", **curves)
            if args_cli.save_states:
                robot = env.unwrapped.command_manager.get_term("motion").robot
                np.savez_compressed(out_dir / f"{safe}_states.npz", dt=env.unwrapped.step_dt,
                                    joint_names=np.array(robot.joint_names), fallen=d["fallen"][:, 0],
                                    root_pos=d["root_pos"], root_quat_xyzw=d["root_quat_xyzw"],
                                    joint_pos=d["joint_pos"])
            rows.append((label, m))
            print(f"[EVAL] {label}: completion {100 * m['completion']:.0f}%, joint {m['joint_err_deg']:.1f} deg, "
                  f"body {m['body_pos_err_cm']:.1f} cm, anchor {m['anchor_pos_err_cm']:.1f} cm", flush=True)
        write_report(out_dir, motion_file, rows)
        print(f"[EVAL] wrote {out_dir / 'report.md'}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
