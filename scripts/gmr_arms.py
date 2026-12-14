"""G1 arm retargeting for GMR that keeps the dancer's arm lines and hand orientation.

Why: with GMR's stock SMPL-X -> G1 config, the robot's arms do not follow the dancer.
- The human shoulder joint is matched to ``shoulder_yaw_link``, which sits ~10 cm down the G1 upper arm, so that
  position target can never be met.
- The arm pose comes from full 3D orientation targets on the upper arm, forearm and hand. These include the arm
  twist, which video pose estimation gets poorly, and the IK bends the whole arm to honour it.
- A hand orientation the G1 wrist cannot reach winds the arm against its joint limits. Because each frame
  warm-starts from the last, it stays stuck. On a YouTube Arabhi clip the right wrist sat at its limits in 100% of
  frames.

Measured on Thattadavu1 (2026-12-10): hands 7-10 cm off and the left upper arm 21 deg off the dancer's in every frame.
The G1's proportions are not the cause. Its real shoulder pivot (``shoulder_roll_link``) is within 2 cm of the scaled
human shoulder, and its upper arm and forearm are 18.5 and 18.4 cm against the dancer's 20.4 and 19.0.

What ``LimbDirGMR`` does instead, per frame:
1. Pass 1 as GMR (pelvis, feet and orientations), with near-zero arm weights.
2. Pass 2, run twice: the arm targets are rebuilt from the robot's current shoulder pivot along the dancer's limb
   directions, at the robot's own segment lengths: pivot -> elbow_link -> wrist_pitch_link. These targets are always
   reachable, whatever the torso does. The wrist pivot's position does not depend on the three wrist joints.
3. Pass 3: hand orientation (``wrist_yaw_link``) is solved with only the wrist joints free. Every other joint and the
   pelvis are pinned, so the hand can no longer drag the arm.

Result, median (95th percentile) over three clips:
- upper arm direction 1-2 (2-12) deg, was 9-23 (15-40)
- forearm direction 2-3 (4-17) deg, was 4-40 (8-66)
- hand orientation 0 (0-2) deg
The hand lands 3-4.5 cm from the scaled human wrist, because the G1 forearm is shorter. That is the cost of keeping
the arm lines.
"""

import copy
import json

import mink
import mujoco
import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting

SIDES = ("left", "right")


def limbdir_ik_config(base: dict, elbow_cost: float = 20.0) -> dict:
    """GMR's smplx_to_g1 config with the arm entries changed for LimbDirGMR.

    The shoulder entry moves to the true pivot ``shoulder_roll_link``. That frame has the same orientation as
    ``shoulder_yaw_link`` at yaw 0, so the rotation offset still holds. Table 1 keeps tiny arm orientation weights,
    because GMR only builds a body's offsets from a table-1 entry with a non-zero weight. In table 2, the only arm
    task kept is the elbow position (its target is overwritten each frame).
    """
    cfg = copy.deepcopy(base)
    for table in ("ik_match_table1", "ik_match_table2"):
        cfg[table] = {k.replace("shoulder_yaw_link", "shoulder_roll_link"): v for k, v in cfg[table].items()}
    for s in SIDES:
        for body in (f"{s}_shoulder_roll_link", f"{s}_elbow_link", f"{s}_wrist_yaw_link"):
            cfg["ik_match_table1"][body][1:3] = [0, 0.01]
        t2 = cfg["ik_match_table2"]
        t2[f"{s}_shoulder_roll_link"][1:3] = [0, 0]
        t2[f"{s}_elbow_link"][1:3] = [elbow_cost, 0]
        t2[f"{s}_wrist_yaw_link"][1:3] = [0, 0]
    return cfg


def write_limbdir_ik_config(base_path: str, out_path: str) -> str:
    with open(base_path) as f:
        cfg = limbdir_ik_config(json.load(f))
    with open(out_path, "w") as f:
        json.dump(cfg, f, indent=1)
    return out_path


class LimbDirGMR(GeneralMotionRetargeting):
    """GMR with direction-preserving arms and a wrist-only hand pass. Use with ``limbdir_ik_config``."""

    def __init__(self, *args, wrist_pos_cost: float = 20.0, hand_cost: float = 5.0, refresh: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        m = self.model
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)  # zero pose
        bid = lambda b: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
        self.refresh = refresh
        self.pivot_id, self.upper_len, self.fore_len, self.wrist_tasks = {}, {}, {}, {}
        for s in SIDES:
            self.pivot_id[s] = bid(f"{s}_shoulder_roll_link")
            self.upper_len[s] = np.linalg.norm(d.xpos[bid(f"{s}_elbow_link")] - d.xpos[self.pivot_id[s]])
            self.fore_len[s] = np.linalg.norm(d.xpos[bid(f"{s}_wrist_pitch_link")] - d.xpos[bid(f"{s}_elbow_link")])
            task = mink.FrameTask(frame_name=f"{s}_wrist_pitch_link", frame_type="body",
                                  position_cost=wrist_pos_cost, orientation_cost=0.0, lm_damping=1)
            self.wrist_tasks[s] = task
            self.tasks2.append(task)

        # pass 3: hand orientation with only the wrist joints free
        wrist_dofs = [m.jnt_dofadr[j] for j in range(m.njnt) if "wrist" in m.joint(j).name]
        pin_cost = np.full(m.nv, 1e3)
        pin_cost[wrist_dofs] = 0.0
        self.pin = mink.PostureTask(m, cost=pin_cost)  # ignores the floating base, hence root_pin
        self.root_pin = mink.FrameTask(frame_name="pelvis", frame_type="body", position_cost=1e3,
                                       orientation_cost=1e3, lm_damping=1)
        self.hand_tasks = {s: mink.FrameTask(frame_name=f"{s}_wrist_yaw_link", frame_type="body", position_cost=0.0,
                                             orientation_cost=hand_cost, lm_damping=1) for s in SIDES}
        self.tasks3 = [self.pin, self.root_pin, *self.hand_tasks.values()]

        lim = [j for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self._lim_adr = np.array([m.jnt_qposadr[j] for j in lim])
        self._lim_lo, self._lim_hi = m.jnt_range[lim, 0], m.jnt_range[lim, 1]

    def _clamp(self):
        """integrate_inplace can overshoot a joint limit by ~1e-9 rad, which mink's limit check rejects."""
        q = self.configuration.q.copy()
        q[self._lim_adr] = np.clip(q[self._lim_adr], self._lim_lo, self._lim_hi)
        self.configuration.update(q)

    def _step(self, tasks):
        self._clamp()
        dt = self.configuration.model.opt.timestep
        # GMR passes ik_limits positionally into solve_ik's safety_break slot, so it gets mink's default limit (the
        # same ConfigurationLimit) plus a hard stop on any violation; pass them by name, and clamp instead
        vel = mink.solve_ik(self.configuration, tasks, dt, self.solver, self.damping, limits=self.ik_limits)
        self.configuration.integrate_inplace(vel, dt)

    def _solve(self, tasks):
        """GMR's loop: step until the error stops falling by 1e-3, at most max_iter extra steps."""
        err = lambda: np.linalg.norm(np.concatenate([t.compute_error(self.configuration) for t in tasks]))
        curr = err()
        self._step(tasks)
        nxt, n = err(), 0
        while curr - nxt > 0.001 and n < self.max_iter:
            curr = nxt
            self._step(tasks)
            nxt, n = err(), n + 1

    def _arm_targets(self):
        h = self.scaled_human_data
        unit = lambda v: v / max(np.linalg.norm(v), 1e-9)
        x = self.configuration.data.xpos
        for s in SIDES:
            sh, el, wr = (np.asarray(h[f"{s}_{j}"][0]) for j in ("shoulder", "elbow", "wrist"))
            el_t = x[self.pivot_id[s]] + unit(el - sh) * self.upper_len[s]
            wr_t = el_t + unit(wr - el) * self.fore_len[s]
            self.human_body_to_task2[f"{s}_elbow"].set_target(
                mink.SE3.from_rotation_and_translation(mink.SO3(h[f"{s}_elbow"][1]), el_t))
            self.wrist_tasks[s].set_target(mink.SE3.from_rotation_and_translation(mink.SO3(h[f"{s}_wrist"][1]), wr_t))

    def retarget(self, human_data, offset_to_ground=False):
        self.update_targets(human_data, offset_to_ground)
        if self.use_ik_match_table1:
            self._solve(self.tasks1)
        if self.use_ik_match_table2:
            for _ in range(self.refresh):  # the pivot moves with the torso, so rebuild the arm targets and re-solve
                self.configuration.update()
                self._arm_targets()
                self._solve(self.tasks2)
        self.configuration.update()
        self.pin.set_target(self.configuration.q.copy())
        self.root_pin.set_target(self.configuration.get_transform_frame_to_world("pelvis", "body"))
        h = self.scaled_human_data
        for s, task in self.hand_tasks.items():
            task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(h[f"{s}_wrist"][1]),
                                                                   np.asarray(h[f"{s}_wrist"][0])))
        self._solve(self.tasks3)
        self._clamp()
        return self.configuration.data.qpos.copy()
