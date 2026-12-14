"""BeyondMimic's MotionOnPolicyRunner with the G1 Dance Studio additions. scripts/train_clip.sh puts this folder on
PYTHONPATH; the studio selects the runner with the Hydra override agent.class_name=studio_runner.StudioRunner.
Nothing changes for evaluation or playback (no log folder), and each addition below is off unless asked for.

In the run folder:
  network.json     the policy and value network shapes and activations, so that evaluation, playback and export
                   can rebuild a run whose network differs from BeyondMimic's default (net_args.py)
  fail_bins.json   per second of the clip: how many simulation steps were spent there and how many episodes were
                   reset there, by reset reason; one block per FAIL_BLOCK iterations
  early_stop.json  written when training stops early (below)

Environment:
  STUDIO_RESET_STD=<x>       after loading the start checkpoint, set the policy's exploration noise (action std) to x
  STUDIO_EARLY_STOP=<json>   keyword arguments of early_stop.StopRule; when the rule fires, the checkpoint of that
                             iteration is saved, early_stop.json is written and training ends normally
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time

import torch

from early_stop import StopRule
from whole_body_tracking.rl.rsl_rl.runners.my_on_policy_runner import MotionOnPolicyRunner

FAIL_BLOCK = 100
BODY_ERR = "Metrics/motion/error_body_pos"


class _EarlyStop(Exception):
    pass


class StudioRunner(MotionOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device="cpu", registry_name: str = None):
        super().__init__(env, train_cfg, log_dir, device, registry_name)
        self._dir, self._rule, self._fail = log_dir, None, None
        if log_dir is None:
            return
        os.makedirs(log_dir, exist_ok=True)
        self._write("network.json", {k: {"hidden_dims": [int(x) for x in train_cfg[k]["hidden_dims"]],
                                         "activation": str(train_cfg[k]["activation"])}
                                     for k in ("actor", "critic") if k in train_cfg})
        spec = os.environ.get("STUDIO_EARLY_STOP")
        if spec:
            self._rule = StopRule(**json.loads(spec))
            print(f"[studio] early stop: {spec}", flush=True)
        self._setup_fail_bins()
        log = self.logger.log

        def log_and_check(*args, **kw):
            body = self._extra_mean(BODY_ERR)  # read before log() clears the episode extras
            log(*args, **kw)
            self._after_iteration(kw.get("it", args[0] if args else None), body)

        self.logger.log = log_and_check

    # ------------------------------------------------------------------------------------------------ training loop
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        except _EarlyStop:
            if self.logger.writer is not None:
                self.logger.stop_logging_writer()
            return
        self._flush_fail(self.current_learning_iteration)

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None):
        infos = super().load(path, load_cfg, strict, map_location)
        std = os.environ.get("STUDIO_RESET_STD")
        if std and self._dir is not None:
            dist = self.alg.get_policy().distribution
            with torch.no_grad():
                if hasattr(dist, "std_param"):
                    dist.std_param.fill_(float(std))
                elif hasattr(dist, "log_std_param"):
                    dist.log_std_param.fill_(math.log(float(std)))
                else:
                    raise RuntimeError("cannot reset the exploration noise of this policy distribution")
            print(f"[studio] exploration noise (action std) reset to {float(std)}", flush=True)
        return infos

    def _after_iteration(self, it: int | None, body: float | None) -> None:
        if it is None:
            return
        self._count_iteration(it)
        if self._rule is None or body is None or not self.logger.lenbuffer:
            return
        why = self._rule.add(it, statistics.mean(self.logger.lenbuffer), body)
        if not why:
            return
        self.current_learning_iteration = it
        name = f"model_{it}.pt"
        self.save(os.path.join(self.logger.log_dir, name))
        self._flush_fail(it)
        self._write("early_stop.json", {"iteration": it, "checkpoint": name, "reason": why,
                                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        print(f"[studio] stopping early at iteration {it}: {why}", flush=True)
        raise _EarlyStop()

    def _extra_mean(self, key: str) -> float | None:
        vals = []
        for e in self.logger.ep_extras:
            v = e.get(key)
            if v is None:
                continue
            t = v if isinstance(v, torch.Tensor) else torch.tensor([float(v)])
            vals.append(t.detach().float().reshape(-1).cpu())
        return torch.cat(vals).mean().item() if vals else None

    # ------------------------------------------------------------------------------------------------ failure timeline
    def _setup_fail_bins(self) -> None:
        try:
            env = self.env.unwrapped
            cmd, tm = env.command_manager.get_term("motion"), env.termination_manager
            terms = [t for t in tm.active_terms if not getattr(tm.get_term_cfg(t), "time_out", False)]
            n, total = int(cmd.bin_count), int(cmd.motion.time_step_total)
        except Exception as e:  # keep training even if the timeline cannot be recorded
            print(f"[studio] no failure timeline: {e}", flush=True)
            return
        dev = cmd.device
        f = self._fail = {"terms": terms, "n": n, "visits": torch.zeros(n, device=dev, dtype=torch.long),
                          "fails": torch.zeros(len(terms), n, device=dev, dtype=torch.long), "start": None,
                          "blocks": [], "meta": {"bins": n, "steps": total, "step_s": float(env.step_dt),
                                                 "clip_s": total * float(env.step_dt), "terms": terms,
                                                 "block": FAIL_BLOCK}}

        def bins():
            return torch.clamp((cmd.time_steps * n) // max(total, 1), 0, n - 1)

        sample = cmd._adaptive_sampling

        def sample_and_count(env_ids):
            failed = tm.terminated[env_ids]
            if torch.any(failed):
                b = bins()[env_ids]
                left = failed.clone()
                for j, t in enumerate(terms):  # each reset is counted once, under the first reason that fired
                    m = tm.get_term(t)[env_ids] & left
                    if torch.any(m):
                        f["fails"][j] += torch.bincount(b[m], minlength=n)
                        left &= ~m
            sample(env_ids)

        update = cmd._update_command

        def update_and_count():
            f["visits"] += torch.bincount(bins(), minlength=n)
            update()

        cmd._adaptive_sampling = sample_and_count
        cmd._update_command = update_and_count

    def _count_iteration(self, it: int) -> None:
        f = self._fail
        if f is None:
            return
        if f["start"] is None:
            f["start"] = it
        if it - f["start"] + 1 >= FAIL_BLOCK:
            self._flush_fail(it)

    def _flush_fail(self, it: int) -> None:
        f = self._fail
        if f is None or f["start"] is None or it < f["start"]:
            return
        f["blocks"].append({"from": f["start"], "to": it, "visits": f["visits"].tolist(),
                            "fails": {t: f["fails"][j].tolist() for j, t in enumerate(f["terms"])}})
        f["visits"].zero_()
        f["fails"].zero_()
        f["start"] = it + 1
        self._write("fail_bins.json", {**f["meta"], "blocks": f["blocks"]})

    def _write(self, name: str, data: dict) -> None:
        path = os.path.join(self._dir, name)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)
