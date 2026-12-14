"""Training settings of the G1 Dance Studio: the option schema the training form is drawn from, their checks, and the
train.py arguments they turn into. Pure Python (no I/O), so tests and scripts/check_train_defaults.py can import it.
"""

from __future__ import annotations

import json
import re

from errors import StudioError

# Training settings beyond iterations, simulations and starting point. The training form (static/app.js) is drawn
# from this list. Each setting maps to Hydra overrides of BeyondMimic's config (paths below; see
# third_party/whole_body_tracking/.../tracking_env_cfg.py and config/g1/agents/rsl_rl_ppo_cfg.py), a train.py option
# or the studio runner (scripts/studio_rl/studio_runner.py). Defaults are BeyondMimic's, and only values that differ
# from them are passed, so a run with the defaults trains exactly as before. "factor" converts the value shown to
# the config's unit (cm to m, a positive penalty to a negative weight).
TRAIN_GROUPS = (
    ("stop", "Stop early", "Ends training once it stops improving; the last checkpoint is then evaluated as usual. "
     "Training numbers include exploration noise and pushes, so they run higher than the evaluation's."),
    ("run", "Run", None),
    ("rewards", "Rewards", "What the robot earns on each step for following the dancer. Weight: how much it counts. "
     "Tolerance: the error at which that reward drops to about a third."),
    ("penalties", "Penalties", "Subtracted on each step; higher means smoother or more careful, but less exact."),
    ("resets", "Resets", "An episode ends early, counted as a fall, when the robot drifts this far from the dancer. "
     "Looser limits can help a hard dance start learning; tighter ones make it track closer."),
    ("focus", "Practise the hard parts", "Episodes start at random points of the clip, more often just before "
     "the seconds where the robot keeps falling."),
    ("network", "Policy network", "Sizes of the policy and value networks. Starting from another policy keeps its network."),
    ("ppo", "Learning (PPO)", None),
)
_R = "env.rewards."
TRAIN_OPTS = (
    {"key": "stop_early", "group": "stop", "kind": "bool", "default": False, "label": "Stop early when it stops improving"},
    {"key": "stop_min", "group": "stop", "kind": "int", "default": 2000, "min": 100, "max": 100000, "step": 100,
     "label": "Not before iteration"},
    {"key": "stop_eplen", "group": "stop", "kind": "float", "default": 90, "min": 10, "max": 100, "step": 1,
     "label": "Episodes last at least (% of 10 s)"},
    {"key": "stop_body", "group": "stop", "kind": "float", "default": 6.0, "min": 0.5, "max": 50, "step": 0.1,
     "label": "Body error at most (cm)"},
    {"key": "stop_window", "group": "stop", "kind": "int", "default": 2000, "min": 200, "max": 20000, "step": 100,
     "label": "Compared with (iterations earlier)"},
    {"key": "stop_gain", "group": "stop", "kind": "float", "default": 2.0, "min": 0, "max": 100, "step": 0.5,
     "label": "Improved by less than (%)"},

    {"key": "seed", "group": "run", "kind": "int", "default": 42, "min": 0, "max": 2**31 - 1, "step": 1,
     "label": "Random seed", "arg": "--seed", "hint": "Same seed and settings, same run (up to GPU noise)."},
    {"key": "save_every", "group": "run", "kind": "int", "default": 500, "min": 50, "max": 5000, "step": 50,
     "label": "Save a checkpoint every (iterations)", "paths": ["agent.save_interval"],
     "hint": "Resume and evaluation start from saved checkpoints; each is about 7 MB."},

    {"key": "w_anchor_pos", "group": "rewards", "row": "Torso position", "col": "Weight", "kind": "float",
     "default": 0.5, "min": 0, "max": 100, "step": 0.1, "paths": [_R + "motion_global_anchor_pos.weight"]},
    {"key": "s_anchor_pos", "group": "rewards", "row": "Torso position", "col": "Tolerance", "unit": "cm",
     "kind": "float", "default": 30, "min": 1, "max": 500, "step": 1, "factor": 0.01,
     "paths": [_R + "motion_global_anchor_pos.params.std"]},
    {"key": "w_anchor_ori", "group": "rewards", "row": "Torso orientation", "col": "Weight", "kind": "float",
     "default": 0.5, "min": 0, "max": 100, "step": 0.1, "paths": [_R + "motion_global_anchor_ori.weight"]},
    {"key": "s_anchor_ori", "group": "rewards", "row": "Torso orientation", "col": "Tolerance", "unit": "rad",
     "kind": "float", "default": 0.4, "min": 0.01, "max": 6.3, "step": 0.05,
     "paths": [_R + "motion_global_anchor_ori.params.std"]},
    {"key": "w_body_pos", "group": "rewards", "row": "Body part positions", "col": "Weight", "kind": "float",
     "default": 1.0, "min": 0, "max": 100, "step": 0.1, "paths": [_R + "motion_body_pos.weight"]},
    {"key": "s_body_pos", "group": "rewards", "row": "Body part positions", "col": "Tolerance", "unit": "cm",
     "kind": "float", "default": 30, "min": 1, "max": 500, "step": 1, "factor": 0.01,
     "paths": [_R + "motion_body_pos.params.std"]},
    {"key": "w_body_ori", "group": "rewards", "row": "Body part orientations", "col": "Weight", "kind": "float",
     "default": 1.0, "min": 0, "max": 100, "step": 0.1, "paths": [_R + "motion_body_ori.weight"]},
    {"key": "s_body_ori", "group": "rewards", "row": "Body part orientations", "col": "Tolerance", "unit": "rad",
     "kind": "float", "default": 0.4, "min": 0.01, "max": 6.3, "step": 0.05,
     "paths": [_R + "motion_body_ori.params.std"]},
    {"key": "w_body_vel", "group": "rewards", "row": "Body part speeds", "col": "Weight", "kind": "float",
     "default": 1.0, "min": 0, "max": 100, "step": 0.1, "paths": [_R + "motion_body_lin_vel.weight"]},
    {"key": "s_body_vel", "group": "rewards", "row": "Body part speeds", "col": "Tolerance", "unit": "m/s",
     "kind": "float", "default": 1.0, "min": 0.01, "max": 20, "step": 0.1,
     "paths": [_R + "motion_body_lin_vel.params.std"]},
    {"key": "w_body_angvel", "group": "rewards", "row": "Body part turn rates", "col": "Weight", "kind": "float",
     "default": 1.0, "min": 0, "max": 100, "step": 0.1, "paths": [_R + "motion_body_ang_vel.weight"]},
    {"key": "s_body_angvel", "group": "rewards", "row": "Body part turn rates", "col": "Tolerance", "unit": "rad/s",
     "kind": "float", "default": 3.14, "min": 0.01, "max": 50, "step": 0.1,
     "paths": [_R + "motion_body_ang_vel.params.std"]},

    {"key": "p_action_rate", "group": "penalties", "kind": "float", "default": 0.1, "min": 0, "max": 100,
     "step": 0.05, "factor": -1, "label": "Jerky actions (change between steps)", "paths": [_R + "action_rate_l2.weight"]},
    {"key": "p_joint_limit", "group": "penalties", "kind": "float", "default": 10, "min": 0, "max": 1000, "step": 1,
     "factor": -1, "label": "Joints at their limits", "paths": [_R + "joint_limit.weight"]},
    {"key": "p_contacts", "group": "penalties", "kind": "float", "default": 0.1, "min": 0, "max": 100, "step": 0.05,
     "factor": -1, "label": "Contacts other than feet and hands", "paths": [_R + "undesired_contacts.weight"]},

    {"key": "r_torso_z", "group": "resets", "kind": "float", "default": 25, "min": 2, "max": 200, "step": 1,
     "factor": 0.01, "label": "Torso height off by more than (cm)", "paths": ["env.terminations.anchor_pos.params.threshold"]},
    {"key": "r_ee_z", "group": "resets", "kind": "float", "default": 25, "min": 2, "max": 200, "step": 1,
     "factor": 0.01, "label": "A foot or hand height off by more than (cm)",
     "paths": ["env.terminations.ee_body_pos.params.threshold"]},
    {"key": "r_tilt", "group": "resets", "kind": "float", "default": 0.8, "min": 0.05, "max": 2, "step": 0.05,
     "label": "Torso tilt off by more than", "paths": ["env.terminations.anchor_ori.params.threshold"],
     "hint": "1 − cos of the tilt difference: 0.8 is about 78° when the dancer stands upright, 0.3 about 46°."},

    {"key": "a_uniform", "group": "focus", "kind": "float", "default": 0.1, "min": 0, "max": 100, "step": 0.05,
     "label": "Spread over the whole clip", "paths": ["env.commands.motion.adaptive_uniform_ratio"],
     "hint": "Higher starts episodes more evenly; lower focuses on the seconds where it falls."},
    {"key": "a_alpha", "group": "focus", "kind": "float", "default": 0.001, "min": 0.00001, "max": 1, "step": 0.0005,
     "label": "Update rate of the fall counts", "paths": ["env.commands.motion.adaptive_alpha"],
     "hint": "Per simulation step: 0.001 remembers about the last 1000 steps (40 iterations)."},
    {"key": "a_kernel", "group": "focus", "kind": "int", "default": 1, "min": 1, "max": 10, "step": 1,
     "label": "Seconds before a fall that are practised too", "paths": ["env.commands.motion.adaptive_kernel_size"]},
    {"key": "a_lambda", "group": "focus", "kind": "float", "default": 0.8, "min": 0, "max": 1, "step": 0.05,
     "label": "Share kept per earlier second", "paths": ["env.commands.motion.adaptive_lambda"]},

    {"key": "actor_dims", "group": "network", "kind": "dims", "default": "512, 256, 128",
     "label": "Policy layers", "paths": ["agent.actor.hidden_dims"], "hint": "Neurons per hidden layer, e.g. 1024, 512, 256."},
    {"key": "critic_dims", "group": "network", "kind": "dims", "default": "512, 256, 128",
     "label": "Value layers", "paths": ["agent.critic.hidden_dims"]},
    {"key": "activation", "group": "network", "kind": "choice", "default": "elu", "label": "Activation",
     "choices": [["elu", "ELU"], ["relu", "ReLU"], ["lrelu", "Leaky ReLU"], ["selu", "SELU"], ["gelu", "GELU"],
                 ["swish", "Swish (SiLU)"], ["tanh", "tanh"]],
     "paths": ["agent.actor.activation", "agent.critic.activation"]},
    {"key": "init_std", "group": "network", "kind": "float", "default": 1.0, "min": 0.05, "max": 3, "step": 0.05,
     "label": "Starting exploration noise", "paths": ["agent.actor.distribution_cfg.init_std"],
     "hint": "Action noise of a new policy (from scratch)."},
    {"key": "reset_std", "group": "network", "kind": "opt_float", "default": None, "min": 0.05, "max": 3, "step": 0.05,
     "label": "Reset the starting policy's noise to", "env": "STUDIO_RESET_STD", "placeholder": "keep its own",
     "hint": "Only when starting from another policy. A trained policy explores little (Thattadavu1: 0.17), "
             "which can stop it learning a new dance; 0.3 to 0.5 lets it explore again."},

    {"key": "lr", "group": "ppo", "kind": "float", "default": 0.001, "min": 0.000001, "max": 0.1, "step": 0.0001,
     "label": "Learning rate", "paths": ["agent.algorithm.learning_rate"]},
    {"key": "schedule", "group": "ppo", "kind": "choice", "default": "adaptive", "label": "Learning rate schedule",
     "choices": [["adaptive", "Adaptive (keeps each update near the target KL)"], ["fixed", "Fixed"]],
     "paths": ["agent.algorithm.schedule"]},
    {"key": "desired_kl", "group": "ppo", "kind": "float", "default": 0.01, "min": 0.0001, "max": 1, "step": 0.001,
     "label": "Target KL per update", "paths": ["agent.algorithm.desired_kl"]},
    {"key": "entropy", "group": "ppo", "kind": "float", "default": 0.005, "min": 0, "max": 0.5, "step": 0.001,
     "label": "Exploration bonus (entropy)", "paths": ["agent.algorithm.entropy_coef"]},
    {"key": "gamma", "group": "ppo", "kind": "float", "default": 0.99, "min": 0.5, "max": 0.9999, "step": 0.001,
     "label": "Discount (gamma)", "paths": ["agent.algorithm.gamma"]},
    {"key": "lam", "group": "ppo", "kind": "float", "default": 0.95, "min": 0.5, "max": 1, "step": 0.01,
     "label": "GAE lambda", "paths": ["agent.algorithm.lam"]},
    {"key": "clip", "group": "ppo", "kind": "float", "default": 0.2, "min": 0.01, "max": 1, "step": 0.01,
     "label": "Clip range", "paths": ["agent.algorithm.clip_param"]},
    {"key": "epochs", "group": "ppo", "kind": "int", "default": 5, "min": 1, "max": 50, "step": 1,
     "label": "Epochs per update", "paths": ["agent.algorithm.num_learning_epochs"]},
    {"key": "minibatches", "group": "ppo", "kind": "int", "default": 4, "min": 1, "max": 256, "step": 1,
     "label": "Mini-batches per epoch", "paths": ["agent.algorithm.num_mini_batches"]},
    {"key": "steps", "group": "ppo", "kind": "int", "default": 24, "min": 4, "max": 256, "step": 1,
     "label": "Steps per simulation per iteration", "paths": ["agent.num_steps_per_env"]},
    {"key": "grad_norm", "group": "ppo", "kind": "float", "default": 1.0, "min": 0.01, "max": 100, "step": 0.1,
     "label": "Gradient clipping (max norm)", "paths": ["agent.algorithm.max_grad_norm"]},
)
for _o in TRAIN_OPTS:
    _o.setdefault("label", f"{_o.get('row')} {str(_o.get('col')).lower()}")
TRAIN_OPT = {o["key"]: o for o in TRAIN_OPTS}
NETWORK_KEYS = ("actor_dims", "critic_dims", "activation")
STUDIO_RUNNER = "agent.class_name=studio_runner.StudioRunner"


# -------------------------------------------------------------------------------------------------------------------
# checks

def num(v, lo, hi, what, integer=False):
    try:
        x = int(v) if integer else float(v)
    except (TypeError, ValueError):
        raise StudioError(f"{what} must be a number.") from None
    if not lo <= x <= hi:
        raise StudioError(f"{what} must be between {lo} and {hi}.")
    return x


def as_bool(v) -> bool:
    return v is True or v in (1, "1", "true", "on")


def parse_dims(v, what: str) -> list[int]:
    parts = [x for x in re.split(r"[\s,x×-]+", str(v if v is not None else "").strip()) if x]
    try:
        dims = [int(x) for x in parts]
    except ValueError:
        raise StudioError(f"{what}: give the neurons per layer as numbers, e.g. 512, 256, 128.") from None
    if not 1 <= len(dims) <= 6 or not all(8 <= d <= 4096 for d in dims):
        raise StudioError(f"{what}: 1 to 6 layers of 8 to 4096 neurons each.")
    return dims


def check_opt(o: dict, v):
    """One training setting from the form, as a clean value (dims as "a, b, c"); raises StudioError."""
    what, kind = o["label"], o["kind"]
    if kind == "bool":
        return as_bool(v)
    if kind == "choice":
        if v not in [c[0] for c in o["choices"]]:
            raise StudioError(f"{what}: unknown choice.")
        return v
    if kind == "dims":
        return ", ".join(map(str, parse_dims(v, what)))
    if kind == "opt_float" and (v is None or str(v).strip() == ""):
        return None
    x = num(v, o["min"], o["max"], what, integer=kind == "int")
    return x if kind == "int" else float(x)


def same_value(o: dict, v) -> bool:
    d = o["default"]
    if o["kind"] == "dims":
        return parse_dims(v, o["label"]) == parse_dims(d, o["label"])
    if o["kind"] in ("float", "opt_float") and v is not None and d is not None:
        return abs(float(v) - float(d)) <= 1e-12 * max(1.0, abs(float(d)))
    return v == d


def check_train_opts(p: dict) -> dict:
    """Every training option of p as a clean value (missing ones get their default); raises StudioError."""
    for o in TRAIN_OPTS:
        p[o["key"]] = check_opt(o, p.get(o["key"], o["default"]))
    return p


def hydra_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, list):
        return "[" + ",".join(hydra_value(x) for x in v) + "]"
    if not re.fullmatch(r"[a-z]+", str(v)):  # choices only (validated against the list above)
        raise StudioError("Unexpected setting value.")
    return str(v)


def train_args(p: dict, start: int, warm: bool) -> tuple[list[str], dict[str, str]]:
    """train.py arguments and environment for checked settings: only those that differ from the defaults."""
    args, env = [STUDIO_RUNNER], {}
    for o in TRAIN_OPTS:
        v = p[o["key"]]
        if o["group"] == "stop" or same_value(o, v):
            continue
        v = config_value(o, v)
        if o.get("arg"):
            args += [o["arg"], hydra_value(v)]
        for path in o.get("paths", []):
            args.append(f"{path}={hydra_value(v)}")
        if o.get("env") and (o["key"] != "reset_std" or warm):
            env[o["env"]] = repr(float(v))
    if p["save_every"] != TRAIN_OPT["save_every"]["default"]:
        env["SAVE_EVERY"] = str(p["save_every"])
    if p["stop_early"]:
        env["STUDIO_EARLY_STOP"] = json.dumps(stop_rule(p, start))
    return args, env


def stop_rule(p: dict, start: int = 0) -> dict:
    return {"min_it": int(p["stop_min"]), "eplen_pct": float(p["stop_eplen"]), "body_cm": float(p["stop_body"]),
            "window": int(p["stop_window"]), "gain_pct": float(p["stop_gain"]), "start_it": int(start)}


def changed_settings(p: dict | None) -> list[dict]:
    """Settings of a run that differ from BeyondMimic's defaults, for the runs table and the export README."""
    out = []
    for o in TRAIN_OPTS:
        if not p or o["key"] not in p or o["group"] == "stop" and o["key"] != "stop_early":
            continue
        try:
            if same_value(o, p[o["key"]]):
                continue
        except StudioError:
            continue
        v = p[o["key"]]
        if o["key"] == "stop_early":
            v = (f"after {p.get('stop_min')}+ iterations, episodes ≥ {p.get('stop_eplen')}%, body ≤ "
                 f"{p.get('stop_body')} cm, < {p.get('stop_gain')}% better over {p.get('stop_window')} iterations")
        out.append({"key": o["key"], "group": o["group"], "label": o["label"], "value": v, "default": o["default"],
                    "unit": o.get("unit")})
    return out


def settings_line(c: dict) -> str:
    unit = f" {c['unit']}" if c.get("unit") else ""
    if c["key"] == "stop_early":
        return f"Stopped early when no longer improving ({c['value']})"
    default = "none" if c["default"] is None else f"{c['default']}{unit}"
    return f"{c['label']}: {c['value']}{unit} (default {default})"


def config_value(o: dict, v):
    """A setting as the config stores it: dims as a list, units converted with the option's factor."""
    if o["kind"] == "dims":
        return parse_dims(v, o["label"])
    if o["kind"] in ("float", "int") and "factor" in o:
        return round(float(v) * o["factor"], 10)
    return v


def default_config() -> dict[str, object]:
    """BeyondMimic's default for every config path the options set, as this schema states it (agent.seed for --seed)."""
    out = {}
    for o in TRAIN_OPTS:
        v = config_value(o, o["default"])
        if o.get("arg") == "--seed":
            out["agent.seed"] = v
        for path in o.get("paths", []):
            out[path] = v
    return out
