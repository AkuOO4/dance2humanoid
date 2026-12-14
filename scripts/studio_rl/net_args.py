#!/usr/bin/env python3
"""Print the Hydra overrides that rebuild the networks of the run a checkpoint belongs to, one per line, for play.py
and eval_policy.py (a checkpoint only loads into networks of its own shape). Reads network.json, which
studio_runner.py writes into each run folder. Prints nothing for runs with BeyondMimic's default networks or without
network.json (runs trained before the studio's network settings, which all used the default). Stdlib only.

Usage: net_args.py <checkpoint.pt | run folder>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = {"hidden_dims": [512, 256, 128], "activation": "elu"}
ACTIVATIONS = {"elu", "selu", "relu", "crelu", "lrelu", "tanh", "sigmoid", "softplus", "gelu", "swish", "mish"}


def overrides(path: str | Path) -> list[str]:
    p = Path(path)
    f = (p if p.is_dir() else p.parent) / "network.json"
    if not f.exists():
        return []
    net = json.loads(f.read_text())
    out = []
    for part in ("actor", "critic"):
        cfg = net.get(part) or {}
        dims = [int(x) for x in cfg.get("hidden_dims", DEFAULT["hidden_dims"])]
        act = str(cfg.get("activation", DEFAULT["activation"]))
        if not dims or not all(1 <= x <= 8192 for x in dims) or act not in ACTIVATIONS:
            raise SystemExit(f"unexpected network in {f}: {cfg}")
        if dims != DEFAULT["hidden_dims"]:
            out.append(f"agent.{part}.hidden_dims=[{','.join(map(str, dims))}]")
        if act != DEFAULT["activation"]:
            out.append(f"agent.{part}.activation={act}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = overrides(sys.argv[1])
    if out:  # nothing at all for default networks: an empty line would reach Hydra as an empty override
        print("\n".join(out))
