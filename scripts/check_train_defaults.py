#!/usr/bin/env python3
"""Check that the G1 Dance Studio's training defaults (studio/train_options.py) are still the tracker's.

The studio passes only the settings that differ from the defaults it states. If the tracker's own defaults change
(for example after an Isaac Lab or tracker upgrade), the studio would show one value and train with another. A run
trained with no overrides dumps the defaults it used in params/env.yaml and params/agent.yaml; this compares every
config path the studio sets with those files.

Usage (any Python with PyYAML, e.g. the Isaac Sim Python through scripts/isaaclab_run.sh, or envs/dev):
    python scripts/check_train_defaults.py <run folder trained without overrides>
    python scripts/check_train_defaults.py --write-fixture tests/fixtures/train_defaults.json <run folder>

scripts/smoke_test.sh runs it on its fresh run. Exit code 1 lists the paths that differ.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))
import train_options  # noqa: E402


def load_yaml(path: Path) -> dict:
    import yaml

    class Loader(yaml.SafeLoader):
        """SafeLoader plus the two Python tags Isaac Lab's dump_yaml writes (tuples and slices)."""

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda ld, node: list(ld.construct_sequence(node)))
    Loader.add_multi_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice",
                                 lambda ld, suffix, node: None)
    with open(path) as f:
        return yaml.load(f, Loader=Loader)


def lookup(cfg: dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def run_values(run_dir: Path) -> dict[str, object]:
    """Value of every studio config path in the run's dumped config (env.* in env.yaml, agent.* in agent.yaml)."""
    files = {"env": load_yaml(run_dir / "params/env.yaml"), "agent": load_yaml(run_dir / "params/agent.yaml")}
    out = {}
    for path in train_options.default_config():
        top, rest = path.split(".", 1)
        try:
            out[path] = lookup(files[top], rest)
        except KeyError:
            out[path] = "<missing>"
    return out


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def compare(actual: dict[str, object]) -> list[str]:
    expected = train_options.default_config()
    return [f"{p}: studio default {expected[p]!r}, run used {actual.get(p, '<missing>')!r}"
            for p in expected if not same(expected[p], actual.get(p, "<missing>"))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run folder with params/env.yaml and params/agent.yaml.")
    parser.add_argument("--write-fixture", type=Path, help="Also write the run's values to this JSON file.")
    args = parser.parse_args()
    missing = [f for f in ("params/env.yaml", "params/agent.yaml") if not (args.run_dir / f).is_file()]
    if missing:
        print(f"{args.run_dir}: no {' or '.join(missing)} (not a run folder, or the run never started)", file=sys.stderr)
        return 2
    actual = run_values(args.run_dir)
    if args.write_fixture:
        args.write_fixture.parent.mkdir(parents=True, exist_ok=True)
        args.write_fixture.write_text(json.dumps({"source": args.run_dir.name, "values": actual}, indent=2) + "\n")
    diffs = compare(actual)
    for d in diffs:
        print(f"[DIFF] {d}")
    print(f"{len(actual) - len(diffs)} of {len(actual)} studio defaults match {args.run_dir.name}")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
