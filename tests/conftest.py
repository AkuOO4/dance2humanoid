"""Shared setup for the CPU-only unit tests (Tier 1). No Isaac Sim, no GPU, no third-party checkouts required.

Run with the dev environment:  envs/dev/bin/python -m pytest tests
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKER_UTILS = ROOT / "third_party/whole_body_tracking/source/whole_body_tracking/whole_body_tracking/utils"

for p in (ROOT / "scripts", ROOT / "scripts/studio_rl", ROOT / "studio"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
