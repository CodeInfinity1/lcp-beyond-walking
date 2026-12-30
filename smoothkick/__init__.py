"""Smooth policies for a kick: Lipschitz-constrained policies, rebuilt and changed."""

import sys
from pathlib import Path

KICK_REPO = Path(__file__).parents[1] / "third_party/g1-penalty-kick"
if not (KICK_REPO / "g1kick").is_dir():
    raise ImportError("The robot is missing. Run: git submodule update --init")
sys.path.insert(0, str(KICK_REPO))
