"""Shared paths for ConditionalFlowMatching example notebooks.

Import this module from notebooks under ``Examples/ConditionalFlowMatching/`` so
``flow_matching`` resolves correctly regardless of whether the Jupyter cwd is
this folder, ``Examples/``, or the repo root.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE
while _REPO != _REPO.parent:
    if (_REPO / "flow_matching").is_dir():
        break
    _REPO = _REPO.parent
else:
    raise RuntimeError(f"Could not find repo root containing flow_matching (started from {_HERE})")

REPO_ROOT: Path = _REPO
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CKPT_DIR: Path = REPO_ROOT / "flow_matching" / "ConditionalFlowMatching" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR: Path = REPO_ROOT / "flow_matching" / "ConditionalFlowMatching" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH: Path = CKPT_DIR / "cfm_linear_5k.pt"
METRICS_PATH: Path = CKPT_DIR / "posterior_metrics_last.npz"
PAIR_DATA_PATH: Path = DATA_DIR / "cfm_training_pairs.npz"
TUPLE_DATA_PATH: Path = DATA_DIR / "cfm_training_tuples_demo.npz"
