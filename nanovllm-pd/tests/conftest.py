"""Pytest path setup for nanovllm-pd research tests."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1]
for p in (ROOT / "vllm-lab", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))
