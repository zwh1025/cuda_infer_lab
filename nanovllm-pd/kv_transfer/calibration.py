"""Task 8: calibration table fitting and loading for V3 adaptive scheduling."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

TABLE_SCHEMA = "kv-cost-v1"
CALIBRATION_SCHEMA = "kv-calibration-v1"
REQUIRED_META_KEYS = (
    "model",
    "kv_layout",
    "device_name",
    "backend",
    "slots",
)


def percentile(values: list[float], q: float) -> float | None:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    idx = max(1, min(len(vals), int(math.ceil(q * len(vals)))))
    return vals[idx - 1]


def make_config_id(meta: dict[str, Any]) -> str:
    keys = (
        "model",
        "kv_layout",
        "dtype",
        "backend",
        "slots",
        "device_name",
        "device_uuid",
        "capability",
        "block_bytes",
        "block_size",
        "layers",
        "heads",
        "head_dim",
    )
    payload = {k: meta.get(k) for k in keys if meta.get(k) is not None}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def fit(samples: list[dict]) -> dict:
    """Fit a cost table indexed by config_id, batch size and block count.

    Accepted sample fields:
      config_id, batch, blocks;
      import_ms (optional, idle import timing);
      interference_ms (optional, added existing-stream step latency);
      decode_step_ms (optional, baseline decode step p95/measurement);
      n (optional sample weight).
    """
    groups: dict[str, dict[int, dict[int, dict]]] = {}
    for s in samples:
        cfg = str(s.get("config_id") or s.get("config") or "default")
        batch = int(s.get("batch", 0))
        blocks = int(s.get("blocks", 0))
        g = (
            groups.setdefault(cfg, {})
            .setdefault(batch, {})
            .setdefault(blocks, {
                "import": [], "interference": [], "decode_step": [], "n": 0,
            })
        )
        g["n"] += int(s.get("n", 1) or 1)
        if s.get("import_ms") is not None:
            g["import"].append(float(s["import_ms"]))
        if s.get("interference_ms") is not None:
            g["interference"].append(float(s["interference_ms"]))
        if s.get("decode_step_ms") is not None:
            g["decode_step"].append(float(s["decode_step_ms"]))
        if (
            s.get("interference_ms") is None
            and s.get("step_ms") is not None
            and s.get("baseline_step_ms") is not None
        ):
            g["interference"].append(float(s["step_ms"]) - float(s["baseline_step_ms"]))
        if s.get("baseline_step_ms") is not None:
            g["decode_step"].append(float(s["baseline_step_ms"]))

    configs: dict[str, Any] = {}
    for cfg, batches in groups.items():
        b_out: dict[str, Any] = {}
        for batch, byk in sorted(batches.items()):
            baseline_vals: list[float] = []
            for g in byk.values():
                baseline_vals.extend(g["decode_step"])
            decode_p95 = percentile(baseline_vals, 0.95)
            k_out: dict[str, Any] = {}
            for k, g in sorted(byk.items()):
                imp = g["import"]
                inter = g["interference"]
                k_out[str(k)] = {
                    "n": int(g["n"]),
                    "import_ms": percentile(imp, 0.50) if imp else None,
                    "import_p50_ms": percentile(imp, 0.50) if imp else None,
                    "import_p95_ms": percentile(imp, 0.95) if imp else None,
                    "n_import": len(imp),
                    "interference_ms": percentile(inter, 0.95) if inter else None,
                    "interference_p50_ms": percentile(inter, 0.50) if inter else None,
                    "interference_p95_ms": percentile(inter, 0.95) if inter else None,
                    "n_interference": len(inter),
                }
            b_out[str(batch)] = {
                "blocks": k_out,
                "decode_step_p95_ms": decode_p95,
                "n": sum(g["n"] for g in byk.values()),
            }
        configs[cfg] = {
            "batches": b_out,
            "n": sum(b["n"] for b in b_out.values()),
        }
    table = {"schema": TABLE_SCHEMA, "configs": configs}
    table["table_id"] = hashlib.sha256(
        json.dumps(configs, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return table


def get_costs(
    table: dict,
    config_id: str,
    batch: int,
    *,
    kind: str = "interference",
) -> dict[int, float]:
    """Extract {blocks: cost_ms} for (config_id, batch)."""
    cfg = table.get("configs", {}).get(config_id)
    if cfg is None:
        return {}
    b = cfg.get("batches", {}).get(str(int(batch)))
    if b is None:
        return {}
    field = "interference_ms" if kind == "interference" else "import_ms"
    out: dict[int, float] = {}
    for k, entry in b.get("blocks", {}).items():
        val = entry.get(field)
        if val is not None:
            out[int(k)] = float(val)
    return out


def get_decode_step_p95(table: dict, config_id: str, batch: int) -> float | None:
    cfg = table.get("configs", {}).get(config_id)
    if cfg is None:
        return None
    b = cfg.get("batches", {}).get(str(int(batch)))
    return None if b is None else b.get("decode_step_p95_ms")


def save_calibration(
    path: str | Path,
    table: dict,
    meta: dict,
    samples: list[dict] | None = None,
) -> dict:
    data: dict[str, Any] = {
        "schema": CALIBRATION_SCHEMA,
        "meta": meta,
        "config_id": meta.get("config_id") or make_config_id(meta),
        "table_id": table.get("table_id"),
        "table": table,
        "sample_count": sum(int(s.get("n", 1) or 1) for s in (samples or [])),
    }
    if samples is not None:
        data["samples"] = samples
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def load_calibration(
    path: str | Path,
    expected_meta: dict,
    *,
    require_sample_count: bool = True,
) -> dict:
    """Load calibration and refuse mismatched hardware/model/cache config."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(
            f"unsupported calibration schema {data.get('schema')!r}, "
            f"expected {CALIBRATION_SCHEMA!r}"
        )
    meta = data.get("meta") or {}
    for key in REQUIRED_META_KEYS:
        if key not in meta or meta[key] is None:
            raise ValueError(f"calibration meta missing required key {key!r}")
        if key not in expected_meta:
            raise ValueError(f"expected_meta missing required key {key!r}")
    for key, want in expected_meta.items():
        if key not in meta:
            raise ValueError(f"calibration meta missing key {key!r}")
        got = meta[key]
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            ok = float(got) == float(want)
        else:
            ok = str(got) == str(want)
        if not ok:
            raise ValueError(
                f"calibration meta mismatch for {key!r}: got {got!r}, want {want!r}"
            )
    table = data.get("table") or {}
    if table.get("schema") != TABLE_SCHEMA:
        raise ValueError("calibration table schema mismatch")
    cfg_id = data.get("config_id") or make_config_id(meta)
    if cfg_id not in table.get("configs", {}):
        raise ValueError("calibration table missing config_id")
    sample_count = data.get("sample_count")
    if require_sample_count and (sample_count is None or int(sample_count) <= 0):
        raise ValueError("calibration has zero measurement samples")
    data["config_id"] = cfg_id
    return data
