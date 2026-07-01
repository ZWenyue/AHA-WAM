#!/usr/bin/env python3
"""Offline Policy Diagnostics v2.

Implements the v2 evaluation plan in plan.md. Headline changes vs v1:

- Preserves the (step, chunk_offset) two-dimensional structure instead of
  averaging it away in ``load_csv``. This is what lets us compute the most
  important closed-loop metric: chunk decay.
- Adds Chunk Decay as a main module.
- Adds Spike Risk (single-step max error) as a safety metric.
- Switches from raw FlipRate to ExcessFlipRate = flip(pred) - flip(gt).
- Aggregates per group (arm / gripper / torso / chassis) with explicit
  weights, instead of averaging heterogeneous signals together.
- Computes per-phase (Q1..Q4) RMSE so task-critical phases are not hidden by
  averaging.
- Emits two PQS scores: open-loop (imitation) and closed-loop (deployment).

Outputs (CSV):
- v2_summary.csv     : per (model, group), module scores + pqs_open/closed
- v2_by_offset.csv   : per (model, group, offset), RMSE for decay curve
- v2_by_signal.csv   : per (model, signal), every atomic metric + bottleneck
- v2_by_phase.csv    : per (model, group, phase), phase RMSE

Only Python standard-library modules are used.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


DEFAULT_OUTPUT_SUMMARY = "0529ACOT/v2_summary.csv"
DEFAULT_OUTPUT_OFFSET = "0529ACOT/v2_by_offset.csv"
DEFAULT_OUTPUT_SIGNAL = "0529ACOT/v2_by_signal.csv"
DEFAULT_OUTPUT_PHASE = "0529ACOT/v2_by_phase.csv"

# Default schema for AHAWAM / FastWAM open-loop CSV exports.
DEFAULT_AHAWAM_STEP_COL = "time_step"
DEFAULT_AHAWAM_OFFSET_COL = "chunk_offset"
DEFAULT_AHAWAM_ERR_PREFIX = "abs_error_"
DEFAULT_CSV_GLOB = "episode_*.csv"
DIAGNOSTICS_OUTPUT_BASENAMES = frozenset(
    {
        "v2_summary.csv",
        "v2_by_offset.csv",
        "v2_by_signal.csv",
        "v2_by_phase.csv",
    }
)
DEFAULT_AVERAGE_LOG = "v2_average_scores.log"


# (name, csv, step_col, offset_col, error_prefix)
DEFAULT_MODELS_V2 = [
    ("rldx_1", "rldx1_openloop2_16_gripper.csv", "target_step", "chunk_offset", "error_"),
    ("pi0_5", "pi05_openloop3_16_12500.csv", "step", "horizon_index", "error_"),
    ("fastwam", "fastwam_openloop2_16_0526.csv", "time_step", "chunk_offset", "abs_error_"),
    ("molmoact2", "molmoact2_openloop2.csv", "target_step", "chunk_offset", "error_"),
    ("acot-vla","acot_openloop_fine.csv", "step", "horizon_index", "error_"),
]

SYNTHETIC_OFFSET0_COL = "__offset0__"


GROUP_PREFIXES: dict[str, tuple[str, ...]] = {
    "left_arm": ("left_arm_",),
    "right_arm": ("right_arm_",),
    "gripper": ("left_gripper", "right_gripper"),
    "torso": ("torso_",),
    "chassis_pose": ("chassis_pose_",),
    "chassis_velocity": ("chassis_velocity_",),
    "action": ("action_",),
}

# Higher-level "family" each group belongs to; the family weights drive the
# group-aware aggregation that fixes v1's gripper-dominates-arm problem.
GROUP_FAMILY: dict[str, str] = {
    "left_arm": "arm",
    "right_arm": "arm",
    "gripper": "gripper",
    "torso": "torso",
    "chassis_pose": "chassis",
    "chassis_velocity": "chassis",
    "action": "action",
    "other": "other",
}

DEFAULT_FAMILY_WEIGHTS: dict[str, float] = {
    "arm": 0.50,
    "gripper": 0.15,
    "torso": 0.15,
    "chassis": 0.15,
    "action": 0.05,
    "other": 0.00,
}

WEIGHTS_OPEN: dict[str, float] = {
    "tracking_score": 0.45,
    "smoothness_score": 0.25,
    "stability_score": 0.15,
    "task_score": 0.15,
}

WEIGHTS_CLOSED: dict[str, float] = {
    "tracking_score": 0.15,
    "chunk_decay_score": 0.25,
    "safety_score": 0.20,
    "smoothness_score": 0.20,
    "task_score": 0.20,
}

# Normalization upper bound for chunk-decay penalty. Decay ratio of 1 + R_REF
# (= 4x at R_REF=3) maps the score to 0.
DECAY_NORM_REF = 3.0

# Single-step normalized error above this is counted as a "spike".
SPIKE_THRESHOLD = 0.5

# Minimum GT span (raw signal units) below which a signal is treated as
# effectively constant. This floors range-normalization so near-constant signals
# (e.g. a torso pose that never moves in an episode) don't divide by ~0 and blow
# up normalized metrics. Signals whose true range falls below this floor also get
# their spike_risk marked invalid (NaN) so they don't pollute the safety score.
MIN_GT_RANGE = 1e-2


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class ModelSpec:
    name: str
    csv_path: Path
    step_col: str
    offset_col: str
    err_prefix: str  # kept for adapter completeness; computations recompute err


@dataclass
class ChunkSeries:
    """All inference outputs preserved without collapsing the offset axis."""

    # by_offset[offset] -> list[(step, {col_name: value, ...})], sorted by step
    by_offset: dict[int, list[tuple[float, dict[str, float]]]]
    signals: list[str]
    max_offset: int


@dataclass
class SignalMetricsV2:
    signal: str
    group: str
    # Open-loop tracking (offset=0 only)
    rmse_open: float
    nrmse_open: float
    ndtw: float
    p95_norm: float
    # Chunk decay
    rmse_at_0: float
    rmse_at_max: float
    decay_ratio: float
    decay_slope_norm: float
    # Smoothness (offset=0 pred sequence)
    mean_jerk: float
    peak_jerk: float
    tv_norm: float
    # Stability / Safety
    flip_rate_pred: float
    flip_rate_gt: float
    excess_flip_rate: float
    spike_risk: float
    spike_count: int
    # Task
    final_err_norm: float
    success: float
    # Phase
    rmse_q1: float
    rmse_q2: float
    rmse_q3: float
    rmse_q4: float
    # GT range used for normalization (kept so by_offset.csv can report nrmse).
    gt_range: float = 0.0
    # Convenience: chunk decay curve (kept for by_offset.csv)
    rmse_per_offset: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_csv_v2(spec: ModelSpec) -> ChunkSeries:
    raw: dict[int, dict[float, dict[str, float]]] = defaultdict(dict)
    signals: set[str] = set()
    max_offset = 0

    with spec.csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{spec.csv_path} is empty or missing a header")
        required_cols = [spec.step_col]
        if spec.offset_col != SYNTHETIC_OFFSET0_COL:
            required_cols.append(spec.offset_col)
        for required in required_cols:
            if required not in reader.fieldnames:
                raise ValueError(
                    f"{spec.csv_path} missing column {required!r}; "
                    f"adjust the schema in DEFAULT_MODELS_V2"
                )

        for col in reader.fieldnames:
            if col.startswith("gt_"):
                signals.add(col[3:])

        for row in reader:
            step = to_float(row.get(spec.step_col))
            off_raw = 0.0 if spec.offset_col == SYNTHETIC_OFFSET0_COL else to_float(row.get(spec.offset_col))
            if step is None or off_raw is None:
                continue
            off = int(off_raw)
            if off > max_offset:
                max_offset = off

            if step in raw[off]:
                # Duplicate (step, offset): keep the first record and skip
                # rather than averaging (averaging is exactly the v1 bug).
                continue

            store: dict[str, float] = {}
            for col, raw_value in row.items():
                value = to_float(raw_value)
                if value is not None:
                    store[col] = value
            raw[off][step] = store

    if not raw:
        raise ValueError(f"{spec.csv_path} contains no usable rows")

    by_offset = {
        off: sorted(step_map.items(), key=lambda x: x[0])
        for off, step_map in raw.items()
    }
    return ChunkSeries(by_offset=by_offset, signals=sorted(signals), max_offset=max_offset)


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------


def raw_range(values: Iterable[float]) -> float:
    """Unfloored GT span (max - min), ignoring NaNs. 0.0 when empty."""
    vals = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return 0.0
    return max(vals) - min(vals)


def safe_range(values: Iterable[float], minimum: float = MIN_GT_RANGE) -> float:
    r = raw_range(values)
    return r if r > minimum else minimum


def mean_ignore_nan(values: Iterable[float]) -> float:
    """Mean of values, skipping NaNs. Returns NaN if nothing valid remains."""
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[lo]
    weight = pos - lo
    return s[lo] * (1 - weight) + s[hi] * weight


def rmse_of_errors(errors: list[float]) -> float:
    if not errors:
        return 0.0
    return math.sqrt(sum(e * e for e in errors) / len(errors))


def mean_abs(values: list[float]) -> float:
    return sum(abs(v) for v in values) / len(values) if values else 0.0


def second_difference(values: list[float], dt: float) -> list[float]:
    denom = dt ** 2
    return [
        (values[i] - 2 * values[i - 1] + values[i - 2]) / denom
        for i in range(2, len(values))
    ]


def total_variation(values: list[float]) -> float:
    return sum(abs(values[i] - values[i - 1]) for i in range(1, len(values)))


def flip_rate(values: list[float], eps: float = 1e-12) -> float:
    signs = [0 if abs(v) <= eps else (1 if v > 0 else -1) for v in values]
    flips = 0
    pairs = 0
    for a, b in zip(signs, signs[1:]):
        if a == 0 or b == 0:
            continue
        pairs += 1
        flips += int(a != b)
    return flips / pairs if pairs else 0.0


def dtw_distance(gt: list[float], pred: list[float]) -> float:
    prev = [float("inf")] * (len(pred) + 1)
    prev[0] = 0.0
    for g in gt:
        curr = [float("inf")] * (len(pred) + 1)
        for j, p in enumerate(pred, start=1):
            curr[j] = abs(g - p) + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[-1]


def clamp01(value: float) -> float:
    if math.isnan(value):
        return 0.0
    return max(0.0, min(1.0, value))


def score_from_error(value: float) -> float:
    return 100.0 * clamp01(1.0 - value)


def group_for_signal(signal: str) -> str:
    for name, prefixes in GROUP_PREFIXES.items():
        if any(signal.startswith(p) for p in prefixes):
            return name
    return "other"


def linear_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den if den > 0 else 0.0


# ---------------------------------------------------------------------------
# Per-signal computation
# ---------------------------------------------------------------------------


def _empty_metrics(signal: str, group: str) -> SignalMetricsV2:
    return SignalMetricsV2(
        signal=signal,
        group=group,
        rmse_open=0.0,
        nrmse_open=0.0,
        ndtw=0.0,
        p95_norm=0.0,
        rmse_at_0=0.0,
        rmse_at_max=0.0,
        decay_ratio=1.0,
        decay_slope_norm=0.0,
        mean_jerk=0.0,
        peak_jerk=0.0,
        tv_norm=0.0,
        flip_rate_pred=0.0,
        flip_rate_gt=0.0,
        excess_flip_rate=0.0,
        spike_risk=0.0,
        spike_count=0,
        final_err_norm=0.0,
        success=0.0,
        rmse_q1=0.0,
        rmse_q2=0.0,
        rmse_q3=0.0,
        rmse_q4=0.0,
        rmse_per_offset=[],
    )


def compute_signal_metrics(
    cs: ChunkSeries,
    signal: str,
    dt: float,
    success_thr: float,
) -> SignalMetricsV2:
    group = group_for_signal(signal)
    gt_col = f"gt_{signal}"
    pred_col = f"pred_{signal}"

    # offset=0 sequence drives every per-time-series metric.
    rows0 = cs.by_offset.get(0, [])
    gt0: list[float] = []
    pred0: list[float] = []
    for _step, vals in rows0:
        g = vals.get(gt_col)
        p = vals.get(pred_col)
        if g is None or p is None:
            continue
        gt0.append(g)
        pred0.append(p)

    if len(gt0) < 3:
        return _empty_metrics(signal, group)

    raw_rng = raw_range(gt0)
    rng = raw_rng if raw_rng > MIN_GT_RANGE else MIN_GT_RANGE
    # A signal that barely moves within the episode has no meaningful scale to
    # normalize against; flag it so spike_risk is reported as invalid below.
    is_degenerate = raw_rng < MIN_GT_RANGE
    errs0 = [abs(g - p) for g, p in zip(gt0, pred0)]

    # --- Tracking (open-loop, offset=0) ---
    rmse_open = rmse_of_errors([g - p for g, p in zip(gt0, pred0)])
    nrmse_open = rmse_open / rng
    raw_dtw = dtw_distance(gt0, pred0)
    ndtw = raw_dtw / (len(gt0) * rng)
    p95_norm = percentile(errs0, 0.95) / rng

    # --- Chunk decay: RMSE per offset ---
    rmse_per_offset: list[float] = []
    for off in range(cs.max_offset + 1):
        rows = cs.by_offset.get(off, [])
        diffs: list[float] = []
        for _step, vals in rows:
            g = vals.get(gt_col)
            p = vals.get(pred_col)
            if g is None or p is None:
                continue
            diffs.append(g - p)
        rmse_per_offset.append(rmse_of_errors(diffs))

    rmse_at_0 = rmse_per_offset[0] if rmse_per_offset else 0.0
    rmse_at_max = rmse_per_offset[-1] if rmse_per_offset else 0.0
    decay_ratio = (rmse_at_max / rmse_at_0) if rmse_at_0 > 1e-12 else 1.0
    if rmse_at_0 > 1e-12:
        ys = [r / rmse_at_0 for r in rmse_per_offset]
        xs = [float(i) for i in range(len(rmse_per_offset))]
        decay_slope = linear_slope(xs, ys)
    else:
        decay_slope = 0.0

    # --- Smoothness on offset=0 pred sequence ---
    jerk = second_difference(pred0, dt)
    mean_jerk = (mean_abs(jerk) / rng) if jerk else 0.0
    peak_jerk = (max(abs(v) for v in jerk) / rng) if jerk else 0.0
    tv = total_variation(pred0)
    tv_norm = tv / (rng * max(len(pred0) - 1, 1))

    # --- Stability / Safety ---
    fr_pred = flip_rate(pred0)
    fr_gt = flip_rate(gt0)
    excess_flip = max(0.0, fr_pred - fr_gt)
    if is_degenerate:
        # Near-constant GT: range-normalized spike risk is meaningless, so mark
        # it invalid (NaN) rather than dividing by the artificial floor. NaN is
        # excluded from the safety score and from mean_spike_risk aggregation.
        spike_risk = float("nan")
        spike_count = 0
    else:
        spike_risk = max(errs0) / rng
        spike_count = sum(1 for e in errs0 if (e / rng) > SPIKE_THRESHOLD)

    # --- Task ---
    final_err = abs(gt0[-1] - pred0[-1])
    final_err_norm = final_err / rng
    success = 1.0 if final_err <= success_thr * rng else 0.0

    # --- Per-phase ---
    n = len(errs0)
    bounds = [(0, n // 4), (n // 4, n // 2), (n // 2, 3 * n // 4), (3 * n // 4, n)]
    q_rmse: list[float] = []
    for a, b in bounds:
        sub = errs0[a:b]
        q_rmse.append(math.sqrt(sum(e * e for e in sub) / len(sub)) if sub else 0.0)

    return SignalMetricsV2(
        signal=signal,
        group=group,
        rmse_open=rmse_open,
        nrmse_open=nrmse_open,
        ndtw=ndtw,
        p95_norm=p95_norm,
        rmse_at_0=rmse_at_0,
        rmse_at_max=rmse_at_max,
        decay_ratio=decay_ratio,
        decay_slope_norm=decay_slope,
        mean_jerk=mean_jerk,
        peak_jerk=peak_jerk,
        tv_norm=tv_norm,
        flip_rate_pred=fr_pred,
        flip_rate_gt=fr_gt,
        excess_flip_rate=excess_flip,
        spike_risk=spike_risk,
        spike_count=spike_count,
        final_err_norm=final_err_norm,
        success=success,
        rmse_q1=q_rmse[0],
        rmse_q2=q_rmse[1],
        rmse_q3=q_rmse[2],
        rmse_q4=q_rmse[3],
        gt_range=rng,
        rmse_per_offset=rmse_per_offset,
    )


# ---------------------------------------------------------------------------
# Module scoring + aggregation
# ---------------------------------------------------------------------------


def per_signal_module_scores(m: SignalMetricsV2) -> dict[str, float]:
    tracking = score_from_error((m.nrmse_open + m.ndtw + m.p95_norm) / 3.0)
    smoothness = score_from_error((m.mean_jerk + m.peak_jerk + m.tv_norm) / 3.0)
    stability = score_from_error(m.excess_flip_rate)
    safety_excess = score_from_error(m.excess_flip_rate)
    if math.isnan(m.spike_risk):
        # Degenerate (near-constant) signal: drop the invalid spike term and let
        # the flip-based term define safety on its own.
        safety = safety_excess
    else:
        safety_spike = score_from_error(m.spike_risk)
        safety = 0.5 * safety_excess + 0.5 * safety_spike

    decay_pen = max(0.0, m.decay_ratio - 1.0) / DECAY_NORM_REF
    chunk_decay = 100.0 * clamp01(1.0 - decay_pen)

    task = 100.0 * (0.5 * m.success + 0.5 * clamp01(1.0 - m.final_err_norm))

    return {
        "tracking_score": tracking,
        "smoothness_score": smoothness,
        "stability_score": stability,
        "safety_score": safety,
        "chunk_decay_score": chunk_decay,
        "task_score": task,
    }


def mean_dicts(dicts: list[dict[str, float]]) -> dict[str, float]:
    if not dicts:
        return {}
    keys = dicts[0].keys()
    return {k: sum(d[k] for d in dicts) / len(dicts) for k in keys}


def group_aware_mean(
    scores_by_group: dict[str, dict[str, float]],
    family_weights: dict[str, float],
) -> dict[str, float]:
    """Aggregate per-group module scores into a single dict using family weights."""
    if not scores_by_group:
        return {}
    keys = next(iter(scores_by_group.values())).keys()
    out: dict[str, float] = {}
    for k in keys:
        total_w = 0.0
        total_s = 0.0
        for group, scores in scores_by_group.items():
            family = GROUP_FAMILY.get(group, "other")
            w = family_weights.get(family, 0.0)
            if w <= 0:
                continue
            total_w += w
            total_s += w * scores[k]
        out[k] = total_s / total_w if total_w > 0 else 0.0
    return out


def pqs_open(scores: dict[str, float]) -> float:
    return sum(w * scores[k] for k, w in WEIGHTS_OPEN.items())


def pqs_closed(scores: dict[str, float]) -> float:
    return sum(w * scores[k] for k, w in WEIGHTS_CLOSED.items())


def bottleneck_metric(m: SignalMetricsV2) -> str:
    """Return the single normalized atomic metric that is worst for this signal."""
    candidates = {
        "nrmse_open": m.nrmse_open,
        "ndtw": m.ndtw,
        "p95_norm": m.p95_norm,
        "mean_jerk": m.mean_jerk,
        "peak_jerk": m.peak_jerk,
        "tv_norm": m.tv_norm,
        "excess_flip_rate": m.excess_flip_rate,
        "spike_risk": m.spike_risk,
        "decay_excess": max(0.0, m.decay_ratio - 1.0) / DECAY_NORM_REF,
        "final_err_norm": m.final_err_norm,
    }
    # Drop invalid (NaN) metrics such as spike_risk on near-constant signals.
    candidates = {k: v for k, v in candidates.items() if not math.isnan(v)}
    if not candidates:
        return "n/a"
    return max(candidates, key=lambda k: candidates[k])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def parse_model_arg(value: str) -> ModelSpec:
    parts = value.split(":")
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            "model must be name:csv_path:step_col:offset_col:err_prefix"
        )
    return ModelSpec(parts[0], Path(parts[1]), parts[2], parts[3], parts[4])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline policy diagnostics v2 (chunk-aware).")
    parser.add_argument(
        "--model",
        action="append",
        type=parse_model_arg,
        help=(
            "Model input formatted as name:csv_path:step_col:offset_col:err_prefix. "
            f"Use {SYNTHETIC_OFFSET0_COL} as offset_col for single-step open-loop CSVs. "
            "Can be passed multiple times. Defaults to the models in this repo."
        ),
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        help=(
            "Evaluate every *.csv in this directory (one episode per file) and append "
            "an averaged summary row. Uses --csv-step-col / --csv-offset-col / "
            "--csv-err-prefix for the schema."
        ),
    )
    parser.add_argument(
        "--model-name",
        default="model",
        help="Label for the averaged summary row when --csv-dir is used.",
    )
    parser.add_argument(
        "--csv-glob",
        default=DEFAULT_CSV_GLOB,
        help=(
            f"Glob for episode CSV files inside --csv-dir (default: {DEFAULT_CSV_GLOB}). "
            "Diagnostics output files (v2_*.csv) are always excluded."
        ),
    )
    parser.add_argument(
        "--csv-step-col",
        default=DEFAULT_AHAWAM_STEP_COL,
        help=f"Step column for --csv-dir mode (default: {DEFAULT_AHAWAM_STEP_COL}).",
    )
    parser.add_argument(
        "--csv-offset-col",
        default=DEFAULT_AHAWAM_OFFSET_COL,
        help=f"Offset column for --csv-dir mode (default: {DEFAULT_AHAWAM_OFFSET_COL}).",
    )
    parser.add_argument(
        "--csv-err-prefix",
        default=DEFAULT_AHAWAM_ERR_PREFIX,
        help=f"Error prefix for --csv-dir mode (default: {DEFAULT_AHAWAM_ERR_PREFIX}).",
    )
    parser.add_argument("--dt", type=float, default=1.0, help="Time interval between adjacent steps.")
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=0.05,
        help="Final-error threshold as a fraction of each signal's GT range.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--offset-output", default=None)
    parser.add_argument("--signal-output", default=None)
    parser.add_argument("--phase-output", default=None)
    parser.add_argument(
        "--average-log",
        default=None,
        help=(
            f"Path for the average-scores log when using --csv-dir "
            f"(default: <csv-dir>/{DEFAULT_AVERAGE_LOG})."
        ),
    )
    return parser.parse_args()


def shared_signals_across(models_signals: dict[str, list[str]]) -> list[str]:
    sets = [set(v) for v in models_signals.values()]
    return sorted(set.intersection(*sets)) if sets else []


def write_dicts(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def discover_csv_specs(
    csv_dir: Path,
    step_col: str,
    offset_col: str,
    err_prefix: str,
    pattern: str = DEFAULT_CSV_GLOB,
    exclude_names: Iterable[str] = (),
) -> list[ModelSpec]:
    exclude = DIAGNOSTICS_OUTPUT_BASENAMES | set(exclude_names)
    csv_paths = sorted(
        path
        for path in csv_dir.glob(pattern)
        if path.is_file() and path.name not in exclude
    )
    if not csv_paths:
        raise ValueError(
            f"No CSV files matched {pattern!r} in {csv_dir} "
            f"(excluding diagnostics outputs: {sorted(DIAGNOSTICS_OUTPUT_BASENAMES)})"
        )
    return [
        ModelSpec(csv_path.stem, csv_path, step_col, offset_col, err_prefix)
        for csv_path in csv_paths
    ]


def resolve_output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    if args.csv_dir is not None:
        out_dir = args.csv_dir
        return (
            Path(args.output) if args.output else out_dir / "v2_summary.csv",
            Path(args.offset_output) if args.offset_output else out_dir / "v2_by_offset.csv",
            Path(args.signal_output) if args.signal_output else out_dir / "v2_by_signal.csv",
            Path(args.phase_output) if args.phase_output else out_dir / "v2_by_phase.csv",
        )
    return (
        Path(args.output or DEFAULT_OUTPUT_SUMMARY),
        Path(args.offset_output or DEFAULT_OUTPUT_OFFSET),
        Path(args.signal_output or DEFAULT_OUTPUT_SIGNAL),
        Path(args.phase_output or DEFAULT_OUTPUT_PHASE),
    )


def average_summary_rows(
    rows: list[dict[str, object]],
    model_name: str,
    episode_count: int,
) -> list[dict[str, object]]:
    """Average per-episode summary rows, grouped by ``group``."""
    by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_group[str(row["group"])].append(row)

    avg_rows: list[dict[str, object]] = []
    for group in sorted(by_group.keys()):
        group_rows = by_group[group]
        avg_row: dict[str, object] = {
            "model": model_name,
            "episode": "average",
            "episode_count": episode_count,
            "group": group,
        }
        numeric_keys = {
            k
            for k in group_rows[0].keys()
            if k not in {"model", "episode", "episode_count", "group"}
        }
        for key in sorted(numeric_keys):
            values = [
                float(row[key])
                for row in group_rows
                if row.get(key) is not None and not math.isnan(float(row[key]))
            ]
            avg_row[key] = sum(values) / len(values) if values else float("nan")
        avg_rows.append(avg_row)
    return avg_rows


@dataclass
class EvaluationOutputs:
    summary_rows: list[dict[str, object]]
    offset_rows: list[dict[str, object]]
    signal_rows: list[dict[str, object]]
    phase_rows: list[dict[str, object]]
    signal_count: int


def run_evaluation(
    specs: list[ModelSpec],
    dt: float,
    success_threshold: float,
    episode_label: str | None = None,
) -> EvaluationOutputs:
    series_by_model = {spec.name: load_csv_v2(spec) for spec in specs}
    signals = shared_signals_across({n: s.signals for n, s in series_by_model.items()})
    if not signals:
        raise ValueError("No gt_/pred_ signals shared across all model CSVs.")

    metrics_by_model: dict[str, list[SignalMetricsV2]] = {}
    for name, cs in series_by_model.items():
        metrics_by_model[name] = [
            compute_signal_metrics(cs, sig, dt, success_threshold) for sig in signals
        ]

    signal_rows: list[dict[str, object]] = []
    for name, metrics in metrics_by_model.items():
        for m in metrics:
            row: dict[str, object] = {"model": name, "group": m.group}
            if episode_label is not None:
                row["episode"] = episode_label
            d = asdict(m)
            d.pop("rmse_per_offset", None)
            row.update(d)
            row["bottleneck"] = bottleneck_metric(m)
            signal_rows.append(row)

    offset_rows: list[dict[str, object]] = []
    for name, metrics in metrics_by_model.items():
        per_group: dict[str, list[SignalMetricsV2]] = defaultdict(list)
        per_group["all"] = []
        for m in metrics:
            per_group[m.group].append(m)
            per_group["all"].append(m)
        for group, ms in per_group.items():
            if not ms:
                continue
            max_h = max(len(m.rmse_per_offset) for m in ms)
            for off in range(max_h):
                raw_vals: list[float] = []
                norm_vals: list[float] = []
                for m in ms:
                    if off >= len(m.rmse_per_offset):
                        continue
                    raw_vals.append(m.rmse_per_offset[off])
                    if m.gt_range > 1e-12:
                        norm_vals.append(m.rmse_per_offset[off] / m.gt_range)
                if not raw_vals:
                    continue
                row = {
                    "model": name,
                    "group": group,
                    "offset": off,
                    "rmse": sum(raw_vals) / len(raw_vals),
                    "rmse_normalized": (
                        sum(norm_vals) / len(norm_vals) if norm_vals else float("nan")
                    ),
                }
                if episode_label is not None:
                    row["episode"] = episode_label
                offset_rows.append(row)

    phase_rows: list[dict[str, object]] = []
    for name, metrics in metrics_by_model.items():
        per_group: dict[str, list[SignalMetricsV2]] = defaultdict(list)
        per_group["all"] = []
        for m in metrics:
            per_group[m.group].append(m)
            per_group["all"].append(m)
        for group, ms in per_group.items():
            if not ms:
                continue
            for phase_name, attr in [
                ("Q1", "rmse_q1"),
                ("Q2", "rmse_q2"),
                ("Q3", "rmse_q3"),
                ("Q4", "rmse_q4"),
            ]:
                row = {
                    "model": name,
                    "group": group,
                    "phase": phase_name,
                    "rmse": sum(getattr(m, attr) for m in ms) / len(ms),
                }
                if episode_label is not None:
                    row["episode"] = episode_label
                phase_rows.append(row)

    summary_rows: list[dict[str, object]] = []
    for name, metrics in metrics_by_model.items():
        per_group_metrics: dict[str, list[SignalMetricsV2]] = defaultdict(list)
        for m in metrics:
            per_group_metrics[m.group].append(m)

        per_group_scores: dict[str, dict[str, float]] = {}
        for group, ms in per_group_metrics.items():
            module_scores = [per_signal_module_scores(m) for m in ms]
            per_group_scores[group] = mean_dicts(module_scores)

        for group in sorted(per_group_scores.keys()):
            scores = per_group_scores[group]
            row = {
                "model": name,
                "group": group,
                "signal_count": len(per_group_metrics[group]),
                "pqs_open": pqs_open(scores),
                "pqs_closed": pqs_closed(scores),
            }
            if episode_label is not None:
                row["episode"] = episode_label
            row.update({k: scores[k] for k in scores})
            row["mean_decay_ratio"] = sum(m.decay_ratio for m in per_group_metrics[group]) / len(
                per_group_metrics[group]
            )
            row["mean_spike_risk"] = mean_ignore_nan(
                m.spike_risk for m in per_group_metrics[group]
            )
            row["mean_excess_flip_rate"] = sum(
                m.excess_flip_rate for m in per_group_metrics[group]
            ) / len(per_group_metrics[group])
            summary_rows.append(row)

        all_scores = group_aware_mean(per_group_scores, DEFAULT_FAMILY_WEIGHTS)
        all_row: dict[str, object] = {
            "model": name,
            "group": "all",
            "signal_count": len(metrics),
            "pqs_open": pqs_open(all_scores),
            "pqs_closed": pqs_closed(all_scores),
        }
        if episode_label is not None:
            all_row["episode"] = episode_label
        all_row.update({k: all_scores[k] for k in all_scores})
        all_row["mean_decay_ratio"] = sum(m.decay_ratio for m in metrics) / len(metrics)
        all_row["mean_spike_risk"] = mean_ignore_nan(m.spike_risk for m in metrics)
        all_row["mean_excess_flip_rate"] = sum(m.excess_flip_rate for m in metrics) / len(metrics)
        summary_rows.append(all_row)

    return EvaluationOutputs(
        summary_rows=summary_rows,
        offset_rows=offset_rows,
        signal_rows=signal_rows,
        phase_rows=phase_rows,
        signal_count=len(signals),
    )


def format_average_scores_text(
    avg_rows: list[dict[str, object]],
    episode_count: int,
) -> str | None:
    all_row = next((row for row in avg_rows if row.get("group") == "all"), None)
    if all_row is None:
        return None
    lines = [
        f"=== Average scores across {episode_count} episodes ===",
        f"  pqs_open:   {float(all_row['pqs_open']):.2f}",
        f"  pqs_closed: {float(all_row['pqs_closed']):.2f}",
    ]
    for key in sorted(all_row.keys()):
        if key.endswith("_score") and key not in {"pqs_open", "pqs_closed"}:
            lines.append(f"  {key}: {float(all_row[key]):.2f}")
    lines.extend(
        [
            f"  mean_decay_ratio:      {float(all_row['mean_decay_ratio']):.4f}",
            f"  mean_spike_risk:       {float(all_row['mean_spike_risk']):.4f}",
            f"  mean_excess_flip_rate: {float(all_row['mean_excess_flip_rate']):.4f}",
        ]
    )
    return "\n".join(lines) + "\n"


def print_average_scores(
    avg_rows: list[dict[str, object]],
    episode_count: int,
    log_path: Path | None = None,
) -> Path | None:
    text = format_average_scores_text(avg_rows, episode_count)
    if text is None:
        return None
    print(f"\n{text}", end="")
    if log_path is None:
        return None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(text)
    return log_path


def main() -> None:
    args = parse_args()
    if args.dt <= 0:
        raise ValueError("--dt must be positive")
    if args.success_threshold < 0:
        raise ValueError("--success-threshold must be non-negative")
    if args.csv_dir is not None and args.model:
        raise ValueError("Use either --csv-dir or --model, not both.")

    output_path, offset_output, signal_output, phase_output = resolve_output_paths(args)

    if args.csv_dir is not None:
        specs = discover_csv_specs(
            args.csv_dir,
            args.csv_step_col,
            args.csv_offset_col,
            args.csv_err_prefix,
            pattern=args.csv_glob,
            exclude_names=[
                output_path.name,
                offset_output.name,
                signal_output.name,
                phase_output.name,
            ],
        )
        episode_outputs: list[EvaluationOutputs] = []
        for spec in specs:
            episode_outputs.append(
                run_evaluation([spec], args.dt, args.success_threshold, episode_label=spec.name)
            )

        summary_rows = [row for out in episode_outputs for row in out.summary_rows]
        avg_summary_rows = average_summary_rows(summary_rows, args.model_name, len(specs))
        summary_rows.extend(avg_summary_rows)

        offset_rows = [row for out in episode_outputs for row in out.offset_rows]
        signal_rows = [row for out in episode_outputs for row in out.signal_rows]
        phase_rows = [row for out in episode_outputs for row in out.phase_rows]
        signal_count = episode_outputs[0].signal_count

        write_dicts(output_path, summary_rows)
        write_dicts(offset_output, offset_rows)
        write_dicts(signal_output, signal_rows)
        write_dicts(phase_output, phase_rows)

        print(
            f"Evaluated {len(specs)} CSV files in {args.csv_dir} "
            f"({signal_count} shared signals)."
        )
        print(
            f"Saved {output_path}, {offset_output}, {signal_output}, {phase_output}"
        )
        average_log_path = (
            Path(args.average_log)
            if args.average_log
            else args.csv_dir / DEFAULT_AVERAGE_LOG
        )
        saved_log = print_average_scores(avg_summary_rows, len(specs), average_log_path)
        if saved_log is not None:
            print(f"Saved {saved_log}")
        return

    specs: list[ModelSpec]
    if args.model:
        specs = args.model
    else:
        specs = [
            ModelSpec(name, Path(csv_path), step_col, offset_col, err_prefix)
            for name, csv_path, step_col, offset_col, err_prefix in DEFAULT_MODELS_V2
        ]

    outputs = run_evaluation(specs, args.dt, args.success_threshold)
    write_dicts(output_path, outputs.summary_rows)
    write_dicts(offset_output, outputs.offset_rows)
    write_dicts(signal_output, outputs.signal_rows)
    write_dicts(phase_output, outputs.phase_rows)

    print(
        f"Saved {output_path}, {offset_output}, {signal_output}, {phase_output} "
        f"for {len(specs)} models and {outputs.signal_count} shared signals."
    )


if __name__ == "__main__":
    main()
