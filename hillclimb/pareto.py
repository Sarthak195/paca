"""MAP-Elites + 3D Pareto Frontier Archive for PACA Hill-Climbing.

Tracks candidate codecs and external baselines (Zstd, LZ4, Brotli, XZ) across
3 primary objectives:
  1. Compression efficiency: minimize `bpb` (bits/byte; equivalently maximize ratio)
  2. Decode throughput: maximize `decode_mb_s`
  3. Encode throughput: maximize `encode_mb_s`

Features:
  - Exact 3D Pareto dominance & baseline dominance analysis
  - Exact 3D hypervolume (and marginal hypervolume contribution)
  - Operating-point tiered Pareto scores (`fast-tier`, `balanced-tier`, `high-ratio-tier`)
  - 2D MAP-Elites quality-diversity grid (Decode Speed Bin x Encode Speed Bin)
  - Train vs. Holdout overfitting detector (regression, asymmetric gain, speed overfit)
  - Concurrency-safe JSONL ledger (`archive/ledger.jsonl`)
  - Atomic Markdown leaderboard generator (`archive/LEADERBOARD.md`)
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]


@contextlib.contextmanager
def _file_lock(fh: Any, *, exclusive: bool) -> Any:
    """Advisory file lock on POSIX; no-op fallback on Windows."""
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    else:
        yield


DEFAULT_ARCHIVE_DIR = Path(__file__).resolve().parent / "archive"
DEFAULT_LEDGER_PATH = DEFAULT_ARCHIVE_DIR / "ledger.jsonl"
DEFAULT_LEADERBOARD_PATH = DEFAULT_ARCHIVE_DIR / "LEADERBOARD.md"

# MAP-Elites logarithmic speed bins (MB/s).
DECODE_BINS: List[Tuple[str, float, float]] = [
    ("<50", 0.0, 50.0),
    ("50-150", 50.0, 150.0),
    ("150-500", 150.0, 500.0),
    ("500-1500", 500.0, 1500.0),
    ("1500+", 1500.0, float("inf")),
]

ENCODE_BINS: List[Tuple[str, float, float]] = [
    ("<10", 0.0, 10.0),
    ("10-50", 10.0, 50.0),
    ("50-200", 50.0, 200.0),
    ("200-600", 200.0, 600.0),
    ("600+", 600.0, float("inf")),
]

# Reference point for 3D hypervolume in transformed maximization space:
# x = max(0, REF_BPB - bpb), y = log1p(decode_mb_s), z = log1p(encode_mb_s)
DEFAULT_HV_REF_BPB = 8.5


@dataclass
class FileMetric:
    """Per-file compression and throughput measurements."""

    filename: str
    raw_bytes: int
    compressed_bytes: int
    bpb: float
    ratio: float
    encode_mb_s: float
    decode_mb_s: float
    encode_s: float = 0.0
    decode_s: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FileMetric":
        return cls(**data)


@dataclass
class BenchmarkMetrics:
    """Aggregate benchmark metrics across a corpus split (train or holdout)."""

    raw_bytes: int
    compressed_bytes: int
    bpb: float
    ratio: float
    encode_mb_s: float
    decode_mb_s: float
    encode_s: float = 0.0
    decode_s: float = 0.0
    per_file: List[FileMetric] = field(default_factory=list)

    @classmethod
    def from_measurements(
        cls,
        raw_bytes: int,
        compressed_bytes: int,
        encode_s: float,
        decode_s: float,
        per_file: Optional[List[FileMetric]] = None,
    ) -> "BenchmarkMetrics":
        safe_raw = max(1, raw_bytes)
        safe_comp = max(1, compressed_bytes)
        bpb = (8.0 * compressed_bytes) / safe_raw
        ratio = raw_bytes / safe_comp if raw_bytes > 0 else 1.0
        enc_mb_s = (raw_bytes / 1e6) / max(encode_s, 1e-9)
        dec_mb_s = (raw_bytes / 1e6) / max(decode_s, 1e-9)
        return cls(
            raw_bytes=raw_bytes,
            compressed_bytes=compressed_bytes,
            bpb=bpb,
            ratio=ratio,
            encode_mb_s=enc_mb_s,
            decode_mb_s=dec_mb_s,
            encode_s=encode_s,
            decode_s=decode_s,
            per_file=per_file or [],
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkMetrics":
        pf = [FileMetric.from_dict(x) for x in data.get("per_file", [])]
        return cls(
            raw_bytes=int(data["raw_bytes"]),
            compressed_bytes=int(data["compressed_bytes"]),
            bpb=float(data["bpb"]),
            ratio=float(data["ratio"]),
            encode_mb_s=float(data["encode_mb_s"]),
            decode_mb_s=float(data["decode_mb_s"]),
            encode_s=float(data.get("encode_s", 0.0)),
            decode_s=float(data.get("decode_s", 0.0)),
            per_file=pf,
        )


@dataclass
class OverfitReport:
    """Train vs. Holdout generalization diagnostics."""

    status: str  # "CLEAN", "WARNING", "OVERFIT_REGRESSION", "NO_HOLDOUT", "NO_REFERENCE"
    is_overfit: bool
    reference_id: Optional[str] = None
    reference_name: Optional[str] = None
    train_bpb_delta: Optional[float] = None
    holdout_bpb_delta: Optional[float] = None
    gap_delta: Optional[float] = None
    train_decode_delta_pct: Optional[float] = None
    holdout_decode_delta_pct: Optional[float] = None
    train_encode_delta_pct: Optional[float] = None
    holdout_encode_delta_pct: Optional[float] = None
    reasons: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OverfitReport":
        return cls(**data)


@dataclass
class TierScores:
    """Weighted Pareto scores across the three canonical operating tiers."""

    fast_tier: float
    balanced_tier: float
    high_ratio_tier: float
    composite: float

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TierScores":
        return cls(**data)


@dataclass
class ExperimentRecord:
    """Single immutable experiment entry stored in the JSONL ledger."""

    experiment_id: str
    name: str
    loop: str  # "A" (kernel/ARM64), "B" (math/model), "hybrid", "baseline"
    timestamp: str
    verified: bool
    train: Optional[BenchmarkMetrics] = None
    holdout: Optional[BenchmarkMetrics] = None
    parent_id: Optional[str] = None
    cmd: Optional[str] = None
    git_rev: Optional[str] = None
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    verify_summary: Optional[Dict[str, Any]] = None
    overfit: Optional[OverfitReport] = None
    tier_scores: Optional[TierScores] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_baseline(self) -> bool:
        return self.loop.lower() == "baseline"

    def eval_metrics(self, split: str = "auto") -> Optional[BenchmarkMetrics]:
        """Return metrics for ranking.

        In `auto` mode, ALWAYS prefers holdout over train so candidates cannot
        win Pareto/MAP-Elites slots by overfitting the training corpus.
        """
        if split == "holdout":
            return self.holdout
        if split == "train":
            return self.train
        return self.holdout if self.holdout is not None else self.train

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentRecord":
        return cls(
            experiment_id=data["experiment_id"],
            name=data["name"],
            loop=data.get("loop", "B"),
            timestamp=data.get("timestamp", ""),
            verified=bool(data.get("verified", False)),
            train=BenchmarkMetrics.from_dict(data["train"]) if data.get("train") else None,
            holdout=BenchmarkMetrics.from_dict(data["holdout"]) if data.get("holdout") else None,
            parent_id=data.get("parent_id"),
            cmd=data.get("cmd"),
            git_rev=data.get("git_rev"),
            notes=data.get("notes", ""),
            tags=list(data.get("tags", [])),
            verify_summary=data.get("verify_summary"),
            overfit=OverfitReport.from_dict(data["overfit"]) if data.get("overfit") else None,
            tier_scores=TierScores.from_dict(data["tier_scores"]) if data.get("tier_scores") else None,
            metadata=dict(data.get("metadata", {})),
        )


def make_experiment_id(name: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")[:20] or "exp"
    short = uuid.uuid4().hex[:6]
    return f"{ts}_{slug}_{short}"


# ---------------------------------------------------------------------------
# 3D Pareto Dominance, Hypervolume, and Tier Scoring
# ---------------------------------------------------------------------------


def dominates_metrics(a: BenchmarkMetrics, b: BenchmarkMetrics, eps: float = 1e-9) -> bool:
    """Return True iff `a` strictly Pareto-dominates `b` in 3D:
    minimize bpb, maximize decode_mb_s, maximize encode_mb_s.
    """
    weakly_better = (
        a.bpb <= b.bpb + eps
        and a.decode_mb_s >= b.decode_mb_s - eps
        and a.encode_mb_s >= b.encode_mb_s - eps
    )
    if not weakly_better:
        return False
    strictly_better = (
        a.bpb < b.bpb - eps
        or a.decode_mb_s > b.decode_mb_s + eps
        or a.encode_mb_s > b.encode_mb_s + eps
    )
    return strictly_better


def pareto_frontier(
    records: Sequence[ExperimentRecord],
    *,
    split: str = "auto",
    verified_only: bool = True,
    exclude_overfit: bool = False,
) -> List[ExperimentRecord]:
    """Compute the exact 3D non-dominated Pareto frontier."""
    eligible: List[Tuple[ExperimentRecord, BenchmarkMetrics]] = []
    for rec in records:
        if verified_only and not rec.verified:
            continue
        if exclude_overfit and rec.overfit and rec.overfit.is_overfit:
            continue
        m = rec.eval_metrics(split)
        if m is not None:
            eligible.append((rec, m))

    frontier: List[ExperimentRecord] = []
    for i, (rec_i, m_i) in enumerate(eligible):
        dominated = False
        for j, (_, m_j) in enumerate(eligible):
            if i != j and dominates_metrics(m_j, m_i):
                dominated = True
                break
        if not dominated:
            frontier.append(rec_i)

    # Sort cleanly by lowest bpb first, then fastest decode.
    frontier.sort(key=lambda r: (r.eval_metrics(split).bpb, -r.eval_metrics(split).decode_mb_s))  # type: ignore[union-attr]
    return frontier


def metrics_to_hv_point(
    m: BenchmarkMetrics,
    ref_bpb: float = DEFAULT_HV_REF_BPB,
) -> Tuple[float, float, float]:
    """Map metrics to positive 3D maximization coordinates relative to origin."""
    x = max(0.0, ref_bpb - m.bpb)
    y = math.log1p(max(0.0, m.decode_mb_s))
    z = math.log1p(max(0.0, m.encode_mb_s))
    return (x, y, z)


def _area_2d_union(points_xy: Sequence[Tuple[float, float]]) -> float:
    """Exact area of union of axis-aligned rectangles [0, x] x [0, y]."""
    if not points_xy:
        return 0.0
    ordered = sorted(points_xy, key=lambda p: (-p[0], -p[1]))
    area = 0.0
    max_y = 0.0
    for x, y in ordered:
        if y > max_y:
            area += x * (y - max_y)
            max_y = y
    return area


def compute_hypervolume_3d(
    points: Sequence[Tuple[float, float, float]],
) -> float:
    """Exact 3D hypervolume of points (x, y, z) >= 0 dominated relative to (0, 0, 0).

    Uses an exact Z-sweep slicing algorithm with 2D staircase union area.
    """
    valid = [(x, y, z) for (x, y, z) in points if x > 0.0 and y > 0.0 and z > 0.0]
    if not valid:
        return 0.0

    # Sort descending by z so active 2D projection grows monotonically as z drops.
    valid.sort(key=lambda p: -p[2])
    active_xy: List[Tuple[float, float]] = []
    hv = 0.0
    n = len(valid)
    for i, (x, y, z) in enumerate(valid):
        active_xy.append((x, y))
        z_next = valid[i + 1][2] if i + 1 < n else 0.0
        dz = z - z_next
        if dz > 0.0:
            hv += _area_2d_union(active_xy) * dz
    return hv


def frontier_hypervolume(
    records: Sequence[ExperimentRecord],
    *,
    split: str = "auto",
    verified_only: bool = True,
    ref_bpb: float = DEFAULT_HV_REF_BPB,
) -> float:
    """Compute exact 3D hypervolume of a set of experiment records."""
    pts: List[Tuple[float, float, float]] = []
    for rec in records:
        if verified_only and not rec.verified:
            continue
        m = rec.eval_metrics(split)
        if m is not None:
            pts.append(metrics_to_hv_point(m, ref_bpb=ref_bpb))
    return compute_hypervolume_3d(pts)


def compute_tier_scores(m: BenchmarkMetrics) -> TierScores:
    """Compute weighted Pareto scores across fast, balanced, and high-ratio tiers.

    Scores lie roughly on [0, 100]:
      - ratio_norm: (8 - bpb) / 8 * 100
      - dec_norm:   log1p(decode_mb_s) / log1p(5000) * 100
      - enc_norm:   log1p(encode_mb_s) / log1p(2000) * 100
    Soft floor multipliers prevent slow codecs from hijacking faster operating tiers.
    """
    ratio_norm = max(0.0, min(100.0, ((8.0 - m.bpb) / 8.0) * 100.0))
    dec_norm = min(100.0, (math.log1p(max(0.0, m.decode_mb_s)) / math.log1p(5000.0)) * 100.0)
    enc_norm = min(100.0, (math.log1p(max(0.0, m.encode_mb_s)) / math.log1p(2000.0)) * 100.0)

    def _floor_mult(val: float, floor: float) -> float:
        if floor <= 0.0 or val >= floor:
            return 1.0
        return math.sqrt(max(0.0, val) / floor)

    fast_raw = 0.35 * ratio_norm + 0.40 * dec_norm + 0.25 * enc_norm
    fast = fast_raw * _floor_mult(m.decode_mb_s, 500.0) * _floor_mult(m.encode_mb_s, 150.0)

    bal_raw = 0.50 * ratio_norm + 0.35 * dec_norm + 0.15 * enc_norm
    balanced = bal_raw * _floor_mult(m.decode_mb_s, 150.0) * _floor_mult(m.encode_mb_s, 25.0)

    hi_raw = 0.78 * ratio_norm + 0.17 * dec_norm + 0.05 * enc_norm
    high_ratio = hi_raw * _floor_mult(m.decode_mb_s, 20.0) * _floor_mult(m.encode_mb_s, 1.0)

    composite = (fast + balanced + high_ratio) / 3.0
    return TierScores(
        fast_tier=round(fast, 3),
        balanced_tier=round(balanced, 3),
        high_ratio_tier=round(high_ratio, 3),
        composite=round(composite, 3),
    )


# ---------------------------------------------------------------------------
# Baseline Dominance Comparison
# ---------------------------------------------------------------------------


@dataclass
class BaselineComparison:
    """Comparison of a candidate against all recorded external baselines."""

    strictly_dominates: List[str]
    strictly_dominated_by: List[str]
    tradeoff_with: List[str]
    nearest_bpb_baseline: Optional[str]
    nearest_bpb_delta: Optional[float]
    nearest_decode_ratio: Optional[float]
    nearest_encode_ratio: Optional[float]


def compare_against_baselines(
    candidate: ExperimentRecord,
    baselines: Sequence[ExperimentRecord],
    *,
    split: str = "auto",
) -> BaselineComparison:
    cm = candidate.eval_metrics(split)
    if cm is None:
        return BaselineComparison([], [], [], None, None, None, None)

    dom_by_cand: List[str] = []
    cand_dom_by: List[str] = []
    tradeoff: List[str] = []

    nearest_name: Optional[str] = None
    nearest_abs = float("inf")
    nearest_bpb_delta: Optional[float] = None
    nearest_dec_ratio: Optional[float] = None
    nearest_enc_ratio: Optional[float] = None

    for b in baselines:
        bm = b.eval_metrics(split)
        if bm is None:
            continue
        if dominates_metrics(cm, bm):
            dom_by_cand.append(b.name)
        elif dominates_metrics(bm, cm):
            cand_dom_by.append(b.name)
        else:
            tradeoff.append(b.name)

        diff = abs(cm.bpb - bm.bpb)
        if diff < nearest_abs:
            nearest_abs = diff
            nearest_name = b.name
            nearest_bpb_delta = cm.bpb - bm.bpb
            nearest_dec_ratio = cm.decode_mb_s / max(bm.decode_mb_s, 1e-9)
            nearest_enc_ratio = cm.encode_mb_s / max(bm.encode_mb_s, 1e-9)

    return BaselineComparison(
        strictly_dominates=dom_by_cand,
        strictly_dominated_by=cand_dom_by,
        tradeoff_with=tradeoff,
        nearest_bpb_baseline=nearest_name,
        nearest_bpb_delta=nearest_bpb_delta,
        nearest_decode_ratio=nearest_dec_ratio,
        nearest_encode_ratio=nearest_enc_ratio,
    )


# ---------------------------------------------------------------------------
# MAP-Elites Quality-Diversity Grid
# ---------------------------------------------------------------------------


def speed_bin_label(speed_mb_s: float, bins: Sequence[Tuple[str, float, float]]) -> str:
    for label, lo, hi in bins:
        if lo <= speed_mb_s < hi:
            return label
    return bins[-1][0]


def map_elites_cell(m: BenchmarkMetrics) -> Tuple[str, str]:
    """Return (decode_bin, encode_bin) coordinate in the MAP-Elites grid."""
    return (
        speed_bin_label(m.decode_mb_s, DECODE_BINS),
        speed_bin_label(m.encode_mb_s, ENCODE_BINS),
    )


def build_map_elites(
    records: Sequence[ExperimentRecord],
    *,
    split: str = "auto",
    include_baselines: bool = False,
    reject_overfit_elites: bool = True,
) -> Dict[Tuple[str, str], ExperimentRecord]:
    """Populate the 2D MAP-Elites grid keeping the lowest-bpb verified elite per cell."""
    grid: Dict[Tuple[str, str], ExperimentRecord] = {}
    for rec in records:
        if not rec.verified:
            continue
        if not include_baselines and rec.is_baseline:
            continue
        if reject_overfit_elites and rec.overfit and rec.overfit.is_overfit:
            continue
        m = rec.eval_metrics(split)
        if m is None:
            continue
        cell = map_elites_cell(m)
        current = grid.get(cell)
        if current is None:
            grid[cell] = rec
        else:
            cur_m = current.eval_metrics(split)
            assert cur_m is not None
            # Primary fitness: lowest bpb; tie-breaker: higher decode speed.
            if (m.bpb < cur_m.bpb - 1e-9) or (
                abs(m.bpb - cur_m.bpb) <= 1e-9 and m.decode_mb_s > cur_m.decode_mb_s
            ):
                grid[cell] = rec
    return grid


# ---------------------------------------------------------------------------
# Train vs. Holdout Overfitting Detector
# ---------------------------------------------------------------------------


def detect_overfitting(
    candidate: ExperimentRecord,
    reference: Optional[ExperimentRecord] = None,
    *,
    bpb_improve_eps: float = 0.005,
    bpb_regress_eps: float = 0.005,
    asymmetric_min_train_gain: float = 0.03,
    asymmetric_capture_ratio: float = 0.25,
    gap_expansion_limit: float = 0.10,
    speed_improve_pct: float = 8.0,
    speed_regress_pct: float = -5.0,
) -> OverfitReport:
    """Detect whether a candidate overfits the training corpus relative to holdout.

    Flags:
      - `OVERFIT_REGRESSION` (`is_overfit=True`):
          * Train bpb improved by > `bpb_improve_eps` while holdout bpb regressed by > `bpb_regress_eps`.
          * OR (for speed-focused Loop A) train decode/encode speed improved > 8% while holdout dropped > 5%.
      - `WARNING` (`is_overfit=False`):
          * Train bpb improved strongly (> 0.03 bpb) while holdout captured < 25% of that gain,
            or the train-vs-holdout bpb gap widened by > 0.10 bpb.
      - `CLEAN`: generalizes consistently on holdout.
    """
    if candidate.train is None or candidate.holdout is None:
        return OverfitReport(
            status="NO_HOLDOUT",
            is_overfit=False,
            reasons=["Holdout metrics not provided; cannot verify generalization."],
        )

    if reference is None or reference.train is None or reference.holdout is None:
        return OverfitReport(
            status="NO_REFERENCE",
            is_overfit=False,
            reasons=["No reference experiment with both train and holdout metrics yet."],
        )

    tr_d = candidate.train.bpb - reference.train.bpb
    ho_d = candidate.holdout.bpb - reference.holdout.bpb

    cand_gap = candidate.holdout.bpb - candidate.train.bpb
    ref_gap = reference.holdout.bpb - reference.train.bpb
    gap_d = cand_gap - ref_gap

    tr_dec_pct = ((candidate.train.decode_mb_s / max(reference.train.decode_mb_s, 1e-9)) - 1.0) * 100.0
    ho_dec_pct = ((candidate.holdout.decode_mb_s / max(reference.holdout.decode_mb_s, 1e-9)) - 1.0) * 100.0
    tr_enc_pct = ((candidate.train.encode_mb_s / max(reference.train.encode_mb_s, 1e-9)) - 1.0) * 100.0
    ho_enc_pct = ((candidate.holdout.encode_mb_s / max(reference.holdout.encode_mb_s, 1e-9)) - 1.0) * 100.0

    reasons: List[str] = []
    severe = False
    warning = False

    # 1. Direct bpb overfit regression: train got better (negative delta), holdout got worse (positive delta).
    if tr_d < -bpb_improve_eps and ho_d > bpb_regress_eps:
        severe = True
        reasons.append(
            f"Compression overfit regression vs {reference.name}: "
            f"train bpb {tr_d:+.4f} (improved), holdout bpb {ho_d:+.4f} (regressed)."
        )

    # 2. Asymmetric gain: large train win with negligible holdout capture.
    elif tr_d < -asymmetric_min_train_gain:
        train_gain = -tr_d
        holdout_gain = -ho_d
        capture = holdout_gain / train_gain
        if capture < asymmetric_capture_ratio:
            warning = True
            reasons.append(
                f"Asymmetric compression gain vs {reference.name}: "
                f"train improved by {train_gain:.4f} bpb, but holdout captured only {capture * 100:.1f}% "
                f"({holdout_gain:+.4f} bpb)."
            )

    # 3. Generalization gap widening.
    if gap_d > gap_expansion_limit:
        warning = True
        reasons.append(
            f"Train-holdout bpb gap widened by {gap_d:+.4f} bpb "
            f"(from {ref_gap:+.4f} to {cand_gap:+.4f})."
        )

    # 4. Speed overfitting (e.g., branch predictor / LUT tuning specialized to train files).
    if tr_dec_pct > speed_improve_pct and ho_dec_pct < speed_regress_pct:
        severe = True
        reasons.append(
            f"Decode speed overfit vs {reference.name}: "
            f"train {tr_dec_pct:+.1f}%, holdout {ho_dec_pct:+.1f}%."
        )
    if tr_enc_pct > speed_improve_pct and ho_enc_pct < speed_regress_pct:
        severe = True
        reasons.append(
            f"Encode speed overfit vs {reference.name}: "
            f"train {tr_enc_pct:+.1f}%, holdout {ho_enc_pct:+.1f}%."
        )

    if severe:
        status = "OVERFIT_REGRESSION"
    elif warning:
        status = "WARNING"
    else:
        status = "CLEAN"

    return OverfitReport(
        status=status,
        is_overfit=severe,
        reference_id=reference.experiment_id,
        reference_name=reference.name,
        train_bpb_delta=round(tr_d, 6),
        holdout_bpb_delta=round(ho_d, 6),
        gap_delta=round(gap_d, 6),
        train_decode_delta_pct=round(tr_dec_pct, 2),
        holdout_decode_delta_pct=round(ho_dec_pct, 2),
        train_encode_delta_pct=round(tr_enc_pct, 2),
        holdout_encode_delta_pct=round(ho_enc_pct, 2),
        reasons=reasons,
    )


def find_overfit_reference(
    candidate: ExperimentRecord,
    history: Sequence[ExperimentRecord],
) -> Optional[ExperimentRecord]:
    """Select the best reference experiment for overfitting comparison.

    Priority:
      1. Explicit `parent_id` if found with train+holdout metrics.
      2. Best verified non-baseline candidate in the same MAP-Elites cell.
      3. Overall best verified non-baseline candidate with train+holdout metrics.
    """
    if candidate.parent_id:
        for rec in history:
            if rec.experiment_id == candidate.parent_id and rec.train and rec.holdout:
                return rec

    verified_cands = [
        r
        for r in history
        if r.verified and not r.is_baseline and r.train is not None and r.holdout is not None
    ]
    if not verified_cands:
        return None

    if candidate.holdout is not None:
        cand_cell = map_elites_cell(candidate.holdout)
        in_cell = [r for r in verified_cands if map_elites_cell(r.holdout) == cand_cell]  # type: ignore[arg-type]
        if in_cell:
            return min(in_cell, key=lambda r: r.holdout.bpb)  # type: ignore[union-attr]

    return min(verified_cands, key=lambda r: r.holdout.bpb)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Persistent JSONL Ledger & Archive Manager
# ---------------------------------------------------------------------------


class ParetoArchive:
    """Concurrency-safe persistent archive backed by JSONL ledger + Markdown leaderboard."""

    def __init__(
        self,
        ledger_path: Path = DEFAULT_LEDGER_PATH,
        leaderboard_path: Optional[Path] = None,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.leaderboard_path = (
            Path(leaderboard_path)
            if leaderboard_path is not None
            else self.ledger_path.parent / "LEADERBOARD.md"
        )
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> List[ExperimentRecord]:
        """Load all experiment records from the JSONL ledger."""
        if not self.ledger_path.exists():
            return []
        records: List[ExperimentRecord] = []
        with open(self.ledger_path, "r", encoding="utf-8") as fh:
            with _file_lock(fh, exclusive=False):
                for line_no, raw in enumerate(fh, start=1):
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        records.append(ExperimentRecord.from_dict(data))
                    except (json.JSONDecodeError, KeyError, TypeError) as exc:
                        raise ValueError(
                            f"Corrupt ledger entry at {self.ledger_path}:{line_no}: {exc}"
                        ) from exc
        return records

    def append(self, record: ExperimentRecord) -> None:
        """Atomically append a record to the JSONL ledger under an exclusive file lock."""
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(record.to_dict(), sort_keys=True) + "\n"
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            with _file_lock(fh, exclusive=True):
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())

    def register(
        self,
        record: ExperimentRecord,
        *,
        update_leaderboard: bool = True,
    ) -> Dict[str, Any]:
        """Score, check overfitting, compute marginal hypervolume, append, and update leaderboard."""
        history = self.load()

        eval_m = record.eval_metrics("auto")
        if eval_m is not None and record.tier_scores is None:
            record.tier_scores = compute_tier_scores(eval_m)

        if not record.is_baseline and record.overfit is None:
            ref = find_overfit_reference(record, history)
            record.overfit = detect_overfitting(record, ref)

        hv_before = frontier_hypervolume(history, verified_only=True)
        hv_after = frontier_hypervolume([*history, record], verified_only=True)
        marginal_hv = max(0.0, hv_after - hv_before)

        baselines = [r for r in history if r.is_baseline and r.verified]
        baseline_cmp = compare_against_baselines(record, baselines)

        all_after = [*history, record]
        frontier_after = pareto_frontier(all_after, verified_only=True, exclude_overfit=True)
        is_pareto = any(r.experiment_id == record.experiment_id for r in frontier_after)

        grid_after = build_map_elites(all_after, include_baselines=False, reject_overfit_elites=True)
        is_new_elite = any(r.experiment_id == record.experiment_id for r in grid_after.values())

        self.append(record)
        if update_leaderboard:
            self.write_leaderboard(all_after)

        return {
            "experiment_id": record.experiment_id,
            "verified": record.verified,
            "is_pareto": is_pareto,
            "is_new_elite": is_new_elite,
            "hypervolume_before": round(hv_before, 4),
            "hypervolume_after": round(hv_after, 4),
            "marginal_hypervolume": round(marginal_hv, 4),
            "overfit": asdict(record.overfit) if record.overfit else None,
            "tier_scores": asdict(record.tier_scores) if record.tier_scores else None,
            "baseline_comparison": asdict(baseline_cmp),
        }

    def render_leaderboard(self, records: Optional[Sequence[ExperimentRecord]] = None) -> str:
        """Render a comprehensive Markdown leaderboard from archive records."""
        recs = list(records) if records is not None else self.load()
        verified = [r for r in recs if r.verified]
        candidates = [r for r in verified if not r.is_baseline]
        baselines = [r for r in verified if r.is_baseline]

        frontier_all = pareto_frontier(verified, verified_only=True, exclude_overfit=True)
        frontier_ids = {r.experiment_id for r in frontier_all}
        hv_all = frontier_hypervolume(verified, verified_only=True)
        hv_base = frontier_hypervolume(baselines, verified_only=True)
        hv_cand = frontier_hypervolume(candidates, verified_only=True)

        grid = build_map_elites(verified, include_baselines=False, reject_overfit_elites=True)

        lines: List[str] = [
            "# PACA Hill-Climbing Leaderboard & 3D Pareto Archive",
            "",
            f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}_",
            "",
            "## Archive Summary",
            "",
            f"- **Total Experiments Logged**: {len(recs)} ({len(verified)} verified, {len(recs) - len(verified)} failed/unverified)",
            f"- **Verified PACA Candidates**: {len(candidates)} | **External Baselines**: {len(baselines)}",
            f"- **3D Pareto Frontier Size**: {len(frontier_all)} ({sum(1 for r in frontier_all if not r.is_baseline)} PACA, {sum(1 for r in frontier_all if r.is_baseline)} baselines)",
            f"- **3D Hypervolume (Combined)**: `{hv_all:.4f}` (Baselines only: `{hv_base:.4f}` | PACA only: `{hv_cand:.4f}` | Delta vs Baselines: `{hv_all - hv_base:+.4f}`)",
            f"- **MAP-Elites Coverage**: {len(grid)} / {len(DECODE_BINS) * len(ENCODE_BINS)} cells populated",
            "",
        ]

        # Tier Champions
        lines.extend(["## Operating-Point Tier Champions (Verified, Clean Holdout)", ""])
        clean_verified = [r for r in verified if not (r.overfit and r.overfit.is_overfit)]
        if clean_verified:
            lines.append("| Tier | Champion | Type | bpb | Ratio | Decode MB/s | Encode MB/s | Tier Score |")
            lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
            for tier_label, attr in (
                ("fast-tier", "fast_tier"),
                ("balanced-tier", "balanced_tier"),
                ("high-ratio-tier", "high_ratio_tier"),
            ):
                scored = []
                for r in clean_verified:
                    m = r.eval_metrics("auto")
                    if m is None:
                        continue
                    ts = r.tier_scores or compute_tier_scores(m)
                    scored.append((getattr(ts, attr), r, m))
                if scored:
                    best_score, best_r, best_m = max(scored, key=lambda t: t[0])
                    kind = "baseline" if best_r.is_baseline else f"PACA ({best_r.loop})"
                    lines.append(
                        f"| `{tier_label}` | **{best_r.name}** | {kind} | "
                        f"{best_m.bpb:.4f} | {best_m.ratio:.3f}x | {best_m.decode_mb_s:.1f} | "
                        f"{best_m.encode_mb_s:.1f} | {best_score:.2f} |"
                    )
        else:
            lines.append("_No verified experiments recorded yet._")
        lines.append("")

        # 3D Pareto Frontier Table
        lines.extend(["## 3D Pareto Frontier (Holdout-Prioritized)", ""])
        if frontier_all:
            lines.append(
                "| Rank | Name | Loop | Eval Split | bpb | Ratio | Decode MB/s | Encode MB/s | Train bpb | Overfit | Composite |"
            )
            lines.append("| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
            for idx, r in enumerate(frontier_all, start=1):
                m = r.eval_metrics("auto")
                assert m is not None
                split_tag = "holdout" if r.holdout is not None else "train"
                tr_bpb = f"{r.train.bpb:.4f}" if r.train is not None else "-"
                ov = r.overfit.status if r.overfit else ("BASELINE" if r.is_baseline else "-")
                ts = r.tier_scores or compute_tier_scores(m)
                name_fmt = f"**{r.name}**" if not r.is_baseline else r.name
                lines.append(
                    f"| {idx} | {name_fmt} | `{r.loop}` | {split_tag} | "
                    f"{m.bpb:.4f} | {m.ratio:.3f}x | {m.decode_mb_s:.1f} | {m.encode_mb_s:.1f} | "
                    f"{tr_bpb} | {ov} | {ts.composite:.2f} |"
                )
        else:
            lines.append("_Frontier is empty._")
        lines.append("")

        # Baseline Dominance Summary
        lines.extend(["## PACA vs. External Baselines Dominance", ""])
        if candidates and baselines:
            lines.append("| Candidate | Loop | Strictly Dominates Baselines | Dominated By | Nearest Baseline (Δbpb, Dec×, Enc×) |")
            lines.append("| --- | --- | --- | --- | --- |")
            for c in sorted(candidates, key=lambda r: r.eval_metrics("auto").bpb if r.eval_metrics("auto") else 99.0)[:15]:
                cmp = compare_against_baselines(c, baselines)
                dom_str = ", ".join(cmp.strictly_dominates) if cmp.strictly_dominates else "—"
                dom_by_str = ", ".join(cmp.strictly_dominated_by) if cmp.strictly_dominated_by else "None"
                if cmp.nearest_bpb_baseline is not None and cmp.nearest_bpb_delta is not None:
                    near_str = (
                        f"{cmp.nearest_bpb_baseline} ({cmp.nearest_bpb_delta:+.4f} bpb, "
                        f"{cmp.nearest_decode_ratio:.2f}x dec, {cmp.nearest_encode_ratio:.2f}x enc)"
                    )
                else:
                    near_str = "—"
                star = " ★" if c.experiment_id in frontier_ids else ""
                lines.append(f"| {c.name}{star} | `{c.loop}` | {dom_str} | {dom_by_str} | {near_str} |")
        else:
            lines.append("_Record both external baselines (`runner.py baselines`) and PACA candidates to populate dominance matrix._")
        lines.append("")

        # MAP-Elites Grid
        lines.extend(["## MAP-Elites Archive (Decode MB/s × Encode MB/s → Best PACA bpb)", ""])
        header = "| Decode \\\\ Encode | " + " | ".join(lbl for lbl, _, _ in ENCODE_BINS) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in ENCODE_BINS) + " |"
        lines.append(header)
        lines.append(sep)
        for d_lbl, _, _ in DECODE_BINS:
            row_cells: List[str] = []
            for e_lbl, _, _ in ENCODE_BINS:
                elite = grid.get((d_lbl, e_lbl))
                if elite is None:
                    row_cells.append("·")
                else:
                    em = elite.eval_metrics("auto")
                    assert em is not None
                    row_cells.append(f"`{em.bpb:.3f}` ({elite.name})")
            lines.append(f"| **{d_lbl}** | " + " | ".join(row_cells) + " |")
        lines.append("")

        # Overfitting Watchlist
        flagged = [
            r for r in recs if r.overfit and r.overfit.status in ("OVERFIT_REGRESSION", "WARNING")
        ]
        lines.extend(["## Train vs. Holdout Overfitting Watchlist", ""])
        if flagged:
            lines.append("| Experiment | Status | Ref | ΔTrain bpb | ΔHoldout bpb | Details |")
            lines.append("| --- | --- | --- | ---: | ---: | --- |")
            for r in flagged[-15:]:
                assert r.overfit is not None
                dt = f"{r.overfit.train_bpb_delta:+.4f}" if r.overfit.train_bpb_delta is not None else "-"
                dh = f"{r.overfit.holdout_bpb_delta:+.4f}" if r.overfit.holdout_bpb_delta is not None else "-"
                reason = "; ".join(r.overfit.reasons)
                lines.append(
                    f"| {r.name} | `{r.overfit.status}` | {r.overfit.reference_name or '-'} | {dt} | {dh} | {reason} |"
                )
        else:
            lines.append("_No overfitting alerts triggered._")
        lines.append("")

        # Recent Experiments
        lines.extend(["## Recent Experiments (Last 20)", ""])
        if recs:
            lines.append("| Timestamp | Name | Loop | Verified | bpb | Dec MB/s | Enc MB/s | Overfit | Notes |")
            lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |")
            for r in recs[-20:][::-1]:
                m = r.eval_metrics("auto")
                bpb_s = f"{m.bpb:.4f}" if m else "-"
                dec_s = f"{m.decode_mb_s:.1f}" if m else "-"
                enc_s = f"{m.encode_mb_s:.1f}" if m else "-"
                ov_s = r.overfit.status if r.overfit else ("BASELINE" if r.is_baseline else "-")
                v_s = "PASS" if r.verified else "FAIL"
                note = r.notes.replace("|", "/").replace("\n", " ")[:60]
                lines.append(
                    f"| {r.timestamp[:19]} | {r.name} | `{r.loop}` | {v_s} | {bpb_s} | {dec_s} | {enc_s} | {ov_s} | {note} |"
                )
        else:
            lines.append("_Ledger is empty._")
        lines.append("")
        return "\n".join(lines)

    def write_leaderboard(self, records: Optional[Sequence[ExperimentRecord]] = None) -> Path:
        """Atomically write `LEADERBOARD.md` via temp file + rename."""
        content = self.render_leaderboard(records)
        self.leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.leaderboard_path.parent),
            prefix=".leaderboard_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.leaderboard_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        return self.leaderboard_path
