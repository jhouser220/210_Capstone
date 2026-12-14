"""AssayFormer + DepMap: rank fusion with a DepMap co-dependency score.

Each round, the genes revealed so far define a direction in DepMap's cell-line
dependency space: the mean profile of the hits minus the mean profile of the
non-hits. Every untested gene is scored by the correlation of its own profile
with that direction, and this ranking is fused with AssayFormer's ranking by
reciprocal rank fusion (RRF):

    f_t(g) = 1 / (k + r_AssayFormer(g)) + w / (k + r_DepMap(g)),   k = 60, w = 0.5

With w = 0 the policy is exactly AssayFormer's greedy top-k. The score switches
on once two hits have DepMap profiles; before that the policy is AssayFormer.
Genes without a DepMap profile get the average DepMap term, so being in DepMap
is not itself an advantage.

This is an AssayLoop acquisition function: pass it to
``assayloop.experiment.runner.run_one_screen`` as ``acq_obj`` together with the
AssayFormer model (see scripts/run_af_depmap.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from assaybench.core.acquisition import AcquisitionFunction
from assaybench.core.types import ModelPrediction, StepRecord

RRF_K = 60.0


def load_profiles(path: str | Path) -> tuple[np.ndarray, dict[str, int]]:
    """Gene profiles from an atlas written by scripts/build_depmap_atlas.py.

    Each gene's row is centered and scaled to unit length, so a dot product
    between two rows is a correlation. Missing values become zero.
    """
    z = np.load(Path(path), allow_pickle=True)
    values = np.asarray(z["values"], dtype=np.float32)          # (cell lines, genes)
    P = np.nan_to_num(values.T.astype(np.float64), posinf=0.0, neginf=0.0)
    P -= P.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(P, axis=1, keepdims=True)
    P = P / np.where(norm > 0, norm, 1.0)
    return P, {str(g): i for i, g in enumerate(z["cols"])}


class DepMapRankFusion(AcquisitionFunction):
    """Pick the top ``batch_size`` genes by RRF of AssayFormer and DepMap.

    Args:
        profile_npz: DepMap atlas from scripts/build_depmap_atlas.py.
        depmap_weight: ``w`` in the fusion. ``0`` gives AssayFormer alone.
        min_hits: hits with a DepMap profile needed before the score is used.
        min_nonhits: non-hits with a profile needed before their mean is subtracted.
        max_labels: at most this many hits and this many non-hits (the first
            revealed) enter the direction.
        seed: seed for the random fallback when the model returns no scores.
    """

    def __init__(self, *, profile_npz: str | Path, depmap_weight: float = 0.5,
                 min_hits: int = 2, min_nonhits: int = 10, max_labels: int = 600, seed: int = 0):
        self.depmap_weight = float(depmap_weight)
        self.min_hits = int(min_hits)
        self.min_nonhits = int(min_nonhits)
        self.max_labels = int(max_labels)
        self.seed = int(seed)
        self._P, self._row = load_profiles(profile_npz)
        self._last_trace: dict[str, Any] = {}

    def name(self) -> str:
        return f"af_depmap_rrf_w{self.depmap_weight:g}"

    def reset(self) -> None:
        self._last_trace = {}

    def last_trace(self) -> dict[str, Any]:
        return self._last_trace

    def _direction(self, history: list[StepRecord]) -> tuple[np.ndarray | None, int]:
        """Unit vector: mean hit profile minus mean non-hit profile."""
        hit_rows, miss_rows = [], []
        for step in history:
            for obs in step.new_observations or []:
                label = obs.label
                hit = bool(label.get("hit")) if isinstance(label, dict) else bool(label)
                i = self._row.get(str(obs.candidate))
                if i is not None:
                    (hit_rows if hit else miss_rows).append(i)
        n_hits = len(hit_rows)
        if n_hits < self.min_hits:
            return None, n_hits
        q = self._P[hit_rows[:self.max_labels]].mean(axis=0)
        if len(miss_rows) >= self.min_nonhits:
            q = q - self._P[miss_rows[:self.max_labels]].mean(axis=0)
        norm = np.linalg.norm(q)
        return (q / norm if norm > 0 else None), n_hits

    @staticmethod
    def _ranks(order: list[int], n: int) -> np.ndarray:
        r = np.full(n, np.inf)
        for pos, i in enumerate(order):
            r[i] = pos
        return r

    def _rrf_term(self, v: np.ndarray) -> np.ndarray:
        """1 / (k + rank); genes without a score get the mean term."""
        ok = np.isfinite(v)
        if not ok.any():
            return np.zeros(len(v))
        order = [int(i) for i in np.argsort(-np.where(ok, v, -np.inf)) if ok[i]]
        r = self._ranks(order, len(v))
        t = np.where(np.isfinite(r), 1.0 / (RRF_K + r), np.nan)
        t[~np.isfinite(t)] = np.nanmean(t)
        return t

    def suggest(self, history: list[StepRecord], candidates: list[Any], batch_size: int,
                model_prediction: ModelPrediction | None = None,
                task_context: dict[str, Any] | None = None) -> list[Any]:
        k = min(batch_size, len(candidates))
        if not candidates:
            return []
        scores = (model_prediction.scores if model_prediction else None) or {}
        if not scores:
            self._last_trace = {"reason": "no_prediction"}
            rng = np.random.default_rng(self.seed)
            return [candidates[i] for i in rng.permutation(len(candidates))[:k]]

        n = len(candidates)
        af = np.array([scores.get(c, -np.inf) for c in candidates], dtype=np.float64)
        af_order = sorted(range(n), key=lambda i: (-af[i], str(candidates[i])))
        q, n_hits = self._direction(history)
        if q is None or self.depmap_weight == 0.0:
            self._last_trace = {"n_hits": n_hits, "depmap_active": False}
            return [candidates[i] for i in af_order[:k]]

        fused = 1.0 / (RRF_K + self._ranks(af_order, n))
        have = np.array([self._row.get(str(c), -1) for c in candidates])
        covered = have >= 0
        dep = np.full(n, np.nan)
        dep[covered] = self._P[have[covered]] @ q
        fused = fused + self.depmap_weight * self._rrf_term(dep)
        order = sorted(range(n), key=lambda i: (-fused[i], str(candidates[i])))
        self._last_trace = {"n_hits": n_hits, "depmap_active": True,
                            "n_covered": int(covered.sum())}
        return [candidates[i] for i in order[:k]]


__all__ = ["DepMapRankFusion", "load_profiles", "RRF_K"]
