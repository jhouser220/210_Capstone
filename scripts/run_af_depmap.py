"""Run AssayFormer alone and AssayFormer + DepMap on an AssayBench screen set.

Ten rounds of 100 genes, seed 0, no language model. Two candidate pools:

  library  each screen's own library intersected with data/candidate_genes_23742.txt.gz
           (the setting of the no-LLM tables; use --min-genes 18000 on the folds)
  shared   the AssayLoop paper's shared pool: genes measured in at least two screens of
           the set (21,147 genes for paper_test); picks outside a screen's library
           are never hits

Screen descriptions come from the embedding cache shipped with AssayLoop; a cache
miss stops the run instead of calling an API, so a run costs nothing.

    python scripts/run_af_depmap.py --screen-set validation --min-genes 18000 \
        --checkpoint $CKPT --atlas depmap_26q1_noeval.npz --out results/validation_fold.csv

Output: one row per (policy, screen) in the schema of data/results/.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afdm.depmap_fusion import DepMapRankFusion  # noqa: E402

log = logging.getLogger("run_af_depmap")
POLICIES = {"AssayFormer": 0.0, "AF + DepMap": 0.5}
FIELDS = ["base_policy", "llm_opening", "screen", "known_hits", "library_size", "pool", "hits",
          "round_hits", "picks_sha"]


def cached_descriptions(screens) -> dict[str, np.ndarray]:
    from assayloop.amortized.text_embed import (
        EMBED_MODEL, EmbeddingCache, _text_key, screen_description_text)
    cache = EmbeddingCache()
    out, missing = {}, []
    for s in screens:
        v = cache.get(_text_key(screen_description_text(s), model=EMBED_MODEL))
        if v is None:
            missing.append(s.dataset_name)
        else:
            out[s.dataset_name] = np.asarray(v, dtype=np.float32)
    if missing:
        raise SystemExit(f"descriptions not in the shipped cache: {missing}")
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen-set", required=True,
                    help="paper_test, paper_validation, validation or test")
    ap.add_argument("--pool", choices=("library", "shared"), default="library")
    ap.add_argument("--min-genes", type=int, default=0,
                    help="keep screens with more genes than this (18000 = genome-scale)")
    ap.add_argument("--checkpoint", required=True, type=Path,
                    help="AssayFormer snapshot directory (contains model_last.pt)")
    ap.add_argument("--atlas", required=True, type=Path,
                    help="output of scripts/build_depmap_atlas.py")
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/candidate_genes_23742.txt.gz",
                    help="gene list a library pool is intersected with")
    ap.add_argument("--screens", default="", help="comma-separated subset of screens")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    from assaybench.data.screens import gene_universe
    from assayloop.experiment.runner import RunConfig, make_model, run_one_screen
    from assayloop.tasks.screen_sets import load_screens

    screens = load_screens(target_set=a.screen_set)
    shared = sorted(gene_universe(screens, min_screen_freq=2)) if a.pool == "shared" else None
    with gzip.open(a.candidates, "rt") as fh:
        candidates = set(fh.read().split())
    if a.min_genes:
        screens = [s for s in screens if s.num_genes > a.min_genes]
    if a.screens:
        want = set(a.screens.split(","))
        screens = [s for s in screens if s.dataset_name in want]
    desc = cached_descriptions(screens)
    policies = [p.strip() for p in a.policies.split(",") if p.strip()]
    log.info("%s: %d screens, %s pool, policies %s", a.screen_set, len(screens), a.pool, policies)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for i, rec in enumerate(screens):
            sid = rec.dataset_name
            pool = shared if shared is not None else sorted(set(rec.genes) & candidates)
            model = make_model("amortized_ranker", overrides={
                "checkpoint": str(a.checkpoint), "ckpt_file": "model_last.pt",
                "device": a.device, "desc_emb_by_name": {sid: desc[sid]}}, seed=0)
            for p in model.net.parameters():
                p.requires_grad_(False)
            for policy in policies:
                acq = DepMapRankFusion(profile_npz=a.atlas, depmap_weight=POLICIES[policy], seed=0)
                cfg = RunConfig(model="amortized_ranker", acq=acq.name(), batch_size=100, n_steps=10,
                                warm_start_size=0, seed=0, model_overrides={}, acq_overrides={},
                                metrics=["hits_auc", "batch_hits"], universe_genes=pool,
                                max_shortfall_frac=None, persist=False)
                res = run_one_screen(rec, cfg, run_id=f"afdm-{i:02d}-{sid}", sweep_id="af_depmap",
                                     verbose=False, model_obj=model, acq_obj=acq)
                picks = [g for st in res.history for g in (st.acquired_batch or [])]
                round_hits = [int(st.metrics.get("batch_n_hits", 0) or 0) for st in res.history]
                hits = int(res.history[-1].metrics["n_hits"])
                assert sum(round_hits) == hits and len(set(picks)) == len(picks)
                w.writerow(dict(base_policy=policy, llm_opening="none", screen=sid,
                                known_hits=rec.total_hits, library_size=rec.num_genes, pool=len(pool),
                                hits=hits, round_hits=";".join(map(str, round_hits)),
                                picks_sha=hashlib.sha256("\n".join(picks).encode()).hexdigest()[:16]))
                log.info("[%d/%d] %-10s %-12s hits=%d", i + 1, len(screens), sid, policy, hits)
            fh.flush()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
