# AssayFormer + DepMap

Personal repository for my DATASCI 210 capstone work on **AssayFormer + DepMap**: adding outside biological data to [AssayLoop](https://github.com/Genentech/AssayLoop)'s gene-selection model for CRISPR screens.

AssayLoop picks genes to test in ten rounds of 100. A language model can choose the first rounds, and AssayFormer, a transformer trained on 1,349 past screens, chooses the rest. AssayFormer knows only what those past screens knew. AF + DepMap adds an independent signal from the [Cancer Dependency Map](https://depmap.org): each round, the screen's revealed hits and non-hits define a direction in DepMap's cell-line dependency space, untested genes are ranked by how closely their profiles follow it, and that ranking is fused with AssayFormer's:

```
score(g) = 1 / (60 + rank_AssayFormer(g)) + 0.5 / (60 + rank_DepMap(g))
```

With weight 0 the policy is AssayFormer exactly.

## Results

**No language model, each screen's own library** (recall in %):

| Panel | Screens | Hits, AssayFormer → AF + DepMap | Screen-average recall | Pooled recall |
|---|---|---|---|---|
| External assays | 11 | 3,316 → 3,321 (+5) | 32.5 → 33.0 | 41.2 → 41.3 |
| paper_test (curated) | 20 | 1,710 → 1,871 (+161) | 23.9 → 28.0 | 21.3 → 23.4 |
| paper_validation (curated) | 20 | 7,257 → 7,197 (−60) | 31.6 → 32.0 | 40.3 → 39.9 |
| Validation fold, genome-scale | 69 | 11,498 → 11,512 (+14) | 26.9 → 28.2 | 28.7 → 28.7 |
| TEST fold, genome-scale | 146 | 6,981 → 7,529 (+548) | 26.5 → 28.8 | 15.5 → 16.7 |

Screen-average recall rises on every panel, and the gain is largest on screens with few known hits (TEST fold, fewer than 50 hits: 32.4% → 38.0%). The DepMap weight was chosen on the validation fold; the TEST fold was held out for that choice.

**With a language model opening** (the LLM picks rounds 1–3), on 15 paper_test screens against AssayFormer alone:

| Policy | Change in hits | Screen-average recall |
|---|---|---|
| AssayFormer alone | — | 26.1% |
| AF + DepMap, no LLM | +140 | 29.7% |
| GPT-5.6 Sol opening → AF + DepMap | +183 | 31.2% |
| Gemini 3.5 Flash-Lite opening → AF + DepMap | −93 | 26.8% |

A strong LLM opening adds to AF + DepMap; a weak one costs hits on hit-rich screens. LLMs pick far less popular genes than AssayFormer (median training hit rate 4.1% vs 29.3%), and their advantage is front-loaded: about 13× random in round 1, overtaken by AssayFormer from round 3.

All of this is in [`notebooks/af_depmap_results.ipynb`](notebooks/af_depmap_results.ipynb), with the figures in [`figures/`](figures/).

## Repository layout

| Path | Contents |
|---|---|
| [`src/afdm/depmap_fusion.py`](src/afdm/depmap_fusion.py) | The AF + DepMap policy, as an AssayLoop acquisition function |
| [`scripts/build_depmap_atlas.py`](scripts/build_depmap_atlas.py) | Builds the DepMap atlas with the evaluation screens' cell lines removed |
| [`scripts/run_af_depmap.py`](scripts/run_af_depmap.py) | Runs AssayFormer alone and AF + DepMap on an AssayBench screen set |
| [`notebooks/af_depmap_results.ipynb`](notebooks/af_depmap_results.ipynb) | Every table and figure, rebuilt from `data/` |
| [`data/results/no_llm/`](data/results/no_llm/) | Per-screen hits for AssayFormer and AF + DepMap on the five panels |
| [`data/results/llm_opening/`](data/results/llm_opening/) | Per-screen hits with and without an LLM opening (Flash-Lite, GPT-5.6 Sol) |
| [`data/popularity/`](data/popularity/) | Recall and pick composition by gene popularity |
| [`data/assayloop_paper/`](data/assayloop_paper/) | A subset of the AssayLoop paper's published per-round results |
| `data/candidate_genes_23742.txt.gz` | Gene list each library pool is intersected with |

Each results CSV has one row per (policy, LLM opening, screen): known hits, library size, pool size, hits found, hits per round and a hash of the genes picked.

## Rebuild the tables and figures

```sh
python3 -m pip install -r requirements.txt
jupyter notebook notebooks/af_depmap_results.ipynb
```

## Rerun the campaigns

The no-LLM runs need no API key and no paid calls.

1. **AssayLoop.** Install upstream AssayLoop at the commit used:
   ```sh
   git clone https://github.com/Genentech/AssayLoop && cd AssayLoop
   git checkout e7251af && uv sync --extra torch
   ```
   Run the scripts below with that environment's Python.
2. **AssayFormer checkpoint.** The printed directory is `$CKPT`:
   ```python
   from huggingface_hub import snapshot_download
   print(snapshot_download("Genentech/assayformer", revision="4927703e5903984ae0254a9fe8e93ec0b29c27e4"))
   ```
3. **DepMap atlas.** Download `CRISPRGeneEffect.csv` and `Model.csv` from [DepMap Public 26Q1](https://depmap.org/portal/download), then:
   ```sh
   python scripts/build_depmap_atlas.py --gene-effect CRISPRGeneEffect.csv \
       --model Model.csv --out depmap_26q1_noeval.npz
   ```
4. **Run.** For example, the genome-scale validation fold and paper_test on the paper's shared pool:
   ```sh
   python scripts/run_af_depmap.py --screen-set validation --min-genes 18000 \
       --checkpoint $CKPT --atlas depmap_26q1_noeval.npz --out validation_fold.csv
   python scripts/run_af_depmap.py --screen-set paper_test --pool shared \
       --checkpoint $CKPT --atlas depmap_26q1_noeval.npz --out paper_test_shared.csv
   ```
   The output has the same columns as `data/results/`, so `picks_sha` can be compared directly. On the original machine these runs reproduced the saved results pick for pick.

The LLM openings came from recorded Gemini 3.5 Flash-Lite and GPT-5.6 Sol runs, which need paid API access; this repository holds their results, not the API runs.

## Notes

- One run per screen and policy, and one LLM sample per opening, so small per-screen differences are noisy.
- Enrichment-style metrics weight hit-sparse screens heavily; the tables report hits and recall.
- The AssayLoop paper's per-round results in `data/assayloop_paper/` come from its [project site](https://genentech.github.io/AssayLoop/recovery.html).
