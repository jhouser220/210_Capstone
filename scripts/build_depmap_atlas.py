"""Build the DepMap atlas used by the fusion: CRISPR gene effects, with the
evaluation screens' own cell lines removed.

Inputs, from https://depmap.org/portal/download (DepMap Public 26Q1):
    CRISPRGeneEffect.csv   cell lines x genes, columns named "SYMBOL (ENTREZ)"
    Model.csv              cell-line metadata (ModelID, CellLineName, ...)

Every evaluation screen's ``cell_line`` is matched to a DepMap ModelID by name
and that line is dropped, across all four AssayLoop evaluation sets. This keeps
768 of DepMap's 808 cell lines, the atlas used for every result in this repo.

    python build_depmap_atlas.py --gene-effect CRISPRGeneEffect.csv \
        --model Model.csv --out depmap_26q1_noeval.npz

``--gene-effect`` also accepts an ``.npz`` with ``values``, ``rows`` and
``cols`` arrays, to skip re-parsing the CSV.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from assayloop.tasks import load_screens

EVAL_SETS = ("paper_validation", "paper_test", "validation", "test")

# Engineered derivatives and subclones that DepMap lists under the parent line.
ALIAS = {
    "HUH751": "HUH7",            # Huh-7.5.1 is a Huh-7 subclone
    "HELARELAMNEONGREEN": "HELA",
    "CALU1ACE2": "CALU1",
    "HEK293TACE2": "HEK293T",
}


def norm(x) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(x).upper())


def line_map(model_csv: Path) -> dict[str, str]:
    """Normalized cell-line name -> ModelID, from Model.csv."""
    mod = pd.read_csv(model_csv, low_memory=False)
    by: dict[str, str] = {}
    for _, r in mod.iterrows():
        for col in ("StrippedCellLineName", "CellLineName"):
            k = norm(r[col])
            if k and k not in by:
                by[k] = r["ModelID"]
    return by


def resolve(cell_line, by: dict[str, str]) -> str | None:
    """Try the whole name, then the part before "(", then before "/"."""
    for cand in (cell_line, str(cell_line).split("(")[0], str(cell_line).split("/")[0]):
        k = norm(cand)
        k = ALIAS.get(k, k)
        if k in by:
            return by[k]
    return None


def load_gene_effect(path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """(values float32, ModelIDs, gene symbols). Keeps the first of duplicate symbols."""
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=True)
        return (np.asarray(z["values"], dtype=np.float32),
                [str(r) for r in z["rows"]], [str(c) for c in z["cols"]])
    df = pd.read_csv(path, index_col=0, low_memory=False)
    df.columns = [c.split(" (")[0] for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    return (df.to_numpy(dtype=np.float32), [str(r) for r in df.index],
            [str(c) for c in df.columns])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gene-effect", required=True, type=Path,
                    help="CRISPRGeneEffect.csv (or a cached .npz of it)")
    ap.add_argument("--model", required=True, type=Path, help="Model.csv")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    values, rows, cols = load_gene_effect(a.gene_effect)
    print(f"DepMap: {len(rows)} cell lines x {len(cols)} genes")

    by = line_map(a.model)
    present = set(rows)
    drop: set[str] = set()
    for name in EVAL_SETS:
        n = 0
        for s in load_screens(target_set=name):
            mid = resolve(s.cell_line, by)
            if mid in present:
                drop.add(mid)
                n += 1
        print(f"  {name:17s} {n:4d} screens use a cell line that is in DepMap")
    keep = [i for i, r in enumerate(rows) if r not in drop]
    print(f"dropping {len(drop)} cell lines, keeping {len(keep)} of {len(rows)}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, values=np.ascontiguousarray(values[keep]),
             rows=np.array([rows[i] for i in keep], dtype=object),
             cols=np.array(cols, dtype=object))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
