#!/usr/bin/env python3
"""Inspect A/parity composition before choosing mass-stratification edges."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", type=Path, default=Path("data/processed/D_shared_AME2020.csv"))
    p.add_argument("--quantiles", type=int, default=4, help="Number of quantile intervals to suggest (inspection only)")
    args = p.parse_args()
    df = pd.read_csv(args.shared)
    required = {"A", "Z"}
    if not required.issubset(df.columns):
        raise ValueError(f"Shared file must contain {sorted(required)}")
    df["N"] = df["A"] - df["Z"]
    df["parity"] = np.select(
        [((df.Z % 2 == 0) & (df.N % 2 == 0)),
         ((df.Z % 2 == 0) & (df.N % 2 == 1)),
         ((df.Z % 2 == 1) & (df.N % 2 == 0))],
        ["even-even", "even-odd", "odd-even"], default="odd-odd"
    )
    print(f"Rows: {len(df)}")
    print(f"A range: {df.A.min()}–{df.A.max()}")
    print("\nA quantiles (suggestions only; inspect before locking bin edges):")
    q = np.linspace(0, 1, args.quantiles + 1)
    print(df.A.quantile(q).round(3).to_string())
    print("\nParity counts:")
    print(df.parity.value_counts().sort_index().to_string())
    print("\nParity by mass quantile bin:")
    labels = pd.qcut(df.A, q=args.quantiles, duplicates="drop")
    print(pd.crosstab(labels, df.parity).to_string())
    print("\nUse the observed distribution to choose --mass-edges for the split script.")


if __name__ == "__main__":
    main()
