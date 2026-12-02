#!/usr/bin/env python3
"""Compute R_2020 on all D_shared rows, then split residuals 80:20.

Input CSV: A,Z,B_AME2020_MeV. Output AI Feynman text: A Z R2020 (no header).
Mass-bin edges are required and must be chosen after inspecting the actual A
and parity distribution, as specified by the study protocol.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from semf_core import calculate_semf, AV, AS, AC, AA, AP


def parse_edges(value: str) -> list[float]:
    try:
        edges = [float(x.strip()) for x in value.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Mass edges must be comma-separated numbers") from exc
    if not edges or edges != sorted(set(edges)):
        raise argparse.ArgumentTypeError("Provide strictly increasing internal mass edges, e.g. 80,120,160")
    return edges


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", type=Path, default=Path("data/processed/D_shared_AME2020.csv"))
    p.add_argument("--outdir", type=Path, default=Path("data/processed"))
    p.add_argument("--mass-edges", type=parse_edges, required=True,
                   help="Comma-separated internal A-bin edges, selected after inspecting the dataset")
    p.add_argument("--validation-fraction", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not (0.0 < args.validation_fraction < 1.0):
        raise ValueError("validation-fraction must be between 0 and 1")

    df = pd.read_csv(args.shared)
    required = {"A", "Z", "B_AME2020_MeV"}
    if not required.issubset(df.columns):
        raise ValueError(f"Shared CSV must contain {sorted(required)}")
    for col in ["A", "Z", "B_AME2020_MeV"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if not np.isfinite(df[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("Input contains missing/non-finite numeric values")
    if not np.allclose(df["A"], np.round(df["A"])) or not np.allclose(df["Z"], np.round(df["Z"])):
        raise ValueError("A and Z must be integers")
    df["A"] = df["A"].astype(int)
    df["Z"] = df["Z"].astype(int)
    if df.duplicated(["A", "Z"]).any():
        raise ValueError("Duplicate (A,Z) rows found in D_shared")
    if (df["A"] <= 0).any() or (df["Z"] < 0).any() or (df["Z"] > df["A"]).any():
        raise ValueError("Invalid A,Z values found")

    # 1) Compute SEMF and residual for all D_shared BEFORE splitting.
    a = df["A"].to_numpy(dtype=float)
    z = df["Z"].to_numpy(dtype=float)
    df["N"] = df["A"] - df["Z"]
    df["B_SEMF_MeV"] = calculate_semf(a, z)
    df["R2020_MeV"] = df["B_AME2020_MeV"] - df["B_SEMF_MeV"]

    # 2) Stratification combines user-inspected A bins and (Z,N) parity.
    a_bin = pd.cut(df["A"], bins=[-np.inf, *args.mass_edges, np.inf], labels=False, right=False)
    parity = np.select(
        [((df.Z % 2 == 0) & (df.N % 2 == 0)),
         ((df.Z % 2 == 0) & (df.N % 2 == 1)),
         ((df.Z % 2 == 1) & (df.N % 2 == 0))],
        ["EE", "EO", "OE"], default="OO"
    )
    df["stratum"] = [f"A{int(b)}_{q}" for b, q in zip(a_bin, parity)]
    counts = df["stratum"].value_counts()
    rare = counts[counts < 2]
    if not rare.empty:
        raise ValueError(
            "Some mass-range/parity strata contain fewer than 2 rows, so a 80:20 "
            "stratified split is not feasible with these bins. Reinspect the A bins "
            "and combine sparse adjacent mass bins; do not silently switch to an unstratified split.\n"
            + rare.to_string()
        )

    n_val = int(np.ceil(len(df) * args.validation_fraction))
    if n_val < len(counts):
        raise ValueError(
            f"Validation size ({n_val}) is smaller than the number of strata ({len(counts)}). "
            "Use fewer/coarser mass bins after inspecting the dataset."
        )

    train_df, val_df = train_test_split(
        df, test_size=args.validation_fraction, random_state=args.seed,
        shuffle=True, stratify=df["stratum"]
    )

    args.outdir.mkdir(parents=True, exist_ok=True)
    all_path = args.outdir / "D_shared_residuals_AME2020.csv"
    train_csv = args.outdir / "train_residuals.csv"
    val_csv = args.outdir / "validation_residuals.csv"
    ai_txt = args.outdir / "train_for_aifeynman.txt"
    df.sort_values(["A", "Z"]).to_csv(all_path, index=False)
    train_df.sort_values(["A", "Z"]).to_csv(train_csv, index=False)
    val_df.sort_values(["A", "Z"]).to_csv(val_csv, index=False)
    np.savetxt(ai_txt, train_df[["A", "Z", "R2020_MeV"]].to_numpy(), fmt="%.12g")

    meta = {
        "method": "residual computed on all D_shared first, then stratified split",
        "reference_source": "AME2020",
        "SEMF": {"av": AV, "as": AS, "ac": AC, "aa": AA, "ap": AP,
                 "coulomb_factor": "Z*(Z-1)/A^(1/3)",
                 "asymmetry_factor": "(A-2Z)^2/A",
                 "pairing": "+ap/sqrt(A) even-even; 0 odd-A; -ap/sqrt(A) odd-odd"},
        "mass_edges_internal": args.mass_edges,
        "validation_fraction": args.validation_fraction,
        "seed": args.seed,
        "n_shared": int(len(df)), "n_train": int(len(train_df)), "n_validation": int(len(val_df)),
        "strata_counts": {str(k): int(v) for k, v in counts.sort_index().items()},
        "outputs": {"all_residuals": str(all_path), "train_csv": str(train_csv),
                    "validation_csv": str(val_csv), "aifeynman_train_txt": str(ai_txt)},
    }
    (args.outdir / "split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ["n_shared", "n_train", "n_validation", "mass_edges_internal", "seed", "strata_counts", "outputs"]}, indent=2))


if __name__ == "__main__":
    main()
