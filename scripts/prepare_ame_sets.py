#!/usr/bin/env python3
"""Build D_shared and D_new from already-filtered, normalized AME CSV files.

AME2016 input needs columns A,Z only.
AME2020 input needs A,Z,B_AME2020_MeV.
Filtering (ground state, no isomer/excitation, no TMS/#, one row per A,Z)
must be completed before running this script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["A", "Z"]


def load_keys(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(KEYS) - set(df.columns)
    if missing:
        raise ValueError(f"{label}: missing required columns: {sorted(missing)}")
    out = df[KEYS].copy()
    for col in KEYS:
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.isna().any() or not np.allclose(numeric, np.round(numeric)):
            raise ValueError(f"{label}: {col} must contain finite integers only")
        out[col] = numeric.astype(int)
    if out.duplicated(KEYS).any():
        dup = out[out.duplicated(KEYS, keep=False)].head(10)
        raise ValueError(f"{label}: duplicate (A,Z) rows found:\n{dup}")
    if ((out["A"] <= 0) | (out["Z"] < 0) | (out["Z"] > out["A"])).any():
        raise ValueError(f"{label}: invalid A,Z values found")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ame2016", type=Path, required=True, help="Filtered/normalized AME2016 CSV with A,Z")
    p.add_argument("--ame2020", type=Path, required=True, help="Filtered/normalized AME2020 CSV with A,Z,B_AME2020_MeV")
    p.add_argument("--outdir", type=Path, default=Path("data/processed"))
    args = p.parse_args()

    if not args.ame2016.exists() or not args.ame2020.exists():
        raise FileNotFoundError("Input CSV not found. Check the paths.")

    ame16 = load_keys(args.ame2016, "AME2016")
    ame20_raw = pd.read_csv(args.ame2020)
    required = set(KEYS + ["B_AME2020_MeV"])
    missing = required - set(ame20_raw.columns)
    if missing:
        raise ValueError(f"AME2020: missing required columns: {sorted(missing)}")
    ame20 = ame20_raw[KEYS + ["B_AME2020_MeV"]].copy()
    for col in KEYS:
        numeric = pd.to_numeric(ame20[col], errors="coerce")
        if numeric.isna().any() or not np.allclose(numeric, np.round(numeric)):
            raise ValueError(f"AME2020: {col} must contain finite integers only")
        ame20[col] = numeric.astype(int)
    ame20["B_AME2020_MeV"] = pd.to_numeric(ame20["B_AME2020_MeV"], errors="coerce")
    if not np.isfinite(ame20["B_AME2020_MeV"]).all():
        raise ValueError("AME2020: B_AME2020_MeV contains missing or non-finite values")
    if ame20.duplicated(KEYS).any():
        dup = ame20[ame20.duplicated(KEYS, keep=False)].head(10)
        raise ValueError(f"AME2020: duplicate (A,Z) rows found:\n{dup}")
    if ((ame20["A"] <= 0) | (ame20["Z"] < 0) | (ame20["Z"] > ame20["A"])).any():
        raise ValueError("AME2020: invalid A,Z values found")

    # Membership is based only on the identity key (A,Z). AME2016 energy values
    # are intentionally not loaded or used as regression targets.
    shared = ame16.merge(ame20, on=KEYS, how="inner", validate="one_to_one")
    new = ame20.merge(ame16, on=KEYS, how="left", indicator=True, validate="one_to_one")
    new = new.loc[new["_merge"] == "left_only", KEYS + ["B_AME2020_MeV"]].copy()

    args.outdir.mkdir(parents=True, exist_ok=True)
    shared_path = args.outdir / "D_shared_AME2020.csv"
    new_path = args.outdir / "D_new_AME2020.csv"
    shared.sort_values(KEYS).to_csv(shared_path, index=False)
    new.sort_values(KEYS).to_csv(new_path, index=False)

    summary = {
        "ame2016_valid_count": int(len(ame16)),
        "ame2020_valid_count": int(len(ame20)),
        "D_shared_count": int(len(shared)),
        "D_new_count": int(len(new)),
        "membership_key": ["A", "Z"],
        "reference_energy_source": "AME2020 only",
        "outputs": {"D_shared": str(shared_path), "D_new": str(new_path)},
    }
    (args.outdir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
