#!/usr/bin/env python3
"""Evaluate a manually locked SEMF correction on validation and external data.

This script must only be run after the final correction equation is locked using
training + validation. The required --confirm-equation-locked flag is a deliberate
checkpoint. D_new is not read by the training or candidate-selection scripts.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sympy as sp
from semf_core import calculate_semf


def load_table(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"A", "Z", "B_AME2020_MeV"}
    if not required.issubset(df.columns):
        raise ValueError(f"{label} must contain columns {sorted(required)}")
    for col in ["A", "Z", "B_AME2020_MeV"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if not np.isfinite(df[["A", "Z", "B_AME2020_MeV"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{label} contains missing or non-finite values")
    df["A"] = df["A"].astype(int)
    df["Z"] = df["Z"].astype(int)
    if df.duplicated(["A", "Z"]).any():
        raise ValueError(f"{label} contains duplicate (A,Z)")
    if (df.A <= 0).any() or (df.Z < 0).any() or (df.Z > df.A).any():
        raise ValueError(f"{label} contains invalid A,Z")
    return df


def load_correction(path: Path):
    equation = path.read_text(encoding="utf-8").strip()
    if not equation:
        raise ValueError("Final correction equation file is empty")
    A, Z, x0, x1 = sp.symbols("A Z x0 x1")
    expr = sp.sympify(equation, locals={"A": A, "Z": Z, "x0": x0, "x1": x1})
    unknown = expr.free_symbols - {A, Z, x0, x1}
    if unknown:
        raise ValueError(f"Unexpected symbols in final equation: {sorted(map(str, unknown))}")
    # Support both the AI-Feynman raw notation x0,x1 and the reviewed A,Z notation.
    expr = expr.subs({x0: A, x1: Z})
    fn = sp.lambdify((A, Z), expr, modules="numpy")
    return equation, str(expr), fn


def predict_b(df: pd.DataFrame, correction_fn, use_correction: bool) -> np.ndarray:
    base = calculate_semf(df.A.to_numpy(), df.Z.to_numpy())
    if not use_correction:
        return np.asarray(base, dtype=float)
    with np.errstate(all="ignore"):
        corr = np.asarray(correction_fn(df.A.to_numpy(), df.Z.to_numpy()))
    if np.iscomplexobj(corr):
        if np.any(np.abs(np.imag(corr)) > 1e-10):
            raise ValueError("Correction equation produces complex values")
        corr = np.real(corr)
    corr = np.asarray(corr, dtype=float)
    if corr.ndim == 0:
        corr = np.full(len(df), float(corr))
    corr = corr.reshape(-1)
    if len(corr) != len(df) or not np.isfinite(corr).all():
        raise ValueError("Correction equation produced non-finite or malformed predictions")
    return base + corr


def metric_row(split: str, observable: str, model: str, ref, pred) -> dict:
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - ref
    return {"dataset": split, "observable": observable, "model": model, "n": int(len(err)),
            "RMSE_MeV": float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan,
            "MAE_MeV": float(np.mean(np.abs(err))) if len(err) else np.nan}


def separation_metrics(targets: pd.DataFrame, neighbor_table: pd.DataFrame,
                        target_membership: set[tuple[int, int]],
                        neighbor_membership: set[tuple[int, int]] | None,
                        observable: str, split_label: str, correction_fn) -> list[dict]:
    lookup = {(int(r.A), int(r.Z)): float(r.B_AME2020_MeV)
              for r in neighbor_table.itertuples(index=False)}
    rows = []
    ref_vals, pred1_vals, pred2_vals = [], [], []
    for r in targets.itertuples(index=False):
        key = (int(r.A), int(r.Z))
        if key not in target_membership:
            continue
        if observable == "Sn":
            nkey = (key[0] - 1, key[1])
        else:
            nkey = (key[0] - 1, key[1] - 1)
        if nkey not in lookup:
            continue
        if neighbor_membership is not None and nkey not in neighbor_membership:
            continue
        b_t_ref = float(r.B_AME2020_MeV)
        b_n_ref = lookup[nkey]
        a_arr = np.array([key[0], nkey[0]], dtype=float)
        z_arr = np.array([key[1], nkey[1]], dtype=float)
        b1 = calculate_semf(a_arr, z_arr)
        with np.errstate(all="ignore"):
            corr = np.asarray(correction_fn(a_arr, z_arr))
        if np.iscomplexobj(corr):
            if np.any(np.abs(np.imag(corr)) > 1e-10):
                continue
            corr = np.real(corr)
        corr = np.asarray(corr, dtype=float).reshape(-1)
        if len(corr) != 2 or not np.isfinite(corr).all():
            continue
        b2 = b1 + corr
        ref_vals.append(b_t_ref - b_n_ref)
        pred1_vals.append(float(b1[0] - b1[1]))
        pred2_vals.append(float(b2[0] - b2[1]))
    rows.append(metric_row(split_label, observable, "Model 1 - SEMF", ref_vals, pred1_vals))
    rows.append(metric_row(split_label, observable, "Model 2 - SEMF + AI Feynman", ref_vals, pred2_vals))
    return rows


def evaluate_split(label: str, targets: pd.DataFrame, neighbors: pd.DataFrame,
                   require_neighbor_in_target_set: bool, correction_fn,
                   include_binding: bool = True) -> list[dict]:
    target_set = set(zip(targets.A.astype(int), targets.Z.astype(int)))
    neighbor_set = target_set if require_neighbor_in_target_set else None
    output = []
    # Binding-energy metrics are not repeated in the separation-energy robustness subset.
    if include_binding:
        b_ref = targets.B_AME2020_MeV.to_numpy(dtype=float)
        b1 = predict_b(targets, correction_fn, False)
        b2 = predict_b(targets, correction_fn, True)
        output.append(metric_row(label, "B", "Model 1 - SEMF", b_ref, b1))
        output.append(metric_row(label, "B", "Model 2 - SEMF + AI Feynman", b_ref, b2))
    output.extend(separation_metrics(targets, neighbors, target_set, neighbor_set, "Sn", label, correction_fn))
    output.extend(separation_metrics(targets, neighbors, target_set, neighbor_set, "Sp", label, correction_fn))
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm-equation-locked", action="store_true", required=True,
                   help="Explicitly confirm final equation was selected using D_shared training/validation only")
    p.add_argument("--equation", type=Path, required=True, help="One-line final correction equation f(A,Z)")
    p.add_argument("--ame2020-valid", type=Path, required=True, help="Full filtered AME2020 valid table for neighbor lookups")
    p.add_argument("--validation", type=Path, default=Path("data/processed/validation_residuals.csv"))
    p.add_argument("--new", type=Path, default=Path("data/processed/D_new_AME2020.csv"))
    p.add_argument("--outdir", type=Path, default=Path("results/final_evaluation"))
    args = p.parse_args()

    _, mapped, correction_fn = load_correction(args.equation)
    all20 = load_table(args.ame2020_valid, "AME2020 valid")
    val = load_table(args.validation, "validation")
    new = load_table(args.new, "D_new")
    all20_keys = set(zip(all20.A, all20.Z))
    if not set(zip(val.A, val.Z)).issubset(all20_keys):
        raise ValueError("Validation contains a key not found in AME2020 valid table")
    if not set(zip(new.A, new.Z)).issubset(all20_keys):
        raise ValueError("D_new contains a key not found in AME2020 valid table")

    rows = []
    rows.extend(evaluate_split("validation_internal", val, val, True, correction_fn))
    rows.extend(evaluate_split("external_main", new, all20, False, correction_fn))
    rows.extend(evaluate_split("external_robustness", new, all20, True, correction_fn, include_binding=False))

    args.outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.outdir / "metrics.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    meta = {"equation_file": str(args.equation), "equation_mapped_A_Z": mapped,
            "ame2020_valid_rows": len(all20), "validation_targets": len(val), "new_targets": len(new),
            "external_energy_separation_main_neighbor_rule": "neighbor must be valid in AME2020; need not be in D_new",
            "robustness_neighbor_rule": "both target and neighbor must be in D_new",
            "warning": "Validation was used for candidate selection; validation metrics are internal/diagnostic, not an independent test.",
            "metrics_file": str(metrics_path)}
    (args.outdir / "evaluation_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nSaved: {metrics_path}")


if __name__ == "__main__":
    main()
