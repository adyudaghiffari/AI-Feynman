#!/usr/bin/env python3
"""Score AI Feynman candidates on the held-out validation residuals.

This script uses physical-unit RMSE/MAE (MeV), not AI Feynman's internal
information-theoretic score. It does not retrain or refit candidate constants.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import sympy as sp


def evaluate(expr_text: str, a: np.ndarray, z: np.ndarray, y: np.ndarray) -> dict:
    x0, x1 = sp.symbols("x0 x1")
    expr = sp.sympify(expr_text, locals={"x0": x0, "x1": x1})
    unknown = expr.free_symbols - {x0, x1}
    if unknown:
        raise ValueError(f"unexpected free symbols: {sorted(map(str, unknown))}")
    fn = sp.lambdify((x0, x1), expr, modules="numpy")
    with np.errstate(all="ignore"):
        pred = np.asarray(fn(a, z))
    if pred.ndim == 0:
        pred = np.full_like(y, float(pred), dtype=float)
    pred = np.asarray(pred)
    if np.iscomplexobj(pred):
        if np.any(np.abs(np.imag(pred)) > 1e-10):
            raise ValueError("complex-valued prediction on validation data")
        pred = np.real(pred)
    pred = pred.astype(float).reshape(-1)
    if pred.size != y.size:
        raise ValueError(f"prediction length {pred.size} does not match validation rows {y.size}")
    finite = np.isfinite(pred)
    valid_fraction = float(finite.mean())
    if not finite.all():
        return {"status": "INVALID_NONFINITE", "valid_fraction": valid_fraction,
                "rmse_mev": np.nan, "mae_mev": np.nan, "max_abs_prediction_mev": np.nan,
                "expression_A_Z": str(expr.subs({x0: sp.Symbol("A"), x1: sp.Symbol("Z")}))}
    error = pred - y
    return {"status": "OK", "valid_fraction": valid_fraction,
            "rmse_mev": float(np.sqrt(np.mean(error ** 2))),
            "mae_mev": float(np.mean(np.abs(error))),
            "max_abs_prediction_mev": float(np.max(np.abs(pred))),
            "expression_A_Z": str(expr.subs({x0: sp.Symbol("A"), x1: sp.Symbol("Z")}))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--validation", type=Path, default=Path("data/processed/validation_residuals.csv"))
    p.add_argument("--output", type=Path, default=Path("results/validation_candidate_scores.csv"))
    args = p.parse_args()
    cand = pd.read_csv(args.candidates)
    val = pd.read_csv(args.validation)
    required = {"expression_x0_x1"}
    if not required.issubset(cand.columns):
        raise ValueError(f"Candidate file must contain {sorted(required)}")
    if not {"A", "Z", "R2020_MeV"}.issubset(val.columns):
        raise ValueError("Validation file must contain A,Z,R2020_MeV")
    a = val.A.to_numpy(dtype=float)
    z = val.Z.to_numpy(dtype=float)
    y = val.R2020_MeV.to_numpy(dtype=float)
    rows = []
    for _, candidate in cand.iterrows():
        expr = str(candidate["expression_x0_x1"])
        try:
            result = evaluate(expr, a, z, y)
        except Exception as exc:
            result = {"status": f"ERROR: {type(exc).__name__}: {exc}", "valid_fraction": 0.0,
                      "rmse_mev": np.nan, "mae_mev": np.nan,
                      "max_abs_prediction_mev": np.nan, "expression_A_Z": ""}
        rows.append({**candidate.to_dict(), **result})
    out = pd.DataFrame(rows)
    out["_sort"] = out["rmse_mev"].fillna(np.inf)
    out = out.sort_values(["_sort", "complexity_bits"], ascending=[True, True]).drop(columns="_sort")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Validation rows: {len(val)}")
    print(f"Candidates scored: {len(out)}")
    print(f"Saved: {args.output}")
    print(out[[c for c in ["candidate_id", "complexity_bits", "rmse_mev", "mae_mev", "status", "expression_A_Z"] if c in out.columns]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
