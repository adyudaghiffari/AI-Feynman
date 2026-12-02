#!/usr/bin/env python3
from __future__ import annotations
import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "third_party/AI-Feynman/Code"
modules = ["numpy", "pandas", "scipy", "matplotlib", "sympy", "sortedcontainers", "sklearn", "torch"]
print("Python:", sys.version.split()[0])
failed = False
for name in modules:
    try:
        mod = importlib.import_module(name)
        print(f"[OK] {name}: {getattr(mod, '__version__', 'installed')}")
    except Exception as exc:
        failed = True
        print(f"[FAIL] {name}: {exc}")
for command in ["gfortran", "csh", "timeout"]:
    found = shutil.which(command)
    print(f"[{'OK' if found else 'FAIL'}] {command}: {found or 'not found'}")
for binary in ["symbolic_regress1.x", "symbolic_regress2.x", "symbolic_regress3.x", "symbolic_regress_mdl2.x", "symbolic_regress_mdl3.x"]:
    found = (CODE / binary).exists()
    print(f"[{'OK' if found else 'FAIL'}] {binary}: {'compiled' if found else 'missing; run compile.sh'}")
if failed:
    raise SystemExit(1)
