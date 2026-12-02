"""Locked macroscopic SEMF baseline (Chowdhury, Samanta & Basu, 2005)."""
from __future__ import annotations
import numpy as np

AV, AS, AC, AA, AP = 15.78, 18.34, 0.71, 23.21, 12.00


def calculate_semf(a, z):
    """Return B_SEMF in MeV for array-like A and Z."""
    a = np.asarray(a, dtype=float)
    z = np.asarray(z, dtype=float)
    if np.any(a <= 0) or np.any(z < 0) or np.any(z > a):
        raise ValueError("Require A > 0 and 0 <= Z <= A")
    n = a - z
    pairing = np.zeros(np.broadcast_shapes(a.shape, z.shape), dtype=float)
    a, z, n = np.broadcast_arrays(a, z, n)
    even_even = ((z % 2 == 0) & (n % 2 == 0))
    odd_odd = ((z % 2 == 1) & (n % 2 == 1))
    pairing[even_even] = AP / np.sqrt(a[even_even])
    pairing[odd_odd] = -AP / np.sqrt(a[odd_odd])
    return (
        AV * a
        - AS * a ** (2.0 / 3.0)
        - AC * z * (z - 1.0) / a ** (1.0 / 3.0)
        - AA * (a - 2.0 * z) ** 2 / a
        + pairing
    )
