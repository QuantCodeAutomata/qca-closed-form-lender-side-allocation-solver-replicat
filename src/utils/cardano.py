"""Cardano's formula for real cubic roots.

Implements real-root extraction for depressed cubics t^3 + pt + q = 0,
returning the real root kappa(p, q) used in the lender-side allocation solver.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)

try:
    import mpmath
    MPMATH_AVAILABLE = True
except ImportError:
    MPMATH_AVAILABLE = False


def real_cbrt(x: float) -> float:
    """Real cube root preserving sign.

    Args:
        x: Input value (can be negative).

    Returns:
        Real cube root of x: sign(x) * |x|^(1/3).
    """
    if x == 0.0:
        return 0.0
    return np.sign(x) * np.abs(x) ** (1.0 / 3.0)


def discriminant(p: float, q: float) -> float:
    """Discriminant of the depressed cubic t^3 + pt + q = 0.

    Delta = -(4p^3 + 27q^2).
    Delta > 0: three distinct real roots.
    Delta = 0: repeated root.
    Delta < 0: one real root and two complex conjugate roots.

    Args:
        p: Coefficient of t in the depressed cubic.
        q: Constant term in the depressed cubic.

    Returns:
        Discriminant value Delta.
    """
    return -(4.0 * p ** 3 + 27.0 * q ** 2)


def cardano_real_root(p: float, q: float, tol: float = 1e-10) -> float:
    """Real root of the depressed cubic t^3 + pt + q = 0 via Cardano's formula.

    For Delta < 0 (one real root): uses standard Cardano formula.
    For Delta >= 0 (three real roots): uses trigonometric form and selects the
    largest real root as the allocation candidate.

    kappa(p, q) = cbrt((-q + sqrt(-Delta/27))/2) + cbrt((-q - sqrt(-Delta/27))/2)

    Args:
        p: Linear coefficient of the depressed cubic.
        q: Constant term.
        tol: Tolerance for near-zero discriminant, triggers mpmath fallback.

    Returns:
        The relevant real root of t^3 + pt + q = 0.
    """
    disc = discriminant(p, q)

    # Near-zero discriminant: use mpmath for robustness
    if MPMATH_AVAILABLE and abs(disc) < tol:
        try:
            with mpmath.workprec(50):
                p_mp = mpmath.mpf(p)
                q_mp = mpmath.mpf(q)
                roots = mpmath.polyroots([1, 0, p_mp, q_mp])
                real_roots = [float(mpmath.re(r)) for r in roots if abs(float(mpmath.im(r))) < 1e-10]
                if real_roots:
                    return max(real_roots)
        except Exception as e:
            logger.warning(f"mpmath fallback failed: {e}, using standard formula")

    if disc <= 0:
        # One real root via standard Cardano
        inner = -disc / 27.0
        sqrt_inner = np.sqrt(max(inner, 0.0))
        t1 = real_cbrt((-q + sqrt_inner) / 2.0)
        t2 = real_cbrt((-q - sqrt_inner) / 2.0)
        return t1 + t2
    else:
        # Three real roots via trigonometric (Casus Irreducibilis)
        # t_k = 2*sqrt(-p/3)*cos(1/3 * arccos(3q/(2p) * sqrt(-3/p)) - 2*pi*k/3), k=0,1,2
        if p >= 0:
            # Should not happen for valid inputs, fall back to Cardano
            inner = -disc / 27.0
            sqrt_inner = np.sqrt(max(inner, 0.0))
            t1 = real_cbrt((-q + sqrt_inner) / 2.0)
            t2 = real_cbrt((-q - sqrt_inner) / 2.0)
            return t1 + t2

        m = 2.0 * np.sqrt(-p / 3.0)
        cos_arg = 3.0 * q / (p * m)
        cos_arg = np.clip(cos_arg, -1.0, 1.0)
        theta = np.arccos(cos_arg) / 3.0
        roots = [m * np.cos(theta - 2.0 * np.pi * k / 3.0) for k in range(3)]
        return max(roots)


# Public alias used in tests and solver cross-references
kappa = cardano_real_root
