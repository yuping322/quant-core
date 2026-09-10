"""Post-hoc weight scaling: adjust a solved weight vector's overall
leverage to hit a volatility target, without re-solving the underlying
optimization problem.
"""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_finite


def volatility_target_weights(
    weights: np.ndarray,
    covariance: np.ndarray,
    *,
    target_volatility: float,
    max_leverage: float | None = None,
) -> np.ndarray:
    """Scale ``weights`` uniformly so the resulting portfolio's volatility
    (``sqrt(w' Sigma w)``) equals ``target_volatility``.

    ``scale = target_volatility / current_volatility``; every weight is
    multiplied by ``scale`` (so ``sum(weights)`` is generally no longer 1
    -- this is leverage/de-leverage, not re-normalization). ``max_leverage``,
    if given, caps ``scale`` at that value (protects against a
    near-zero-volatility input driving an unbounded scale-up); ``None``
    means uncapped.

    Raises
    ------
    ValueError
        If ``target_volatility`` is not positive, if ``max_leverage`` is
        given and not positive (a non-positive cap would floor ``scale``
        at zero or below, up to and including flipping every weight's
        sign -- never a real "leverage limit"), or if the current
        portfolio volatility is exactly zero (scaling up from zero
        volatility to a positive target requires infinite leverage,
        which is not a number this function will silently produce).
    """
    if target_volatility <= 0:
        raise ValueError(f"target_volatility must be positive, got {target_volatility}")
    if max_leverage is not None and max_leverage <= 0:
        raise ValueError(f"max_leverage must be positive, got {max_leverage}")
    w = np.asarray(weights, dtype=float)
    sigma = np.asarray(covariance, dtype=float)
    require_finite(w, name="volatility_target_weights: weights")
    require_finite(sigma, name="volatility_target_weights: covariance")
    current_volatility = float(np.sqrt(max(w @ sigma @ w, 0.0)))
    if current_volatility == 0.0:
        raise ValueError("volatility_target_weights: current portfolio volatility is exactly zero")
    scale = target_volatility / current_volatility
    if max_leverage is not None:
        scale = min(scale, max_leverage)
    return w * scale
