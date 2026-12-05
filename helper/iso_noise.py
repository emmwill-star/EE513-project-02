"""Provisional signal-dependent noise estimates from spatially held-out RAW bursts."""

import numpy as np
import rawpy
from scipy.optimize import nnls


def _read_calibration_samples(path, fraction):
    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible
        split = int(mosaic.shape[1] * fraction) // 2 * 2
        if split < 4:
            raise ValueError("Calibration region is too narrow")
        colors = raw.raw_colors_visible[:2, :2].copy()
        blackLevels = np.asarray(raw.black_level_per_channel, dtype=np.float64)[colors]
        whiteLevel = float(raw.white_level)
        if np.any(blackLevels >= whiteLevel):
            raise ValueError("RAW white level must exceed every black level")
        samples = []
        for row in range(2):
            for column in range(2):
                samples.append(
                    (mosaic[row::4, column:split:4].astype(np.float64)
                     - blackLevels[row, column]) / (whiteLevel - blackLevels[row, column])
                )
        return np.stack(samples), mosaic.shape, colors, blackLevels, whiteLevel


def fit_burst_noise(paths, *, fraction=0.4, binCount=16):
    """Fit variance = a * signal + b from disjoint frame pairs in the left region.

    The returned estimates are provisional: motion, scene texture, clipping, and
    a limited signal range can bias a fit. Inputs must share capture settings.
    """
    paths = list(paths)
    if len(paths) < 4 or len(paths) % 2:
        raise ValueError("Provide an even number of at least four burst frames")
    if not 0 < fraction <= 0.5 or binCount < 3:
        raise ValueError("fraction must be in (0, 0.5] and binCount at least three")
    signalParts, varianceParts = [], []
    expectedMetadata = None
    for index in range(0, len(paths), 2):
        first, *metadata = _read_calibration_samples(paths[index], fraction)
        second, *otherMetadata = _read_calibration_samples(paths[index + 1], fraction)
        for current in (metadata, otherMetadata):
            if expectedMetadata is None:
                expectedMetadata = current
            elif any(not np.array_equal(a, b) for a, b in zip(expectedMetadata, current)):
                raise ValueError("Burst frames have incompatible RAW dimensions or calibration")
        signal = (first + second) / 2
        variance = (first - second) ** 2 / 2
        valid = (first > 0) & (second > 0) & (first < 0.98) & (second < 0.98)
        signalParts.append(signal[valid])
        varianceParts.append(variance[valid])
    signal = np.concatenate(signalParts)
    variance = np.concatenate(varianceParts)
    if signal.size < binCount * 100:
        raise ValueError("Too few unsaturated positive samples for noise fitting")
    edges = np.quantile(signal, np.linspace(0, 1, binCount + 1))
    binIndices = np.minimum(np.searchsorted(edges[1:], signal, side="right"), binCount - 1)
    counts = np.bincount(binIndices, minlength=binCount)
    if np.any(counts < 100):
        raise ValueError("Insufficient signal diversity for noise fitting")
    means = np.bincount(binIndices, weights=signal, minlength=binCount) / counts
    variances = np.bincount(binIndices, weights=variance, minlength=binCount) / counts
    if np.ptp(means) < 0.01:
        raise ValueError("Calibration samples do not span enough signal levels")
    coefficients, _ = nnls(np.column_stack((means, np.ones(binCount))), variances)
    if not np.any(coefficients):
        raise ValueError("Fitted noise profile is zero")
    return {
        "shot_coefficient": float(coefficients[0]),
        "read_variance": float(coefficients[1]),
        "signal_range": [float(means.min()), float(means.max())],
        "bin_signal": means.tolist(),
        "bin_variance": variances.tolist(),
        "sample_count": int(signal.size),
    }


def add_profile_noise(cleanMosaic, profile, rng):
    """Add a Gaussian approximation to calibrated signal-dependent RAW noise."""
    cleanMosaic = np.asarray(cleanMosaic)
    shot = float(profile["shot_coefficient"])
    read = float(profile["read_variance"])
    if not np.isfinite(cleanMosaic).all() or not np.isfinite([shot, read]).all():
        raise ValueError("Signal and noise coefficients must be finite")
    if shot < 0 or read < 0 or shot + read <= 0:
        raise ValueError("Noise coefficients must be nonnegative and not both zero")
    variance = shot * np.maximum(cleanMosaic, 0) + read
    return cleanMosaic + rng.normal(0, np.sqrt(variance), cleanMosaic.shape)
