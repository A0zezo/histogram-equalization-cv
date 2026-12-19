"""Histogram equalisation for 8-bit grayscale images, plus the measurements that show what it did.

Equalisation maps each intensity through the normalised cumulative distribution, which spreads the
values a flat image is squeezed into across the whole 0-255 range. The measurements here are the ones
that answer "did that help": Shannon entropy of the intensity distribution, RMS contrast, and PSNR
against a reference when there is one.
"""
from __future__ import annotations

import numpy as np


def _as_image(image) -> np.ndarray:
    data = np.asarray(image, dtype=float)
    if data.ndim != 2:
        raise ValueError("expected a two-dimensional grayscale image")
    if data.size == 0:
        raise ValueError("image is empty")
    if data.min() < 0 or data.max() > 255:
        raise ValueError("intensities must be in 0..255")
    return data


def histogram(image, bins: int = 256) -> np.ndarray:
    data = _as_image(image)
    counts, _ = np.histogram(data, bins=bins, range=(0, 256))
    return counts


def equalize(image) -> np.ndarray:
    """Return the equalised image as uint8 in 0..255."""
    data = _as_image(image)
    counts, edges = np.histogram(data, bins=256, range=(0, 256))
    cumulative = counts.cumsum()
    if cumulative[-1] == 0:
        return np.zeros_like(data, dtype=np.uint8)
    # the standard mapping: cdf scaled to 0..255, using the first non-zero bin as the floor
    cdf_min = cumulative[cumulative > 0].min()
    denominator = data.size - cdf_min
    if denominator == 0:
        return np.zeros_like(data, dtype=np.uint8)
    scaled = (cumulative - cdf_min) / denominator * 255.0
    scaled = np.clip(scaled, 0, 255)
    indexes = np.clip(np.digitize(data.ravel(), edges) - 1, 0, 255)
    return scaled[indexes].reshape(data.shape).astype(np.uint8)


def entropy(image) -> float:
    """Shannon entropy of the intensity distribution, in bits."""
    counts = histogram(image)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def rms_contrast(image) -> float:
    data = _as_image(image)
    return float(data.std())


def psnr(reference, test) -> float:
    """Peak signal-to-noise ratio in dB; infinite when the two images are identical."""
    first = _as_image(reference)
    second = _as_image(test)
    if first.shape != second.shape:
        raise ValueError("images must have the same shape")
    error = np.mean((first - second) ** 2)
    if error == 0:
        return float("inf")
    return float(10 * np.log10(255.0 ** 2 / error))
