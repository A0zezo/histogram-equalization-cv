import numpy as np
import pytest

from histeq import equalize, entropy, histogram, psnr, rms_contrast


def low_contrast(size=128):
    row = np.linspace(100, 130, size)
    return np.tile(row, (size, 1))


def test_histogram_counts_every_pixel():
    image = np.array([[0, 0, 255], [10, 10, 10]])
    counts = histogram(image)
    assert counts.sum() == image.size
    assert counts[0] == 2 and counts[255] == 1 and counts[10] == 3


def test_equalize_spreads_a_narrow_band():
    image = low_contrast()
    result = equalize(image)
    assert result.dtype == np.uint8
    assert result.min() == 0 and result.max() == 255
    assert rms_contrast(result) > rms_contrast(image)
    # a monotone one-to-one remap moves levels without changing how often each occurs, so the
    # intensity histogram keeps its entropy; only contrast is redistributed
    assert entropy(result) == pytest.approx(entropy(image), rel=1e-9)


def test_equalize_is_monotonic():
    image = np.arange(256, dtype=float).reshape(16, 16)
    result = equalize(image)
    order = np.argsort(image.ravel())
    assert np.all(np.diff(result.ravel()[order]) >= 0)


def test_constant_image_does_not_divide_by_zero():
    image = np.full((8, 8), 77.0)
    result = equalize(image)
    assert (result == 0).all()


def test_entropy_and_contrast_of_known_images():
    flat = np.zeros((10, 10))
    assert entropy(flat) == 0.0
    assert rms_contrast(flat) == 0.0
    two_levels = np.array([[0] * 50 + [255] * 50])
    assert entropy(two_levels) == pytest.approx(1.0)


def test_psnr_edges():
    image = low_contrast()
    assert psnr(image, image) == float("inf")
    noisy = image + 10
    assert 20 < psnr(image, noisy) < 40


def test_validation():
    with pytest.raises(ValueError):
        equalize(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        equalize(np.full((2, 2), 300.0))
    with pytest.raises(ValueError):
        psnr(np.zeros((2, 2)), np.zeros((3, 3)))
