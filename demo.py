"""Equalise a flat image and a noisy flat image, and measure what changed."""
import numpy as np

from histeq import equalize, entropy, histogram, psnr, rms_contrast


def flat_image(size=128):
    row = np.linspace(100, 130, size)
    return np.tile(row, (size, 1))


def blob_image(size=128):
    ys, xs = np.mgrid[0:size, 0:size]
    centre = (size / 2, size / 2)
    radius = np.sqrt((ys - centre[0]) ** 2 + (xs - centre[1]) ** 2)
    return 100 + 30 * np.exp(-(radius ** 2) / (2 * 18 ** 2))


def report(name, image, clean=None):
    equalised = equalize(image)
    used = int((histogram(image) > 0).sum())
    used_after = int((histogram(equalised) > 0).sum())
    print(f"{name}")
    print(f"  levels used: {used} -> {used_after}, range {image.min():.0f}-{image.max():.0f} -> "
          f"{equalised.min()}-{equalised.max()}")
    print(f"  RMS contrast: {rms_contrast(image):6.2f} -> {rms_contrast(equalised):6.2f}")
    print(f"  entropy bits: {entropy(image):6.3f} -> {entropy(equalised):6.3f}")
    if clean is not None:
        # the mapping changes intensities, so quality has to be compared with both images put through
        # the same transform; comparing an equalised image to an untouched reference measures the map
        print(f"  PSNR vs the clean image, as is:            {psnr(clean, image):6.2f} dB")
        print(f"  PSNR vs the clean image, both equalised:   {psnr(equalize(clean), equalised):6.2f} dB")
    print()


rng = np.random.default_rng(0)
flat = flat_image()
report("flat gradient (100 to 130)", flat, clean=flat)

clean = blob_image()
noisy = clean + rng.normal(scale=2.0, size=clean.shape)
report("blob plus noise (sigma 2)", noisy, clean=clean)

report("blob, no noise", clean, clean=clean)
