# histogram-equalization-cv

Histogram equalisation for 8-bit grayscale images, with the measurements that answer whether it helped: levels used, RMS contrast, Shannon entropy of the intensity histogram, and PSNR against a clean reference under the same transform.

## Layout

```
histeq/enhance.py     equalize, histogram, entropy, rms_contrast, psnr
tests/test_enhance.py  7 tests
demo.py                the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
flat gradient (100 to 130)
  levels used: 31 -> 31, range 100-130 -> 0-255
  RMS contrast:   8.73 ->  76.42
  entropy bits:  4.928 ->  4.928
  PSNR vs the clean image, as is:               inf dB
  PSNR vs the clean image, both equalised:      inf dB

blob plus noise (sigma 2)
  levels used: 42 -> 37, range 92-134 -> 0-255
  RMS contrast:   6.79 ->  70.00
  entropy bits:  4.205 ->  4.191
  PSNR vs the clean image, as is:             42.14 dB
  PSNR vs the clean image, both equalised:     8.55 dB

blob, no noise
  levels used: 31 -> 31, range 100-130 -> 0-255
  RMS contrast:   6.48 ->  79.88
  entropy bits:  2.768 ->  2.768
  PSNR vs the clean image, as is:               inf dB
  PSNR vs the clean image, both equalised:      inf dB
```

`python -m pytest -q`:

```
.......                                                                  [100%]
7 passed in 0.04s
```

## What the numbers say

- A flat gradient using 31 levels (100 to 130) spreads to 0-255: RMS contrast 8.73 to 76.42.
- Entropy does not move: 4.928 bits before and after. A monotone one-to-one remap moves levels without changing how often each one occurs, so the histogram keeps its entropy. The demo for the blob image shows the same thing (2.768 before and after).
- On a blob image with sigma-2 noise, PSNR against the clean image falls from 42.14 dB to 8.55 dB once both are put through the same equalisation. That is the honest cost: it stretches the noise as hard as it stretches the signal.
- Both images have to be equalised before comparing them, otherwise the measurement is of the intensity mapping rather than of the damage.

## Limits

- Global equalisation only. Local methods (CLAHE and friends) exist because a single global mapping cannot fix a bright corner and a dark centre at once.
- It amplifies noise, measured above: 33.6 dB of PSNR lost on a noisy image.
- Grayscale 8-bit only. Colour needs a decision about which space to equalise in, and that decision is not made here.
- A constant image comes out all zeros, which is a degenerate answer rather than a useful one.
- `psnr` requires equal shapes and a shared intensity scale, so it is not a general perceptual-quality measure.
