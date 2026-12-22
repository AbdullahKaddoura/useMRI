# Tumor, WebKit and narrow-window checks (2026-12-22)

## Tumor cases

Two BraTS-Africa cases run through the local API with the nnU-Net model, compared with their reference annotations. Both were already used in B5, so this is a repeat check, not new evidence of accuracy.

| Case | Whole tumor: predicted / reference mL (Dice) | Enhancing: predicted / reference mL (Dice) |
|---|---|---|
| 00014 (small enhancing region) | 108.9 / 120.3 (0.950) | 6.5 / 7.9 (0.870) |
| 00015 (large) | 375.4 / 394.4 (0.960) | 30.9 / 72.8 (0.586) |

**Not tested: a brain without a tumor, or a small or subtle tumor.** No such four-sequence case is available locally. The model is a segmenter trained on tumor patients, not a detector, and its false-positive behaviour on healthy brains is unknown.

## WebKit and narrow windows

Playwright WebKit (Safari's engine, not the Safari application), 1280×800 and 375×812: run, verification, planes and 3D surfaces worked with no sideways scrolling. One phone-size run logged `The provided value is non-finite`; a second did not, and the cause was not found. On narrow windows a loaded scan is now shown above the controls.

Firefox, the real Safari application and keyboard-only use were not tested.
