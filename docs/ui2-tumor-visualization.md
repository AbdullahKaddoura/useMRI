# UI2 — tumor visualization

Work and saved date: 2026-12-22 (Asia/Dubai). Builds on the [UI1 workstation](ui1-workstation.md). Frontend only; the API, models and receipts are unchanged. Research and education only.

## Scope

The scope is reference outlines, four sequences side by side, and a 3D cutaway and tumor-only view. True surface meshes were out of scope, so 3D remains NiiVue volume rendering.

## What it adds

| Feature | Behaviour |
|---|---|
| Reference annotation | Optional BraTS `seg` file for an evaluation case, read in the browser and never uploaded. Drawn over the filled prediction in magenta (necrotic core), orange (edema) and cyan (enhancing). |
| Sequences side by side | Three layout entries for tumor studies (axial, coronal, sagittal): t1n, t1c, t2w and t2f in a 2×2 grid with a shared crosshair and the same overlays. The cursor names the sequence its intensity came from. |
| 3D cut | Removes the scan from the left, right, front, back, top or bottom, with an adjustable amount. Overlays stay whole. |
| Tumor only | In the 3D render layout, hides the scan and draws the prediction alone. |

## Rules for the reference

- Accepted labels are 0, 1, 2 and 3, with 3 = enhancing, matching the project's [evaluator](../src/mri_lab/tumor_evaluation.py). It is shown as canonical label 4. A file holding 4 is refused, so the model's own canonical mask cannot be loaded as a reference by mistake.
- It must be on the scan's voxel grid and hold at least one labelled voxel.
- It is **not verified**: no receipt covers it, and it never changes the measurements or the verified status. All BraTS studies share one grid, so the app cannot tell that a reference belongs to another subject. Check the file name.
- Changing the model or any scan file clears it.
- Single-plane and side-by-side layouts draw true in-plane outlines. All planes has one layer for three planes, so it draws a shell at 60%: a slice through the top or bottom of a region looks filled.
- It is not drawn in 3D, where the shell hid the prediction. While it is shown, All planes omits the 3D tile.
- No Dice or other score is computed in the app.

## Verification

Browser, on BraTS-Africa subject 00011 (see the [B5 guide](../research/brats-b5/README.md)):

| Check | Result |
|---|---|
| Fresh run through the new build | WT 203,464, TC 59,076, ET 20,043 voxels, equal to the UI1 run |
| Reopened runs, tumor and anatomy | Verified; all counts match their receipts |
| Enhancing focus, then side by side | Voxel (111,114,113), t1c 3596 / t1n 3634, the values UI1 recorded |
| Click in one of four panels | All four crosshairs moved |
| 3D cuts | All six directions; scrolling over the view does not move a selected cut |
| Reference: correct file | Outlines on every slice layout |
| Reference: canonical prediction mask | Refused (holds label 4) |
| Reference: cropped grid | Refused |
| Model change after loading a reference | Reference cleared |
| Right-drag on 3D with a cut on | No errors; cut unchanged |
| Anatomy run | Cursor (104,128,128) reads Thalamus, as in UI1 |

Automated: TypeScript typecheck, 44 Vitest tests, production build.

Screenshots: [reference outlines](ui2/reference-outlines.jpg), [sequences side by side](ui2/sequences-side-by-side.jpg), [tumor only](ui2/tumor-only-3d.jpg). They are interface evidence, not accuracy evidence. [Data attribution](../research/brats/UPSTREAM-TRAINING-DATA-ATTRIBUTION.txt).

## Independent review

Review of the diff found no verification bypass or reference carry-over. Its four findings were fixed: reference caps filling slices, NiiVue mouse and key controls moving the cut behind the toolbar, a viewer start-up error outliving its layout, and focus and cursor failing when the first panel is empty. A second pass over those fixes found that the cut restore recursed until the stack overflowed during a right-drag; this was reproduced in the browser, fixed and rechecked in 3D render and All planes.

## Limits

- Not tested: Safari and Firefox, keyboard-only use, narrow windows with the four-panel grid, WebGL context loss or exhaustion, and a sequence that fails to load inside the grid.
- Zoom and pan are per panel in the side-by-side grid.
- While a cut is selected, scrolling over the 3D view does nothing.
- Four canvases hold four copies of the volumes on the GPU.
