# UI3a — 3D surfaces (2026-12-22)

The 3D render layout has a **Surfaces** toggle that draws smoothed meshes of each label in place of the voxels, and the measurements panel can save the shown labels as one STL file. Backend, masks and receipts are unchanged. Measurements stay voxel-based.

![Anatomy surfaces](ui3/anatomy-surfaces.jpg)

Public CC0 research scan (OpenNeuro ds008143, sub-001), not a patient record of anyone involved. Research and education only.

## How it works

`web/src/viewer/surface.ts` takes the exposed voxel faces of a label, then applies Taubin smoothing with each vertex held within half a voxel of where it started. `stl.ts` writes binary STL in millimetres (RAS+). Surfaces are offered only when the run is verified. No new dependency.

## Verification

- Frontend: 57 tests, typecheck and build pass.
- Meshes built from the saved masks, read back with NumPy and compared with the voxels:

| Run | STL volume | Voxel volume | Difference | Bounds beyond voxel centres |
|---|---|---|---|---|
| Tumor (BraTS-Africa 00011) | 203.55 mL | 203.46 mL | +0.04% | 0.59–0.66 mm |
| Anatomy (ds008143 sub-001) | 1188.73 mL | 1186.51 mL | +0.19% | 0.36–0.57 mm |

- Browser (built-in Chromium): both runs, hiding and showing labels, no console errors. A hide or show took 0.1–0.9 s on the anatomy run.
- Code review found that toggling labels would reprocess the volumes once per mesh. Fixed; no other defect reported.

## Limits

- The STL button's browser download was not exercised; the same mesh and STL functions were checked outside the browser.
- Voxels that touch only along an edge give non-manifold edges, which a 3D-printing tool may flag.
- Neighbouring labels are smoothed separately, so thin gaps can show between them.
- On oblique scans the surface view can sit slightly rotated against the voxel view.
- Safari and Firefox were not tested.
