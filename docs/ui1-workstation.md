# UI1 — original MRI workstation

Work and saved date: 2026-12-22 (Asia/Dubai). Research and education only.

## What it does

A React 19 + TypeScript + NiiVue 0.69.0 workstation in `web/`, served by the existing loopback FastAPI app.

- Model choice from `GET /models`; one T1w input or four named tumor sequences; operator confirms the input contract.
- Axial, coronal, sagittal and 3D views with a shared crosshair, overlay opacity, per-label visibility, radiological toggle and sequence switching.
- Cursor readout in the scan file's own voxel grid, millimetres, intensity and structure name.
- Measurements table that doubles as the legend; a region name moves the crosshair onto a voxel of that region.
- Downloads: canonical mask, raw tumor mask, receipt JSON, measurement CSV.
- Reopening of completed runs (`GET /runs`).

## How a result is allowed on screen

The server still deletes uploaded scans after each run. The browser shows the files you selected, and only after:

1. each file's SHA-256 matches the receipt's input hash;
2. the downloaded mask matches the receipt's output hash;
3. the viewer's grid for the scan matches the grid the backend measured; and
4. voxel counts read from the loaded mask match the receipt, with no unaccounted labels.

A mismatch turns the overlay off. A mask the viewer cannot draw is reported as unchecked.

## Run

```bash
cd web && npm ci && npm run build && cd ..
uv run mri-lab serve --port 8765 --runs-dir .runs/api --tumor-runtime .runs/challenger-runtime
```

Open `http://127.0.0.1:8765/`. For frontend development run `npm run dev` in `web/` beside the server. Verified with Node 22.19.0.

## Verification

Real runs through the browser, against figures computed separately with nibabel:

| Check | Result |
|---|---|
| Anatomy run, CC0 T1w scan | All 17 label voxel counts equal to nibabel's |
| Cursor at voxels (104,128,128), (119,129,109), (133,69,109) | Thalamus, Hippocampus, Cerebral White Matter; intensity and mm equal to nibabel's |
| Tumor run, BraTS-SSA-00011, MPS, 17.7 s | WT 203,464, TC 59,076, ET 20,043 voxels, equal to nibabel's |
| Enhancing-tumor focus | Landed on voxel (111,114,113), label 4; t1c 3596 and t1n 3634 as in the files |
| Reopen with t1c and t2w swapped | Refused; nothing from the run shown |
| Reopen with correct files | Verified, both models |
| Views | All planes, axial, radiological on/off, label hiding; 375 px width has no sideways scroll |
| Server guards | Foreign `Host` rejected (400); cross-origin `POST` rejected (403) |

Automated, after a clean `npm ci`: TypeScript typecheck, 35 Vitest tests, production build. Python: 111 tests and 11 subtests with both real-model integration tests enabled. `npm audit`: 0 vulnerabilities.

Evidence: [anatomy screenshot](ui1/anatomy-run.jpg), [tumor screenshot](ui1/tumor-run.jpg), [anatomy receipt](ui1/anatomy-receipt.json), [tumor receipt](ui1/tumor-receipt.json). Scan renderings come from OpenNeuro ds008143 v1.0.0 (CC0) and the BraTS-Africa case documented in [the B5 guide](../research/brats-b5/README.md); [data attribution](../research/brats/UPSTREAM-TRAINING-DATA-ATTRIBUTION.txt). Screenshots are interface evidence, not accuracy evidence.

The anatomy scan is 10.07 MiB, over the browser tool's upload limit, so the browser test used a losslessly recompressed copy (identical decompressed bytes, different file hash) kept in `work/ui1-fixtures/`.

## Independent review

The diff was reviewed, then the fixes. First pass: a qform-only orientation error (NiiVue drops some valid qforms), a "Background" readout when no mask had loaded, a CSV check column that could disagree with the screen, hidden labels carrying between studies, and a warning that could vanish. Second pass: a black window for low-range scans, a qform rounding difference from nibabel, and a clearable WebGL error. All were fixed; the header and window fixes have regression tests.

## Limits

- Not tested: Safari and Firefox, the missing-WebGL2 message, keyboard-only use, scroll and drag navigation, saved download files, and a tumor or anatomy run that returns an error in the browser (422/500/503 handling is covered by unit and API tests).
- Oblique scans are drawn along their own voxel planes, so orientation letters are approximate; cursor millimetres remain exact.
- Label ids above 63 are refused by the viewer. Current models reach 17.
- NIfTI-2 files with differing qform and sform codes are not corrected.
- Hashing, counting and focus run on the browser's main thread.
- The production bundle is about 1.1 MB plus NiiVue's optional codec chunks.
