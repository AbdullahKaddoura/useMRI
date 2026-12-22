# UI3b — Finer brain anatomy (2026-12-22)

**BrainChop MindSnap** is a second anatomy model with 103 brain labels: 34 cortex regions per side, subcortical structures, ventricles, CSF, brain stem, cerebellum and five corpus callosum parts. It ships inside the already-installed BrainChop 1.2.0 (MIT), takes the same T1-weighted input as MindMap Fast and needs no download. MindMap Fast (17 labels) is unchanged and stays the default.

![103 regions as surfaces](ui3/mindsnap-surfaces.jpg)

Public CC0 research scan (OpenNeuro ds008143, sub-001). Research and education only.

Select it in the workstation, or use `--model brainchop-mindsnap` on the CLI, or the `model_id` form field on `POST /runs`.

Label names and colours come from the upstream v1.2.0 `colormap.json`, which the installed wheel omits; they are copied into `src/mri_lab/mindsnap_labels.py`.

## Viewer changes

- NiiVue 0.69 bleeds one colour into the background above 63 labels. Masks with more are now drawn from a copy shifted up by one; counts, cursor, surfaces and downloads use the real ids.
- A search box appears when there are more than 20 structures.

## Verification

- 116 Python tests and 11 subtests pass, including the real anatomy and tumor model tests. 58 frontend tests, typecheck and build pass.
- Two real Metal runs gave identical label arrays with all 103 labels. Left/right and corpus callosum front/back positions match the affine.
- Browser: verified run with 103 rows, clean background, "Left Hippocampus" focus landed on a voxel that NiBabel reads as `Left-Hippocampus`, search, and surfaces (about 1 s to build).

## Limits

- **Anatomical accuracy has not been evaluated.** There is no reference annotation for this scan, and cortex region boundaries have not been checked.
- CPU backend not exercised. BrainChop's default turbo mode is approximate.
- More labels add no image detail beyond the original scan.
