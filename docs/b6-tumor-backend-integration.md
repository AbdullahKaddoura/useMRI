# B6 — four-sequence tumor execution backend

Work date: 22 December 2026, Asia/Dubai. Saved: 22 December 2026, Asia/Dubai.

## Outcome

The B5-qualified official MIC-DKFZ nnU-Net BraTS2021 checkpoint is now integrated into useMRI's shared local execution API and CLI. BrainChop remains available for structural T1 anatomy segmentation. The tumor model is an isolated, pinned noncommercial research inference runtime, and supports the four explicitly identified MRI sequences. A real tumor run works end-to-end through both the local CLI and HTTP API.

The B6 runner invokes the exact B5 inference script and checkpoint rather than maintaining a separate neural implementation. The B5 script and runtime-lock hashes are recorded and checked before and after execution. Source NIfTIs are staged into an isolated run directory, with original and staged hashes recorded, and the subprocess receipt is checked against the pinned model, package versions, settings, device, input channel order and source/output hashes. Both output label volumes are independently checked against the MRI grid and against the canonical remapping. Completed runs publish a receipt and result files through the existing download flow.

## Backend interfaces

| Interface | Contract |
|---|---|
| `GET /models` | BrainChop and nnU-Net manifests, required sequence inputs, labels, backend options and runtime readiness |
| `POST /runs` | Existing single structural T1 anatomy workflow |
| `POST /runs/tumor` | Four multipart inputs `t1n`, `t1c`, `t2w`, `t2f`; optional backend `mps`/`cpu` (default `mps`) |
| `GET /runs/{run_id}` | Read the completed run receipt |
| `GET /runs/{run_id}/segmentation` | Retrieve the canonical label NIfTI |
| `GET /runs/{run_id}/raw-segmentation` | Retrieve the original nnU-Net label NIfTI for a completed tumor run |
| `mri-lab run-tumor` | Four explicit file paths, runtime directory, output directory and backend |
| `mri-lab serve --tumor-runtime` | Configure the verified isolated nnU-Net runtime for the loopback service |

The tumor input contract requires four distinct, finite, nonempty three-dimensional NIfTI volumes in a declared physical 1 mm orthogonal spatial grid, with matching shapes and affines. The operator supplies sequence identities and preprocessed co-registration/skull-stripping. The service rejects identical input contents even if differently gzip-compressed, malformed shape or physical units, and data that cannot be represented as finite nonempty float32 input. The input contract cannot validate actual acquisition sequence metadata or image registration from arbitrary NIfTI bytes. The API disallows additional reference/annotation uploads. Inference is synchronous and both model types share one in-process inference lock. The local server binds only to loopback. Missing runtime configuration is reported as HTTP 503, invalid inputs as 422, execution failure as 500. The API removes staging inputs and cleans failed output directories.

Anatomy output and measurement semantics remain compatible with B3. The tumor child output's raw labels 0/1/2/3 map to canonical 0/2/1/4, and the exact mapping is verified voxel by voxel. Tumor regions are derived as nested WT (1,2,4), TC (1,4), ET (4). Each region's volume is calculated using the original spatial affine determinant. An all-background output is valid and produces zero measured volumes. Clinical interpretation requires independently validated evidence.

## Verified actual runs

The real fixture tests use publicly available, processed, de-identified BraTS-Africa MRI studies from the frozen B5 cohort, with only the four MRI sequences provided to the API or CLI. The annotated masks were used separately afterward for verification. The retained B5 predictions serve as a voxel-level regression reference.

| Execution seam | Case | Model inference | Verification |
|---|---|---:|---|
| Actual CLI | 00011 | 17.31 s | Successful exit; stdout and persisted receipt matched; both mask hashes verified and raw/canonical arrays were identical to B5; reference-based metrics exactly matched B5. |
| Actual loopback HTTP | 00015 | 17.17 s | HTTP 201; two ready models listed; readback receipt and both downloaded label volumes matched their hashes and saved files; raw/canonical arrays identical to B5; reference-based metrics exactly matched B5. |
| Automated API integration with real model | 00010 | Verified in the full suite | Actual multipart submission to the app, receipt and both mask downloads checked, raw-to-canonical map validated, canonical array and reference scores matched the B5 result. |

The HTTP study 00015 produced WT 375.405 mL, TC 171.997 mL and ET 30.921 mL. These are model-derived overlapping region estimates from a public annotated research subject. The output tests assess preservation of the B5 model behavior through the new interface; they are not a new independent accuracy cohort.

Artifacts:

- [CLI run receipt](b6/cli-receipt.json) and [verification record](b6/cli-verification.json)
- [Live HTTP run receipt](b6/http-receipt.json) and [verification record](b6/http-verification.json)
- [B5 benchmark report](b5-model-benchmark-results.md)
- [Model and input reproduction guide](../research/brats-b5/README.md)

Raw scan data, output masks and runtime remain local in `work/brats-b5`, `work/b6-cli-verified`, and `work/b6-http-verified`. These directories and checkpoint weights are excluded from Git.

## Engineering validation

Cross-review found two concrete input boundary gaps involving duplicate data in mixed compression formats and float32 overflow. Both were fixed and regression-tested. Tests cover actual model execution, raw-to-canonical mapping, nested physical volumes, unknown/corrupt/invalid inputs, missing channels, duplicate uploads, wrong geometry, changing inputs, runtime and receipt hash mismatches, model availability, failure cleanup, and CLI/API compatibility. The final full suite ran both real-model fixture integrations and passed **89 tests and 11 subtests** in 24.97 seconds. The existing Starlette TestClient deprecation warning remains. See [README usage and test commands](../README.md).
