# useMRI

A local workstation for looking at brain MRI. Upload a scan, run a segmentation model, and inspect the result in slices and 3D. Everything runs on your own machine.

> **Research and education only.** This is not a medical device and it cannot diagnose anything. A blank tumor result does not mean there is no disease.

![3D surfaces of brain regions](docs/ui3/mindsnap-surfaces.jpg)

## What it does

| Model | Input | Output |
|---|---|---|
| BrainChop MindMap Fast | One T1-weighted scan | 17 brain regions |
| BrainChop MindSnap | One T1-weighted scan | [103 brain regions](docs/ui3-anatomy.md) |
| nnU-Net BraTS2021 | Four co-registered, skull-stripped sequences | Whole tumor, tumor core, enhancing tumor |

It also measures region volumes, records a hash-verified receipt for every run, draws 3D surfaces and exports them as STL, and can outline a reference annotation for comparison. Accuracy of the anatomy regions has not been evaluated. DICOM is not supported; use NIfTI (`.nii` or `.nii.gz`).

![Tumor regions across slices and 3D](docs/ui1/tumor-run.jpg)

## Quick start

Requires Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and Node.js. Tested on Apple Silicon.

```bash
git clone https://github.com/AbdullahKaddoura/useMRI && cd useMRI
uv sync --locked --python 3.13
cd web && npm ci && npm run build && cd ..
uv run mri-lab serve --port 8765 --runs-dir .runs/api
```

Open `http://127.0.0.1:8765/`, pick a model, choose your scan and run it. For 3D, set Layout to **3D render** and tick **Surfaces**. The tumor model needs one extra step, [described below](#prepare-the-isolated-runtime). The server accepts only loopback `Host` names and same-origin posts.

## Run locally

Requires Python 3.12–3.13 and uv. Verified on Apple Silicon with Python 3.13, BrainChop 1.2.0 and Apple Metal.

```bash
uv sync --locked --extra dev --python 3.13
uv run mri-lab models
```

The anatomy models require a structural T1-weighted brain MRI in `.nii` or `.nii.gz` format with millimeter spatial units and a defined affine. Sequence and anatomy are supplied by the operator; the engine cannot establish them from an arbitrary NIfTI alone.

### Public example scan

```bash
mkdir -p .runs
curl -fL https://s3.amazonaws.com/openneuro.org/ds008143/sub-001/anat/sub-001_T1w.nii.gz \
  -o .runs/sample_T1w.nii.gz
uv run mri-lab run .runs/sample_T1w.nii.gz --sequence T1w --backend auto \
  --output .runs/demo-run
```

Use a new output directory for every run. Successful results contain `segmentation.nii.gz` and `receipt.json`. The receipt includes the actual model backend, version, model weight hash prefix supplied by the engine, scan and output SHA-256, input geometry and physical volume for each supported region. The example source is [OpenNeuro ds008143 v1.0.0](https://openneuro.org/datasets/ds008143/versions/1.0.0), CC0, DOI 10.18112/openneuro.ds008143.v1.0.0. See [example receipt](docs/example-run.json) from the verified CLI run.

### Local API

```bash
uv run mri-lab serve --port 8765 --runs-dir .runs/api
```

The server binds to `127.0.0.1`; open [local interactive API docs](http://127.0.0.1:8765/docs) after starting it. To submit the example scan:

```bash
curl -f -X POST http://127.0.0.1:8765/runs \
  -F 'sequence=T1w' -F 'backend=auto' \
  -F 'scan=@.runs/sample_T1w.nii.gz'
```

| Endpoint | Behavior |
|---|---|
| `GET /runs` | List completed runs, newest first |
| `GET /models` | Model registry, input requirements, label map, source, backend and local runtime readiness |
| `POST /runs` | Run one T1 anatomy NIfTI upload, return run ID and receipt |
| `POST /runs/tumor` | Run four preprocessed MRI sequence uploads, return run ID and receipt |
| `GET /runs/{run_id}` | Read a completed receipt |
| `GET /runs/{run_id}/segmentation` | Download the canonical NIfTI label volume |
| `GET /runs/{run_id}/raw-segmentation` | Download the original nnU-Net label map for a completed tumor run |

Inference is synchronous. The API serializes anatomy and tumor model execution within one server process and uses a unique directory for each request. Completed runs publish an auditable receipt. Uploaded volumes are staged temporarily and removed at the end of the request. Derived mask(s) and receipt remain in local storage until the operator removes them.

## Brain tumor segmentation

See the [implementation and CLI/HTTP verification](docs/b6-tumor-backend-integration.md). The tumor backend uses the exact pinned **MIC-DKFZ nnU-Net BraTS2021 fold_all** checkpoint and inference script used in the benchmark. Weights are CC BY-NC 4.0. Intended for noncommercial research and education. Read [model benchmark results](docs/b5-model-benchmark-results.md) and the [pinned model manifest](research/brats-b5/challenger/runtime/model-manifest.json) for performance, attribution and licensing.

### Prepare the isolated runtime

```bash
python3 research/brats-b5/prepare_challenger.py .runs/challenger-runtime
uv venv --python 3.13 .runs/challenger-runtime/.venv
uv pip install --python .runs/challenger-runtime/.venv/bin/python \
  -r .runs/challenger-runtime/runtime-lock.txt
uv run mri-lab models --tumor-runtime .runs/challenger-runtime
```

An existing verified runtime can be reused by passing its directory instead. The model registry reports whether required files and the executable are present; the runner verifies pinned artifact hashes, package versions and child receipts during execution. Inference requires an operator-declared co-registered, skull-stripped, 1 mm isotropic brain study with four **distinct** NIfTI files in original matching shape and affine. The explicit sequence names are `t1n` (native T1), `t1c` (contrast-enhanced T1), `t2w` (T2), and `t2f` (FLAIR). Geometry checks cannot establish acquisition identity, MRI sequence, or anatomical registration of arbitrary files. Raw DICOM, registration and skull stripping are separate future workflows.

### Tumor CLI

```bash
uv run mri-lab run-tumor --t1n /path/to/t1n.nii.gz --t1c /path/to/t1c.nii.gz \
  --t2w /path/to/t2w.nii.gz --t2f /path/to/t2f.nii.gz \
  --runtime .runs/challenger-runtime --backend mps --output .runs/tumor-demo
```

Use a new output directory for each run. The default `mps` backend uses explicit CPU fallback if needed; `cpu` is a separately declared execution option. The benchmark and verification runs used MPS. All four inputs are staged and hash-verified; an uncompressed `.nii` is deterministically gzip-compressed for the isolated runner. Output files are `segmentation.nii.gz` (canonical labels), `raw_segmentation.nii.gz` (original nnU-Net labels) and `receipt.json`. The receipt includes original and staged input hashes, geometry, selected checkpoint and runtime, actual output hashes, and nested volume measurements.

### Tumor HTTP API

```bash
uv run mri-lab serve --port 8765 --runs-dir .runs/api \
  --tumor-runtime .runs/challenger-runtime
```

```bash
curl -f -X POST http://127.0.0.1:8765/runs/tumor \
  -F 't1n=@/path/to/t1n.nii.gz' -F 't1c=@/path/to/t1c.nii.gz' \
  -F 't2w=@/path/to/t2w.nii.gz' -F 't2f=@/path/to/t2f.nii.gz' \
  -F 'backend=mps'
```

The request accepts exactly one file per sequence and optional backend. Reference annotations are reserved for evaluating completed outputs. Incomplete runtime configuration returns HTTP 503; invalid sequence fields or scan geometry return 422; execution failures return 500 with server-local diagnostics. Successful completion returns HTTP 201, a run ID and the persisted receipt. The existing completed-run and mask endpoints work for both model types. The raw-label endpoint supports tumor runs.

| Region | Canonical labels |
|---|---|
| WT (whole tumor) | 1, 2, 4 |
| TC (tumor core) | 1, 4 |
| ET (enhancing tumor) | 4 |

These are overlapping nested regions. Measures are based on voxel counts and physical affine volume; summing the three measurements would count overlapping anatomy multiple times. The original nnU-Net labels 0/1/2/3 are mapped to 0/2/1/4. The API verifies this transformation exactly and permits a well-formed all-background output, whose measured volumes are zero. A zero prediction does not establish absence of disease.

## Verify the engine

```bash
uv run pytest -q
MRI_LAB_TEST_SCAN="$PWD/.runs/sample_T1w.nii.gz" uv run pytest -q
```

Without the fixture environment variables, the real-data integration checks are skipped. The second command runs the anatomy HTTP integration with actual pretrained inference. Synthetic tests cover affine geometry and independently known voxel volumes. The tests also check label validity, invalid inputs, source mutation, and receipt/export behavior. The separate real tumor test can be enabled with `MRI_LAB_TEST_TUMOR_CASE_DIR` and `MRI_LAB_TEST_TUMOR_RUNTIME`. Optionally set `MRI_LAB_TEST_TUMOR_EXPECTED_DIR` to a saved case folder holding `prediction.nii.gz`. Frontend checks: `cd web && npm run typecheck && npm test && npm run build`. The current Starlette TestClient emits a dependency deprecation warning.

## Upstream libraries

- [BrainChop Core 1.2.0](https://github.com/neuroneural/brainchop-core/tree/v1.2.0), pretrained `mindmap-fast` segmentation with 17 foreground labels, MIT. [Pinned label names and colors](https://github.com/neuroneural/brainchop-core/blob/v1.2.0/src/models/model16chan18cls/colormap.json).
- [NiBabel](https://nipy.org/nibabel/), NIfTI loading and geometry.
- FastAPI and Uvicorn, local HTTP service.

The tumor research pipeline completed real inference and evaluation on three expert-reviewed MRI studies and a paired eight-case benchmark. See [tumor pilot results](docs/tumor-evaluation-results.md) and [reproduction instructions](research/brats/README.md). Both anatomy and tumor execution routes are available from the CLI, API and workstation. Reported volumes are model-derived research measurements. Clinical accuracy requires independently annotated evaluation data and substantially broader validation.

## Model benchmark update

The [paired benchmark](docs/b5-model-benchmark-results.md) compares MONAI and the official nnU-Net BraTS2021 checkpoint on eight additional annotated subjects. nnU-Net scored higher on all 24 paired regional Dice scores, with mean whole-tumor Dice 0.957, core 0.919 and enhancing region 0.796. Individual cases can be much worse than the mean: in one, more than half of the expert-marked enhancing tumor was missed. Further independent clinical and generalization validation remains pending.

## Documentation

- [Workstation](docs/ui1-workstation.md), [tumor visualization](docs/ui2-tumor-visualization.md), [3D surfaces](docs/ui3-surfaces.md) and [103-region anatomy](docs/ui3-anatomy.md)
- [Tumor backend](docs/b6-tumor-backend-integration.md), [model benchmark](docs/b5-model-benchmark-results.md) and [browser testing](docs/ui3-testing.md)

## License and attribution

The code in this repository is [MIT licensed](LICENSE). Models, data and libraries keep their own terms.

- **BrainChop Core** ([neuroneural/brainchop-core](https://github.com/neuroneural/brainchop-core)), MIT. MindSnap label names and colors come from it.
- **nnU-Net BraTS2021 weights** (MIC-DKFZ), CC BY-NC 4.0, **noncommercial use only**. Weights are downloaded by the setup script and are not part of this repository.
- **MONAI BraTS bundle** (baseline only), Apache-2.0. See [its license](research/brats/UPSTREAM-MONAI-LICENSE.txt) and [training data attribution](research/brats/UPSTREAM-TRAINING-DATA-ATTRIBUTION.txt).
- **BraTS-Africa** (Adewole et al. 2024, [TCIA](https://doi.org/10.7937/v8h6-8x67)), CC BY 4.0. Tumor screenshots and benchmark figures use this data.
- **OpenNeuro ds008143**, CC0. Anatomy examples use this data.
- **NiiVue**, BSD-2-Clause.
