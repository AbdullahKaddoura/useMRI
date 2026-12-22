/** Shared contracts between the app shell (src/app) and the viewer (src/viewer). */

export type Sequence = 't1n' | 't1c' | 't2w' | 't2f'

export interface ModelInfo {
  id: string
  name: string
  region: string
  sequence?: string
  required_inputs: string[]
  input_names: Record<string, string>
  backends?: string[]
  available: boolean
  labels: Record<string, string>
  label_colors?: Record<string, string>
  regions?: Record<string, number[]>
  license: string
  source: string
}

export interface Measurement {
  /** Anatomy: integer label id. Tumor: 'WT' | 'TC' | 'ET'. */
  id: number | string
  name: string
  /** Tumor only: canonical labels that make up this (nested) region. */
  labels?: number[]
  voxel_count: number
  volume_ml: number
}

export interface Grid {
  sha256: string
  shape: number[]
  affine: number[][]
  voxel_volume_mm3: number
  orientation: string
  unit: string
}

export interface Receipt {
  completed_at: string
  application_version: string
  /** Anatomy runs carry Grid fields directly; tumor runs carry `sequences`. */
  input: Partial<Grid> & { sequence?: string; sequences?: Record<Sequence, Grid> }
  model: ModelInfo
  execution: Record<string, unknown>
  output: { file: string; sha256: string; raw_file?: string; raw_sha256?: string }
  regions: Measurement[]
  intended_use?: string
}

export interface RunResult {
  run_id: string
  receipt: Receipt
}

/** One row of GET /runs, newest first. */
export interface RunSummary {
  run_id: string
  completed_at: string
  model_id: string
}

export interface LabelStyle {
  id: number
  name: string
  /** CSS hex, e.g. '#cd3e4e'. */
  color: string
}

export type ViewLayout =
  | 'multi' | 'axial' | 'coronal' | 'sagittal' | 'render'
  | 'compare-axial' | 'compare-coronal' | 'compare-sagittal'

export type CutFrom = 'off' | 'left' | 'right' | 'anterior' | 'posterior' | 'superior' | 'inferior'

export interface Cursor {
  /** Zero-based indices into the scan file's own voxel grid (what nibabel indexes). */
  voxel: [number, number, number]
  /** Physical position from the scan affine, millimetres (RAS+). */
  mm: [number, number, number]
  /** Scaled intensity of the displayed scan at this voxel. */
  intensity: number
  /** Segmentation label at this voxel; 0 = background or no mask. */
  label: number
  /** Which of `volumes` the intensity was read from. */
  source: string
}

export interface ViewerProps {
  /** Scans for one study, all on one grid. `id` is 'scan' or a Sequence. */
  volumes: { id: string; name: string; file: File }[]
  /** Which of `volumes` is displayed underneath the overlay. */
  activeVolumeId: string
  /** Canonical label map (.nii.gz), already hash-verified by the app. */
  mask: File | null
  /** Grid the backend measured (from the receipt). A scan on any other grid gets no mask. */
  grid: { shape: number[]; affine: number[][] } | null
  labels: LabelStyle[]
  hiddenLabels: number[]
  /** Overlay opacity 0..1. */
  opacity: number
  layout: ViewLayout
  radiological: boolean
  /** Reference annotation file to outline. It never leaves the browser. */
  reference: File | null
  /** 3D view: cut the scan away from one side, leaving the overlays whole. */
  cut: { from: CutFrom; depth: number }
  /** 3D render layout only: hide the scan and draw the overlays alone. */
  tumorOnly: boolean
  /** 3D render layout only: draw smoothed label surfaces in place of the voxels. */
  surfaces: boolean
  /** Null once the outline is on screen or cleared; otherwise why it was refused. */
  onReference: (error: string | null) => void
  /** Move the crosshair to a voxel carrying one of these labels. New `nonce` = new request. */
  focus: { labels: number[]; nonce: number } | null
  onCursor: (cursor: Cursor | null) => void
  /**
   * Per-label voxel counts read from the mask actually loaded in the viewer. Null with `rejected`
   * false when a load starts; null with `rejected` true when the mask cannot be shown.
   */
  onMaskStats: (counts: Record<number, number> | null, rejected: boolean) => void
  onError: (message: string) => void
}
