import type { LabelStyle, ModelInfo, Receipt } from '../types'
import type { countStatus } from './integrity'

/** Red, green, blue: apart from each other and from the amber crosshair. */
const TUMOR_COLORS: Record<string, string> = { 1: '#e5484d', 2: '#3dbb6c', 4: '#4c8dff' }

export function labelStyles(model: ModelInfo): LabelStyle[] {
  return Object.entries(model.labels).map(([id, name]) => ({
    id: Number(id),
    name: readable(name),
    color: model.label_colors?.[id] ?? TUMOR_COLORS[id] ?? '#b0b0b0',
  }))
}

/** 'Cerebral-White-Matter' reads better as 'Cerebral White Matter'. */
export const readable = (name: string) =>
  name.replace(/^ctx-lh-/, 'Left cortex ').replace(/^ctx-rh-/, 'Right cortex ').replace('*', '').replaceAll(/[-_]/g, ' ')

export const isTumor = (model: ModelInfo) => !model.required_inputs.includes('scan')

export function unavailableReason(model: ModelInfo): string | null {
  if (model.available) return null
  if (isTumor(model)) return 'The tumor runtime is not configured. Start the server with --tumor-runtime.'
  const { required_engine_version: need, engine_version: found } = model as ModelInfo & {
    required_engine_version?: string
    engine_version?: string | null
  }
  return `BrainChop ${need ?? ''} is not installed on the server${found ? ` (found ${found})` : ''}.`
}

const cell = (value: unknown) => {
  const text = String(value)
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

/** `count_check` is the study-wide verdict, so a row can never read verified beside a mismatch. */
export function measurementsCsv(
  runId: string, receipt: Receipt, status: ReturnType<typeof countStatus> | 'failed',
): string {
  const rows = receipt.regions.map((r) => [
    runId, receipt.model.id, r.id, r.name, (r.labels ?? [r.id]).join('|'), r.voxel_count, r.volume_ml,
    status,
  ])
  const header = ['run_id', 'model_id', 'region_id', 'region_name', 'labels', 'voxel_count', 'volume_ml', 'count_check']
  return [header, ...rows].map((row) => row.map(cell).join(',') + '\n').join('')
}
