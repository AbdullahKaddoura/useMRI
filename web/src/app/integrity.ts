/** Nothing from a run is shown until the files on screen hash to what its receipt recorded. */
import type { Measurement, Receipt, Sequence } from '../types'

export class IntegrityError extends Error {}

export async function sha256Hex(blob: Blob): Promise<string> {
  if (!globalThis.crypto?.subtle) {
    throw new IntegrityError('This browser cannot compute SHA-256 here. Open the workstation on 127.0.0.1 or localhost.')
  }
  const digest = await crypto.subtle.digest('SHA-256', await blob.arrayBuffer())
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('')
}

export interface Verified {
  runId: string
  receipt: Receipt
  /** The downloaded canonical mask, hash-checked against the receipt. */
  mask: File
}

export async function verifyRun(request: {
  runId: string
  receipt: Receipt
  modelId: string
  inputKeys: string[]
  files: Record<string, File | undefined>
  fetchMask: () => Promise<Blob>
}): Promise<Verified> {
  const { runId, receipt, modelId, inputKeys, files, fetchMask } = request
  if (receipt.model.id !== modelId) {
    throw new IntegrityError(`This run was made with a different model (${receipt.model.id}).`)
  }
  const wrong: string[] = []
  for (const key of inputKeys) {
    const expected = key === 'scan' ? receipt.input.sha256 : receipt.input.sequences?.[key as Sequence]?.sha256
    const file = files[key]
    if (!file || !expected || (await sha256Hex(file)) !== expected) wrong.push(key)
  }
  if (!inputKeys.length || wrong.length) {
    throw new IntegrityError(
      `The selected ${wrong.join(', ')} ${wrong.length > 1 ? 'files do' : 'file does'} not match the input hash in this run's receipt. Nothing from the run is shown.`,
    )
  }
  const blob = await fetchMask()
  if ((await sha256Hex(blob)) !== receipt.output.sha256) {
    throw new IntegrityError("The downloaded mask does not match the output hash in this run's receipt. Nothing from the run is shown.")
  }
  return { runId, receipt, mask: new File([blob], 'segmentation.nii.gz', { type: 'application/gzip' }) }
}

export interface CountCheck {
  /** Voxels the viewer read for this region; null until it has reported. */
  seen: number | null
  ok: boolean
}

const labelsOf = (region: Measurement) => region.labels ?? [Number(region.id)]

/** One check per receipt region. Tumor regions are nested, so each sums its own labels. */
export function checkCounts(regions: Measurement[], counts: Record<number, number> | null): CountCheck[] {
  return regions.map((region) => {
    const seen = counts && labelsOf(region).reduce((sum, label) => sum + (counts[label] ?? 0), 0)
    return { seen, ok: seen === region.voxel_count }
  })
}

export function countStatus(regions: Measurement[], counts: Record<number, number> | null) {
  if (!counts) return 'pending'
  const known = new Set([0, ...regions.flatMap(labelsOf)])
  const stray = Object.entries(counts).some(([label, n]) => n > 0 && !known.has(Number(label)))
  return !stray && checkCounts(regions, counts).every((c) => c.ok) ? 'verified' : 'mismatch'
}
