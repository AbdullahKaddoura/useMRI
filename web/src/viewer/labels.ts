import { mmFromVoxel, valueAt, type Vec3, type Volume } from './spatial'
import type { LabelStyle } from '../types'

/** Highest label id this viewer has been checked with. */
export const MAX_LABEL_ID = 127

/**
 * Above 63 entries NiiVue 0.69's linearly filtered colour texture bleeds entry 1 into the background
 * (its orient shader samples background at no less than 2/256 of the table width). Masks with higher
 * ids are therefore drawn from a copy shifted up by one, which leaves entry 1 clear.
 */
export const displayShift = (maxId: number) => (maxId > 63 ? 1 : 0)

export function shiftLabels<T extends Uint8Array | Int16Array | Uint16Array | Int32Array | Float32Array>(data: T, by: number): T {
  const copy = data.slice() as T
  for (let i = 0; i < copy.length; i++) if (copy[i] !== 0) copy[i] += by
  return copy
}

/** Voxel count per non-zero label. Throws unless every value is a non-negative integer. */
export function countLabels(mask: Volume): Record<number, number> {
  const raw = new Map<number, number>()
  const n = mask.dims[0] * mask.dims[1] * mask.dims[2]
  for (let i = 0; i < n; i++) raw.set(mask.data[i], (raw.get(mask.data[i]) ?? 0) + 1)
  const counts: Record<number, number> = {}
  for (const [stored, count] of raw) {
    const id = stored * mask.slope + mask.inter
    if (!Number.isInteger(id) || id < 0) throw new Error(`Mask holds a non-label value (${id}).`)
    if (id !== 0) counts[id] = count
  }
  return counts
}

/**
 * Intensity window from the non-zero voxels. Skull-stripped scans are mostly zero background, which
 * otherwise pulls the automatic window down until the brain washes out to white.
 */
export function displayWindow(scan: Volume): [number, number] {
  const n = scan.dims[0] * scan.dims[1] * scan.dims[2]
  const step = Math.max(1, Math.floor(n / 200_000)) | 1
  const values: number[] = []
  for (let i = 0; i < n; i += step) {
    const value = scan.data[i] * scan.slope + scan.inter
    if (value !== 0 && Number.isFinite(value)) values.push(value)
  }
  values.sort((a, b) => a - b)
  const at = (q: number) => values[Math.floor(q * (values.length - 1))] ?? 0
  const low = at(0.01)
  const high = at(0.995)
  return [low, high > low ? high : low + 1]
}

/** NiiVue label colormap: one entry per id 0..max; background, hidden and unnamed ids are clear. */
export function labelColormap(labels: LabelStyle[], hidden: number[], maxPresent: number) {
  const size = Math.max(1, maxPresent) + 1
  const zeros = () => new Array<number>(size).fill(0)
  const cm = { R: zeros(), G: zeros(), B: zeros(), A: zeros(), I: zeros().map((_, i) => i) }
  for (const { id, color } of labels) {
    if (id <= 0 || id >= size) continue // not in this mask
    const rgb = parseInt(color.slice(1), 16)
    cm.R[id] = rgb >> 16
    cm.G[id] = (rgb >> 8) & 255
    cm.B[id] = rgb & 255
    cm.A[id] = hidden.includes(id) ? 0 : 255
  }
  return cm
}

/**
 * The voxel carrying one of `ids` that is physically nearest the centroid of all such voxels,
 * or null if there is none. Returns file-grid indices.
 */
export function focusVoxel(mask: Volume, ids: number[]): Vec3 | null {
  const [nx, ny, nz] = mask.dims
  const wanted = new Set(ids.filter((id) => id !== 0))
  const each = (visit: (i: number, j: number, k: number) => void) => {
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) if (wanted.has(valueAt(mask, [i, j, k]))) visit(i, j, k)
  }
  const sum: Vec3 = [0, 0, 0]
  let n = 0
  each((i, j, k) => {
    sum[0] += i
    sum[1] += j
    sum[2] += k
    n++
  })
  if (!n) return null
  const centre = mmFromVoxel(mask.affine, [sum[0] / n, sum[1] / n, sum[2] / n])
  let best: Vec3 | null = null
  let bestDistance = Infinity
  each((i, j, k) => {
    const mm = mmFromVoxel(mask.affine, [i, j, k])
    const distance = (mm[0] - centre[0]) ** 2 + (mm[1] - centre[1]) ** 2 + (mm[2] - centre[2]) ** 2
    if (distance < bestDistance) {
      bestDistance = distance
      best = [i, j, k]
    }
  })
  return best
}
