/** Operator-supplied reference annotation, drawn as an outline so it never reads as the prediction. */
import { valueAt, type Volume } from './spatial'
import type { LabelStyle } from '../types'

/** Deliberately unlike the prediction's red, green and blue. Ids are the canonical ones. */
export const REFERENCE_STYLES: LabelStyle[] = [
  { id: 1, name: 'Necrotic core', color: '#ff66d9' },
  { id: 2, name: 'Edema', color: '#ff8a00' },
  { id: 4, name: 'Enhancing tumor', color: '#00e5ff' },
]

/**
 * BraTS 2023 reference labels (enhancing = 3, as the project's evaluator reads them) to canonical
 * ids, keeping only voxels with a face neighbour of another label. File order, like the input.
 * `across` is the file axis the slices are stacked along: its neighbours are ignored, which gives a
 * true outline on those slices. Without it the result is a shell, filled where a slice is a cap.
 */
export function referenceOutline(reference: Volume, across?: number): Uint8Array<ArrayBuffer> {
  const [nx, ny, nz] = reference.dims
  const labels = new Uint8Array(nx * ny * nz)
  let any = false
  for (let k = 0, at = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++, at++) {
        const value = valueAt(reference, [i, j, k])
        if (value === 0) continue
        if (value !== 1 && value !== 2 && value !== 3) {
          throw new Error(`a reference annotation holds only labels 0, 1, 2 and 3; this file holds ${value}.`)
        }
        labels[at] = value === 3 ? 4 : value
        any = true
      }
  if (!any) throw new Error('the reference annotation has no labelled voxels.')
  const outline = new Uint8Array(labels.length)
  const steps = [[1, nx], [nx, ny], [nx * ny, nz]].filter((_, axis) => axis !== across)
  for (let at = 0; at < labels.length; at++) {
    const own = labels[at]
    if (!own) continue
    const edge = steps.some(([stride, size]) => {
      const x = Math.floor(at / stride) % size
      return x === 0 || x === size - 1 || labels[at - stride] !== own || labels[at + stride] !== own
    })
    if (edge) outline[at] = own
  }
  return outline
}
