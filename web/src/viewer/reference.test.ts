import { describe, expect, it } from 'vitest'
import { referenceOutline } from './reference'
import type { Volume } from './spatial'

const N = 5
function volume(fill: (i: number, j: number, k: number) => number, extra: Partial<Volume> = {}): Volume {
  const data = new Uint8Array(N * N * N)
  for (let k = 0; k < N; k++) for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) data[i + N * (j + N * k)] = fill(i, j, k)
  return { dims: [N, N, N], perm: [1, 2, 3], affine: [], data, slope: 1, inter: 0, ...extra }
}
const at = (data: Uint8Array, i: number, j: number, k: number) => data[i + N * (j + N * k)]
const cube = (label: number) => (i: number, j: number, k: number) => ([i, j, k].every((x) => x >= 1 && x <= 3) ? label : 0)

describe('referenceOutline', () => {
  it('keeps only the boundary of a region and renumbers BraTS enhancing 3 to canonical 4', () => {
    const out = referenceOutline(volume(cube(3)))
    expect(at(out, 2, 2, 2)).toBe(0) // interior
    expect(at(out, 1, 2, 2)).toBe(4) // face
    expect(at(out, 0, 2, 2)).toBe(0) // background stays clear
    expect(out.filter((v) => v === 4)).toHaveLength(26)
  })

  it('outlines where two labels meet and treats the grid edge as a boundary', () => {
    const out = referenceOutline(volume((i) => (i < 2 ? 1 : 2)))
    expect(at(out, 1, 2, 2)).toBe(1)
    expect(at(out, 2, 2, 2)).toBe(2)
    expect(at(out, 3, 2, 2)).toBe(0)
    expect(at(out, 4, 2, 2)).toBe(2)
  })

  it('outlines within one plane, so the cap of a region is a ring and not a fill', () => {
    const slab = volume(cube(1))
    // Slices along file axis 2: k=1 is the cube's cap, so its centre is inside the in-plane outline.
    expect(at(referenceOutline(slab), 2, 2, 1)).toBe(1)
    const inPlane = referenceOutline(slab, 2)
    expect(at(inPlane, 2, 2, 1)).toBe(0)
    expect(at(inPlane, 1, 2, 1)).toBe(1)
  })

  it('applies the header scaling before reading labels', () => {
    const out = referenceOutline(volume(cube(1), { slope: 2, inter: 0 }))
    expect(at(out, 1, 1, 1)).toBe(2)
  })

  it.each([4, 7])('refuses label %i, so a prediction mask cannot pose as the reference', (label) => {
    expect(() => referenceOutline(volume(cube(label)))).toThrow(/0, 1, 2 and 3/)
  })

  it('refuses an empty annotation', () => {
    expect(() => referenceOutline(volume(() => 0))).toThrow(/no labelled voxels/)
  })
})
