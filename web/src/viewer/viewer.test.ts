import { displayShift, shiftLabels } from './labels'
// @ts-ignore -- tests run in node; the app has no @types/node
import { existsSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { countLabels, displayWindow, focusVoxel, labelColormap } from './labels'
import { loadImage } from './load'
import {
  cursorAt,
  fileFromRas,
  fracFromRas,
  mmFromVoxel,
  nibabelAffine,
  rasDims,
  rasFromFile,
  rasFromFrac,
  valueAt,
  type Vec3,
  type Volume,
} from './spatial'

// File i runs superior (3 mm), file j runs LEFT (0.5 mm), file k runs POSTERIOR (2 mm).
const AFFINE = [
  [0, -0.5, 0, 10],
  [0, 0, -2, 20],
  [3, 0, 0, -30],
  [0, 0, 0, 1],
]
const DIMS: Vec3 = [4, 5, 6]
const stored = (i: number, j: number, k: number) => i + 10 * j + 100 * k

/** A NIfTI-1 int16 file written by hand, so the expectations do not come from NiiVue. */
function nifti(affine = AFFINE, { qform = 0, sform = 1, slope = 2, inter = 1 } = {}): Uint8Array<ArrayBuffer> {
  const [nx, ny, nz] = DIMS
  const bytes = new Uint8Array(352 + nx * ny * nz * 2)
  const view = new DataView(bytes.buffer)
  view.setInt32(0, 348, true)
  ;[3, nx, ny, nz, 1, 1, 1, 1].forEach((d, i) => view.setInt16(40 + 2 * i, d, true))
  view.setInt16(70, 4, true)
  view.setInt16(72, 16, true)
  ;[1, 3, 0.5, 2].forEach((d, i) => view.setFloat32(76 + 4 * i, d, true))
  view.setFloat32(108, 352, true)
  view.setFloat32(112, slope, true)
  view.setFloat32(116, inter, true)
  view.setInt16(252, qform, true)
  view.setInt16(254, sform, true)
  affine.slice(0, 3).forEach((row, r) => row.forEach((x, c) => view.setFloat32(280 + 16 * r + 4 * c, x, true)))
  bytes.set([0x6e, 0x2b, 0x31, 0], 344)
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) view.setInt16(352 + 2 * (i + nx * (j + ny * k)), stored(i, j, k), true)
  return bytes
}

const synthetic = () => loadImage(new File([nifti()], 'synthetic.nii'))

describe('mapping against NiiVue’s own loader (flipped, permuted, anisotropic)', () => {
  it('reorders to RAS exactly as fileFromRas says, and mm comes from the file affine', async () => {
    const { image, volume } = await synthetic()
    // RAS axes are file j (flipped), file k (flipped), file i.
    expect(volume.perm.map(Math.abs)).toEqual([2, 3, 1])
    expect(volume.perm.map(Math.sign)).toEqual([-1, -1, 1])
    expect(rasDims(volume)).toEqual([5, 6, 4])
    const reordered = image.img2RAS()
    for (let z = 0; z < 4; z++)
      for (let y = 0; y < 6; y++)
        for (let x = 0; x < 5; x++) {
          const file: Vec3 = [z, 4 - x, 5 - y]
          expect(fileFromRas(volume, [x, y, z])).toEqual(file)
          expect(rasFromFile(volume, file)).toEqual([x, y, z])
          expect(reordered[x + 5 * (y + 6 * z)]).toBe(stored(...file))
          // NiiVue's RAS matrix (what it draws with) and the file affine agree on the position.
          const m = image.matRAS!
          const viaNiivue = [0, 1, 2].map((r) => m[4 * r] * x + m[4 * r + 1] * y + m[4 * r + 2] * z + m[4 * r + 3])
          expect(mmFromVoxel(volume.affine, file)).toEqual(viaNiivue)
        }
  })

  it('reports file indices, mm and scaled intensity for a crosshair position', async () => {
    const { volume } = await synthetic()
    // RAS voxel (1, 2, 3) is file voxel (i=3, j=3, k=3).
    const cursor = cursorAt(volume, null, [1.5 / 5, 2.5 / 6, 3.5 / 4])
    expect(cursor.voxel).toEqual([3, 3, 3])
    expect(cursor.mm).toEqual([8.5, 14, -21])
    expect(cursor.intensity).toBe(2 * 333 + 1)
    expect(cursor.label).toBe(0)
  })

  it('round-trips every voxel centre through a float32 crosshair, and clamps the edges', () => {
    const v = { dims: [240, 155, 7] as Vec3, perm: [-1, 3, -2] }
    const dims = rasDims(v)
    for (let n = 0; n < 240; n++) {
      const ras = dims.map((d) => n % d) as Vec3
      expect(rasFromFrac(v, new Float32Array(fracFromRas(v, ras)))).toEqual(ras)
    }
    expect(dims).toEqual([240, 7, 155])
    expect(rasFromFrac(v, [1, -0.1, 0.5])).toEqual([239, 0, 77])
  })

  it('uses the sform when nibabel would and NiiVue would not', async () => {
    const bytes = nifti(AFFINE, { qform: 2, sform: 1 })
    expect(nibabelAffine(bytes)).toEqual(AFFINE)
    const zipped = await new Response(new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'))).blob()
    for (const file of [new File([bytes], 'a.nii'), new File([zipped], 'a.nii.gz')]) {
      expect((await loadImage(file)).volume.affine).toEqual(AFFINE)
    }
  })

  // float32 rounding pushes b*b+c*c+d*d just over 1; NiiVue then drops the qform. Values from nibabel.
  it('reads a qform-only pitched LPS scan as nibabel does', async () => {
    const bytes = nifti(AFFINE, { qform: 1, sform: 0 })
    const view = new DataView(bytes.buffer)
    ;[0, 0.01308959536254406, 0.9999143481254578].forEach((x, i) => view.setFloat32(256 + 4 * i, x, true))
    ;[90, 100, -60].forEach((x, i) => view.setFloat32(268 + 4 * i, x, true))
    ;[1, 1, 1, 1].forEach((x, i) => view.setFloat32(76 + 4 * i, x, true))
    const expected = [
      [-1, 0, 0, 90],
      [0, -0.99965733, 0.02617695, 100],
      [0, 0.02617695, 0.99965733, -60],
    ]
    const { volume } = await loadImage(new File([bytes], 'q.nii'))
    expected.forEach((row, r) => row.forEach((x, c) => expect(volume.affine[r][c]).toBeCloseTo(x, 5)))
  })

  // nibabel snaps a near-zero quaternion scalar to exactly 0 (a 180 degree turn).
  it('matches nibabel when rounding leaves the quaternion just under unit length', () => {
    const bytes = nifti(AFFINE, { qform: 1, sform: 0 })
    const view = new DataView(bytes.buffer)
    ;[0, 0, Math.fround(1 - 2 ** -24)].forEach((x, i) => view.setFloat32(256 + 4 * i, x, true))
    ;[1, 1, 1, 1].forEach((x, i) => view.setFloat32(76 + 4 * i, x, true))
    const affine = nibabelAffine(bytes)!
    expect(affine[0][1]).toBe(0)
    expect(affine[1][0]).toBe(0)
  })

  it('refuses a scan with no spatial transform', () => {
    expect(() => nibabelAffine(nifti(AFFINE, { qform: 0, sform: 0 }))).toThrow(/spatial transform/)
  })
})

describe('displayWindow', () => {
  it('ignores the zero background of a skull-stripped scan', () => {
    const data = new Float32Array(1000)
    for (let i = 0; i < 100; i++) data[i] = 1000 + i
    const volume = { dims: [10, 10, 10] as Vec3, perm: [1, 2, 3], affine: AFFINE, data, slope: 1, inter: 0 }
    const [low, high] = displayWindow(volume)
    expect(low).toBeGreaterThanOrEqual(1000)
    expect(low).toBeLessThanOrEqual(1001)
    expect(high).toBeGreaterThanOrEqual(1098)
    expect(high).toBeLessThanOrEqual(1099)
  })

  it('keeps the window tight for a scan normalised to a small range', () => {
    const data = Float32Array.from({ length: 1000 }, (_, i) => (i % 100) / 10_000)
    const [low, high] = displayWindow({ dims: [10, 10, 10], perm: [1, 2, 3], affine: AFFINE, data, slope: 1, inter: 0 })
    expect(low).toBeGreaterThan(0)
    expect(high).toBeLessThan(0.01)
  })
})

function mask(dims: Vec3, set: [Vec3, number][], affine = AFFINE): Volume {
  const data = new Uint8Array(dims[0] * dims[1] * dims[2])
  for (const [[i, j, k], value] of set) data[i + dims[0] * (j + dims[1] * k)] = value
  return { dims, perm: [1, 2, 3], affine, data, slope: 1, inter: 0 }
}

describe('labels', () => {
  it('counts non-zero labels and rejects non-categorical values', () => {
    const m = mask([3, 3, 3], [[[0, 0, 0], 1], [[1, 0, 0], 1], [[2, 2, 2], 4]])
    expect(countLabels(m)).toEqual({ 1: 2, 4: 1 })
    expect(() => countLabels({ ...m, slope: 0.5 })).toThrow()
  })

  it('focuses a labelled voxel nearest the centroid in millimetres', () => {
    // Two clumps of a ring: the centroid (index 4,4,0) is empty. Axis j is 0.5 mm, axis i is 3 mm,
    // so the voxel 4 steps along j (2 mm) beats the one 2 steps along i (6 mm).
    const m = mask([9, 9, 1], [[[4, 0, 0], 2], [[4, 8, 0], 2], [[2, 4, 0], 2], [[6, 4, 0], 2], [[4, 4, 0], 1]])
    const voxel = focusVoxel(m, [2])!
    expect(voxel).toEqual([4, 0, 0])
    expect(valueAt(m, voxel)).toBe(2)
    expect(focusVoxel(m, [3])).toBeNull()
  })

  it('builds a dense colour table with background, hidden and unnamed ids clear', () => {
    const labels = [
      { id: 1, name: 'a', color: '#cd3e4e' },
      { id: 3, name: 'b', color: '#000102' },
      { id: 99, name: 'absent from the mask', color: '#ffffff' },
    ]
    const cm = labelColormap(labels, [3], 4)
    expect(cm.I).toEqual([0, 1, 2, 3, 4])
    expect([cm.R[1], cm.G[1], cm.B[1]]).toEqual([0xcd, 0x3e, 0x4e])
    expect(cm.A).toEqual([0, 255, 0, 0, 0])
  })
})

// Local research scans, never committed. Expected values were read with nibabel.
const WORK = new URL('../../../../../work/', import.meta.url)
const BRATS = new URL('brats-b5/inputs/BraTS-SSA-00011-000/BraTS-SSA-00011-000-', WORK)
const T1 = new URL('mri-spike/sample_T1w.nii.gz', WORK)
const open = (url: URL) => loadImage(new File([readFileSync(url)], url.pathname.split('/').pop()!))

describe.skipIf(!existsSync(T1))('real scans agree with nibabel', () => {
  it('BraTS intensity, position and label counts', { timeout: 60_000 }, async () => {
    const { volume } = await open(new URL(`${BRATS}t1c.nii.gz`))
    const at = (v: Vec3) => cursorAt(volume, null, fracFromRas(volume, rasFromFile(volume, v)))
    expect(at([60, 90, 70])).toMatchObject({ voxel: [60, 90, 70], mm: [60, 329, 70], intensity: 3291 })
    expect(at([100, 50, 80])).toMatchObject({ mm: [100, 289, 80], intensity: 4067 })
    const seg = (await open(new URL(`${BRATS}seg.nii.gz`))).volume
    expect(countLabels(seg)).toEqual({ 1: 28807, 2: 150381, 3: 28357 })
  })

  it('oblique T1 position, intensity and anatomy counts', { timeout: 60_000 }, async () => {
    const { volume } = await open(T1)
    const cursor = cursorAt(volume, null, fracFromRas(volume, rasFromFile(volume, [60, 90, 70])))
    expect(cursor.voxel).toEqual([60, 90, 70])
    ;[-42.637027566, -23.995185927, -61.270345658].forEach((x, i) => expect(cursor.mm[i]).toBeCloseTo(x, 4))
    expect(cursor.intensity).toBeCloseTo(147.005997911, 4)
    const counts = countLabels((await open(new URL('mri-spike/labels.nii.gz', WORK))).volume)
    expect(counts).toMatchObject({ 1: 465857, 3: 8979, 14: 8548, 17: 9018 })
    expect(Object.keys(counts)).toHaveLength(17)
  })
})

describe('shiftLabels', () => {
  it('moves every label up and leaves background and the original alone', () => {
    const data = new Uint8Array([0, 1, 103])
    expect([...shiftLabels(data, displayShift(103))]).toEqual([0, 2, 104])
    expect([...data]).toEqual([0, 1, 103])
    expect(displayShift(63)).toBe(0)
  })
})
