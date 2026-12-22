import { describe, expect, it } from 'vitest'
import { toBinaryStl } from './stl'
import { buildSurface, buildSurfaces, type Surface } from './surface'

type V = [number, number, number]
const DIMS: V = [7, 6, 5]

// Asymmetric L with a bump, touching the volume edge at i = 0; two labels.
const VOXELS: [V, number][] = [
  [[0, 1, 1], 1], [[1, 1, 1], 1], [[2, 1, 1], 1], [[3, 1, 1], 1],
  [[0, 2, 1], 2], [[0, 3, 1], 2], [[0, 1, 2], 2],
]
const at = ([i, j, k]: V) => i + DIMS[0] * (j + DIMS[1] * k)
const MASK = new Uint8Array(DIMS[0] * DIMS[1] * DIMS[2])
for (const [v, label] of VOXELS) MASK[at(v)] = label
MASK[at([6, 5, 4])] = 9 // never selected below
const BOTH = new Set([1, 2])

const AFFINES: Record<string, number[][]> = {
  anisotropic: [[0.5, 0, 0, -10], [0, 1.5, 0, 20], [0, 0, 3, 5], [0, 0, 0, 1]],
  flipped: [[-1, 0, 0, 90], [0, 0, 1.2, -100], [0, 1, 0, -70], [0, 0, 0, 1]],
  oblique: [[0.9, -0.3, 0.2, -40], [0.35, 1.1, -0.1, 12], [-0.15, 0.2, 2, 33], [0, 0, 0, 1]],
}

const det = (m: number[][]) =>
  m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
  m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
  m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])

/** mm back to voxel coordinates (Cramer's rule). */
function toVoxel(m: number[][], p: number[]): V {
  const d = p.map((x, r) => x - m[r][3])
  return [0, 1, 2].map((c) => det(m.map((row, r) => row.map((x, i) => (i === c ? d[r] : x)))) / det(m)) as V
}

const vertex = (s: Surface, i: number) => Array.from(s.positions.subarray(i * 3, i * 3 + 3))

function expectClosed(s: Surface) {
  const edges = new Map<string, number>()
  for (let t = 0; t < s.indices.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const [a, b] = [s.indices[t + e], s.indices[t + ((e + 1) % 3)]]
      const key = a < b ? `${a},${b}` : `${b},${a}`
      edges.set(key, (edges.get(key) ?? 0) + (a < b ? 1 : -1))
    }
  expect([...edges.values()].every((balance) => balance === 0)).toBe(true)
}

describe.each(Object.entries(AFFINES))('%s affine', (_, affine) => {
  const raw = buildSurface(MASK, DIMS, affine, BOTH, 0)

  it('has the exact voxel volume and is closed', () => {
    expect(raw.voxelCount).toBe(VOXELS.length)
    expect(raw.volumeMm3 / (VOXELS.length * Math.abs(det(affine)))).toBeCloseTo(1, 5)
    expectClosed(raw)
    expectClosed(buildSurface(MASK, DIMS, affine, BOTH))
  })

  it('puts every triangle on the region boundary with its normal pointing out', () => {
    const selected = (p: number[]) => {
      const v = toVoxel(affine, p).map(Math.round)
      return VOXELS.some(([w]) => w.every((x, a) => x === v[a]))
    }
    // 7 voxels with 6 shared faces leave 30 exposed quads.
    expect(raw.indices.length / 3).toBe(60)
    for (let t = 0; t < raw.indices.length; t += 3) {
      const [a, b, c] = [0, 1, 2].map((e) => vertex(raw, raw.indices[t + e]))
      for (const p of [a, b, c])
        for (const x of toVoxel(affine, p)) expect(Math.abs(x - Math.floor(x) - 0.5)).toBeLessThan(1e-4)
      const u = b.map((x, i) => x - a[i])
      const v = c.map((x, i) => x - a[i])
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
      const step = 0.05 / Math.hypot(...n)
      const centre = a.map((x, i) => (x + b[i] + c[i]) / 3)
      expect(selected(centre.map((x, i) => x + step * n[i]))).toBe(false)
      expect(selected(centre.map((x, i) => x - step * n[i]))).toBe(true)
    }
  })

  it('keeps smoothed vertices within half a voxel of their start', () => {
    const smoothed = buildSurface(MASK, DIMS, affine, BOTH, 30)
    let moved = 0
    for (let i = 0; i < raw.positions.length / 3; i++) {
      const before = toVoxel(affine, vertex(raw, i))
      toVoxel(affine, vertex(smoothed, i)).forEach((x, a) => {
        expect(Math.abs(x - before[a])).toBeLessThanOrEqual(0.5001)
        moved = Math.max(moved, Math.abs(x - before[a]))
      })
    }
    expect(moved).toBeGreaterThan(0.1)
    expect(smoothed.volumeMm3).toBeGreaterThan(0)
  })
})

describe('selection', () => {
  const affine = AFFINES.anisotropic

  it('spans exactly the expected mm extent', () => {
    const s = buildSurface(MASK, DIMS, affine, BOTH, 0)
    const range = [0, 1, 2].map((a) => {
      const values = Array.from(s.positions).filter((_, i) => i % 3 === a)
      return [Math.min(...values), Math.max(...values)]
    })
    expect(range).toEqual([[-10.25, -8.25], [20.75, 25.25], [6.5, 12.5]])
  })

  it('returns an empty surface for nothing selected or an absent label', () => {
    for (const s of buildSurfaces(MASK, DIMS, affine, [new Set(), new Set([77])])) {
      expect(s).toMatchObject({ voxelCount: 0, volumeMm3: 0 })
      expect(s.positions.length + s.indices.length).toBe(0)
      expect(toBinaryStl(s).byteLength).toBe(84)
    }
  })

  it('batch results match single builds', () => {
    const groups = [new Set([1]), new Set([2]), BOTH]
    const batch = buildSurfaces(MASK, DIMS, affine, groups)
    groups.forEach((g, i) => expect(batch[i]).toEqual(buildSurface(MASK, DIMS, affine, g)))
    expect(batch.map((s) => s.voxelCount)).toEqual([4, 3, 7])
  })
})

it('round-trips through binary STL with unit facet normals', () => {
  const s = buildSurface(MASK, DIMS, AFFINES.flipped, BOTH)
  const buffer = toBinaryStl(s)
  const view = new DataView(buffer)
  const count = view.getUint32(80, true)
  expect(new TextDecoder().decode(buffer.slice(0, 80))).toContain('RAS')
  expect(count).toBe(s.indices.length / 3)
  expect(buffer.byteLength).toBe(84 + 50 * count)
  let six = 0
  for (let t = 0; t < count; t++) {
    const f = Array.from({ length: 12 }, (_, i) => view.getFloat32(84 + 50 * t + 4 * i, true))
    const [n, a, b, c] = [0, 3, 6, 9].map((o) => f.slice(o, o + 3))
    expect([a, b, c]).toEqual([0, 1, 2].map((e) => vertex(s, s.indices[t * 3 + e])))
    const cross = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]]
    six += a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]
    expect(Math.hypot(...n)).toBeCloseTo(1, 5)
    // The stored normal agrees with the winding.
    const u = b.map((x, i) => x - a[i])
    const v = c.map((x, i) => x - a[i])
    expect(
      n[0] * (u[1] * v[2] - u[2] * v[1]) + n[1] * (u[2] * v[0] - u[0] * v[2]) + n[2] * (u[0] * v[1] - u[1] * v[0]),
    ).toBeGreaterThan(0)
  }
  expect(six / 6 / s.volumeMm3).toBeCloseTo(1, 3)
})
