/**
 * Voxel/orientation mapping. NiiVue draws in its own RAS-reordered grid; everything the user sees
 * as numbers is in the FILE's grid (what nibabel indexes). `perm` is NiiVue's `permRAS`: for RAS
 * axis w, |perm[w]|-1 is the file axis and a negative sign means that file axis runs backwards.
 */
export type Vec3 = [number, number, number]

export interface Volume {
  /** File-grid dimensions i, j, k. */
  dims: Vec3
  perm: number[]
  /** File voxel to mm, row-major, at least 3x4. */
  affine: number[][]
  /** First 3D frame, file order (i fastest). */
  data: ArrayLike<number>
  slope: number
  inter: number
}

const axes = (perm: number[]) => perm.map((p) => ({ file: Math.abs(p) - 1, flip: p < 0 }))

export function rasDims(v: Pick<Volume, 'dims' | 'perm'>): Vec3 {
  return axes(v.perm).map((a) => v.dims[a.file]) as Vec3
}

export function fileFromRas(v: Pick<Volume, 'dims' | 'perm'>, ras: Vec3): Vec3 {
  const out: Vec3 = [0, 0, 0]
  axes(v.perm).forEach((a, w) => (out[a.file] = a.flip ? v.dims[a.file] - 1 - ras[w] : ras[w]))
  return out
}

export function rasFromFile(v: Pick<Volume, 'dims' | 'perm'>, voxel: Vec3): Vec3 {
  return axes(v.perm).map((a) => (a.flip ? v.dims[a.file] - 1 - voxel[a.file] : voxel[a.file])) as Vec3
}

/** NiiVue crosshair position (0..1 across the RAS grid) to the voxel containing it. */
export function rasFromFrac(v: Pick<Volume, 'dims' | 'perm'>, frac: ArrayLike<number>): Vec3 {
  return rasDims(v).map((n, w) => Math.min(n - 1, Math.max(0, Math.floor(frac[w] * n)))) as Vec3
}

/** Centre of a RAS voxel as a crosshair position. */
export function fracFromRas(v: Pick<Volume, 'dims' | 'perm'>, ras: Vec3): Vec3 {
  return rasDims(v).map((n, w) => (ras[w] + 0.5) / n) as Vec3
}

export function mmFromVoxel(affine: number[][], [i, j, k]: Vec3): Vec3 {
  return [0, 1, 2].map((r) => affine[r][0] * i + affine[r][1] * j + affine[r][2] * k + affine[r][3]) as Vec3
}

export function valueAt(v: Volume, [i, j, k]: Vec3): number {
  return v.data[i + v.dims[0] * (j + v.dims[1] * k)] * v.slope + v.inter
}

export function cursorAt(scan: Volume, mask: Volume | null, frac: ArrayLike<number>) {
  const voxel = fileFromRas(scan, rasFromFrac(scan, frac))
  return {
    voxel,
    mm: mmFromVoxel(scan.affine, voxel),
    intensity: valueAt(scan, voxel),
    label: mask ? Math.round(valueAt(mask, voxel)) : 0,
  }
}

export function sameGrid(a: Volume, b: Volume): boolean {
  return (
    a.dims.every((n, i) => n === b.dims[i]) &&
    [0, 1, 2].every((r) => [0, 1, 2, 3].every((c) => Math.abs(a.affine[r][c] - b.affine[r][c]) < 1e-3))
  )
}

/**
 * The voxel-to-mm affine nibabel (and so the backend) reads from a NIfTI-1 header: the sform, else
 * the qform. NiiVue's own reader can disagree: it prefers a higher-coded qform, and drops a qform
 * whose float32 quaternion rounds to just over unit length. Null for NIfTI-2, which is left alone.
 */
export function nibabelAffine(header: Uint8Array): number[][] | null {
  const view = new DataView(header.buffer, header.byteOffset, header.byteLength)
  const little = view.getInt32(0, true) === 348
  if (!little && view.getInt32(0, false) !== 348) return null
  const float = (offset: number) => view.getFloat32(offset, little)
  if (view.getInt16(254, little) > 0) {
    const row = (r: number) => [0, 1, 2, 3].map((c) => float(280 + 16 * r + 4 * c))
    return [row(0), row(1), row(2), [0, 0, 0, 1]]
  }
  if (view.getInt16(252, little) <= 0) throw new Error('The file declares no spatial transform.')
  const [b, c, d] = [256, 260, 264].map(float)
  // Same cut-off as nibabel: below three float32 epsilons the scalar part is exactly 0.
  const w2 = 1 - (b * b + c * c + d * d)
  const a = w2 < 3 * 2 ** -23 ? 0 : Math.sqrt(w2)
  const scale = [float(80), float(84), float(88) * (float(76) < 0 ? -1 : 1)]
  const rotation = [
    [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
    [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
    [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c],
  ]
  // Dividing by the squared norm keeps the matrix orthonormal when rounding left it just over 1.
  const norm = a * a + b * b + c * c + d * d
  const rows = rotation.map((row, r) => [...row.map((x, i) => (x / norm) * scale[i]), float(268 + 4 * r)])
  return [...rows, [0, 0, 0, 1]]
}
