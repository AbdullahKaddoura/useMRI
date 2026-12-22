/** Triangle surfaces of labelled voxel regions, in the affine's world space (RAS mm). */
export type Surface = {
  /** xyz per vertex, mm. */
  positions: Float32Array
  /** Three per triangle, counter-clockwise seen from outside. */
  indices: Uint32Array
  voxelCount: number
  /** Volume enclosed by this mesh. */
  volumeMm3: number
}

type Dims = [number, number, number]
type Box = number[] // min i, j, k, max i, j, k

// The six voxel faces: neighbour direction, then corners counter-clockwise seen from outside.
const FACES: [number[], number[][]][] = [
  [[1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]],
  [[-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]],
  [[0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]],
  [[0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]],
  [[0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]],
  [[0, 0, -1], [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]],
]

export function buildSurface(
  mask: ArrayLike<number>,
  dims: Dims,
  affine: number[][],
  labels: ReadonlySet<number>,
  smoothingPasses = 10,
): Surface {
  return buildSurfaces(mask, dims, affine, [labels], smoothingPasses)[0]
}

/** One surface per group, scanning the whole volume only once for all of them. */
export function buildSurfaces(
  mask: ArrayLike<number>,
  dims: Dims,
  affine: number[][],
  groups: ReadonlyArray<ReadonlySet<number>>,
  smoothingPasses = 10,
): Surface[] {
  const boxes = labelBoxes(mask, dims, new Set(groups.flatMap((g) => [...g])))
  return groups.map((labels) => {
    const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]
    for (const label of labels) {
      const b = boxes.get(label)!
      for (let a = 0; a < 3; a++) {
        box[a] = Math.min(box[a], b[a])
        box[a + 3] = Math.max(box[a + 3], b[a + 3])
      }
    }
    return mesh(mask, dims, affine, labels, box, smoothingPasses)
  })
}

function labelBoxes(mask: ArrayLike<number>, [nx, ny, nz]: Dims, wanted: Set<number>): Map<number, Box> {
  const boxes = new Map<number, Box>()
  for (const label of wanted) boxes.set(label, [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity])
  let last = NaN
  let box: Box | undefined
  for (let k = 0, n = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++, n++) {
        if (mask[n] !== last) {
          last = mask[n]
          box = boxes.get(Math.round(last))
        }
        if (!box) continue
        if (i < box[0]) box[0] = i
        if (j < box[1]) box[1] = j
        if (k < box[2]) box[2] = k
        if (i > box[3]) box[3] = i
        if (j > box[4]) box[4] = j
        if (k > box[5]) box[5] = k
      }
  return boxes
}

function mesh(
  mask: ArrayLike<number>,
  [nx, ny]: Dims,
  affine: number[][],
  labels: ReadonlySet<number>,
  box: Box,
  passes: number,
): Surface {
  if (box[0] > box[3])
    return { positions: new Float32Array(0), indices: new Uint32Array(0), voxelCount: 0, volumeMm3: 0 }

  // Occupancy of the bounding box with a one-voxel empty margin.
  const [bx, by, bz] = [0, 1, 2].map((a) => box[a + 3] - box[a] + 1)
  const sy = bx + 2
  const sz = sy * (by + 2)
  const inside = new Uint8Array(sz * (bz + 2))
  let voxelCount = 0
  for (let k = 0; k < bz; k++)
    for (let j = 0; j < by; j++)
      for (let i = 0; i < bx; i++)
        if (labels.has(Math.round(mask[i + box[0] + nx * (j + box[1] + ny * (k + box[2]))]))) {
          inside[i + 1 + sy * (j + 1) + sz * (k + 1)] = 1
          voxelCount++
        }

  // Exposed faces as quads over shared corner vertices.
  const vy = bx + 1
  const vz = vy * (by + 1)
  const ids = new Int32Array(vz * (bz + 1)).fill(-1)
  const corners: number[] = [] // voxel coordinates, xyz
  const quads: number[] = []
  const faces = FACES.map(([d, quad]) => ({ step: d[0] + sy * d[1] + sz * d[2], quad }))
  for (let k = 0; k < bz; k++)
    for (let j = 0; j < by; j++)
      for (let i = 0; i < bx; i++) {
        const n = i + 1 + sy * (j + 1) + sz * (k + 1)
        if (!inside[n]) continue
        for (const { step, quad } of faces) {
          if (inside[n + step]) continue
          for (const [di, dj, dk] of quad) {
            const at = i + di + vy * (j + dj) + vz * (k + dk)
            if (ids[at] < 0) {
              ids[at] = corners.length / 3
              corners.push(box[0] + i + di - 0.5, box[1] + j + dj - 0.5, box[2] + k + dk - 0.5)
            }
            quads.push(ids[at])
          }
        }
      }

  const voxel = smooth(Float64Array.from(corners), Uint32Array.from(quads), passes)

  const positions = new Float32Array(voxel.length)
  for (let p = 0; p < voxel.length; p += 3)
    for (let r = 0; r < 3; r++)
      positions[p + r] =
        affine[r][0] * voxel[p] + affine[r][1] * voxel[p + 1] + affine[r][2] * voxel[p + 2] + affine[r][3]

  // A mirroring affine turns the mesh inside out, so reverse every triangle.
  const [a, b, c] = affine
  const det =
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
  const indices = new Uint32Array((quads.length / 4) * 6)
  for (let q = 0, t = 0; q < quads.length; q += 4)
    for (const corner of det < 0 ? [0, 2, 1, 0, 3, 2] : [0, 1, 2, 0, 2, 3]) indices[t++] = quads[q + corner]

  return { positions, indices, voxelCount, volumeMm3: enclosedVolume(positions, indices) }
}

/** Taubin smoothing (shrink, then inflate), each vertex held within half a voxel of where it began. */
function smooth(start: Float64Array, quads: Uint32Array, passes: number): Float64Array {
  if (passes <= 0) return start
  const pos = start.slice()
  const sum = new Float64Array(pos.length)
  const degree = new Uint8Array(pos.length / 3)
  // Each edge of a closed surface runs once in each direction, so this visits every neighbour.
  const next = (q: number) => quads[(q & ~3) | ((q + 1) & 3)]
  for (let q = 0; q < quads.length; q++) degree[quads[q]]++
  for (let step = 0; step < passes * 2; step++) {
    const weight = step % 2 ? -0.53 : 0.5
    sum.fill(0)
    for (let q = 0; q < quads.length; q++) {
      const from = quads[q] * 3
      const to = next(q) * 3
      sum[from] += pos[to]
      sum[from + 1] += pos[to + 1]
      sum[from + 2] += pos[to + 2]
    }
    for (let p = 0; p < pos.length; p++) {
      const moved = pos[p] + weight * (sum[p] / degree[(p / 3) | 0] - pos[p])
      pos[p] = Math.max(start[p] - 0.5, Math.min(start[p] + 0.5, moved))
    }
  }
  return pos
}

/** Divergence theorem, measured from the first vertex to keep precision far from the origin. */
function enclosedVolume(p: Float32Array, indices: Uint32Array): number {
  const [ox, oy, oz] = p
  let six = 0
  for (let t = 0; t < indices.length; t += 3) {
    const i = indices[t] * 3
    const j = indices[t + 1] * 3
    const k = indices[t + 2] * 3
    const ax = p[i] - ox, ay = p[i + 1] - oy, az = p[i + 2] - oz
    const bx = p[j] - ox, by = p[j + 1] - oy, bz = p[j + 2] - oz
    const cx = p[k] - ox, cy = p[k + 1] - oy, cz = p[k + 2] - oz
    six += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
  }
  return six / 6
}
