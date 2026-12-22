import type { Surface } from './surface'

/** Binary STL: 80-byte header, triangle count, then 50 bytes per triangle (little-endian). */
export function toBinaryStl({ positions, indices }: Surface): ArrayBuffer {
  const count = indices.length / 3
  const buffer = new ArrayBuffer(84 + 50 * count)
  new TextEncoder().encodeInto('Binary STL, units mm, RAS coordinates', new Uint8Array(buffer, 0, 80))
  const view = new DataView(buffer)
  view.setUint32(80, count, true)
  for (let t = 0; t < count; t++) {
    const [a, b, c] = [0, 1, 2].map((v) => indices[t * 3 + v] * 3)
    const u = [0, 1, 2].map((x) => positions[b + x] - positions[a + x])
    const v = [0, 1, 2].map((x) => positions[c + x] - positions[a + x])
    const normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    const length = Math.hypot(...normal) || 1
    const values = [
      ...normal.map((n) => n / length),
      ...[a, b, c].flatMap((p) => [positions[p], positions[p + 1], positions[p + 2]]),
    ]
    values.forEach((value, i) => view.setFloat32(84 + 50 * t + 4 * i, value, true))
  }
  return buffer
}
