/** Which canvases a layout needs, and the 3D cut plane. */
import type { CutFrom, ViewLayout } from '../types'

export type Plane = 'axial' | 'coronal' | 'sagittal'

export function comparePlane(layout: ViewLayout): Plane | null {
  return layout.startsWith('compare-') ? (layout.slice('compare-'.length) as Plane) : null
}

/** One canvas per id returned. */
export function panelIds(layout: ViewLayout, ids: string[], active: string): string[] {
  return comparePlane(layout) ? ids : [active]
}

/** [azimuth, elevation] of the side that is removed. */
const CUTS: Record<Exclude<CutFrom, 'off'>, [number, number]> = {
  left: [270, 0],
  right: [90, 0],
  anterior: [180, 0],
  posterior: [0, 0],
  superior: [0, 90],
  inferior: [0, -90],
}

/** NiiVue clip plane [depth, azimuth, elevation]; a depth of 2 or more clips nothing. */
export function clipPlane(from: CutFrom, depth: number): [number, number, number] {
  return from === 'off' ? [2, 0, 0] : [depth, ...CUTS[from]]
}
