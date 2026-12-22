import { describe, expect, it } from 'vitest'
import { clipPlane, comparePlane, panelIds } from './layout'

describe('layouts', () => {
  it('shows every sequence side by side only in a compare layout', () => {
    expect(panelIds('compare-axial', ['t1n', 't1c', 't2w', 't2f'], 't1c')).toEqual(['t1n', 't1c', 't2w', 't2f'])
    expect(panelIds('multi', ['t1n', 't1c'], 't1c')).toEqual(['t1c'])
    expect(comparePlane('compare-coronal')).toBe('coronal')
    expect(comparePlane('render')).toBeNull()
  })

  it('disables clipping when the cut is off and keeps depth otherwise', () => {
    expect(clipPlane('off', 0.1)[0]).toBeGreaterThan(1.8)
    expect(clipPlane('right', 0.1)).toEqual([0.1, 90, 0])
    expect(clipPlane('superior', 0)).toEqual([0, 0, 90])
  })
})
