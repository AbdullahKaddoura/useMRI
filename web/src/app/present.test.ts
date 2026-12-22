import { describe, expect, it } from 'vitest'
import type { ModelInfo, Receipt } from '../types'
import { labelStyles, measurementsCsv, unavailableReason } from './present'

const model = (over: object) => ({ labels: {}, required_inputs: ['scan'], available: true, ...over }) as unknown as ModelInfo

describe('labelStyles', () => {
  it('uses the model colours for anatomy', () => {
    expect(labelStyles(model({ labels: { 2: 'Cortex' }, label_colors: { 2: '#cd3e4e' } })))
      .toEqual([{ id: 2, name: 'Cortex', color: '#cd3e4e' }])
  })

  it('gives tumor labels 1, 2 and 4 three distinct colours', () => {
    const styles = labelStyles(model({ labels: { 1: 'core', 2: 'whole', 4: 'enhancing' } }))
    expect(styles.map((s) => s.id)).toEqual([1, 2, 4])
    expect(new Set(styles.map((s) => s.color)).size).toBe(3)
  })
})

describe('unavailableReason', () => {
  it('explains a missing tumor runtime and a wrong engine version', () => {
    expect(unavailableReason(model({ available: false, required_inputs: ['t1n'] }))).toMatch(/--tumor-runtime/)
    expect(unavailableReason(model({ available: false, required_engine_version: '1.2.0', engine_version: null })))
      .toMatch(/1\.2\.0.*not installed/)
    expect(unavailableReason(model({}))).toBeNull()
  })
})

describe('measurementsCsv', () => {
  it('writes one quoted row per region with its labels and check result', () => {
    const receipt = {
      model: { id: 'm' },
      regions: [
        { id: 'WT', name: 'Whole, "tumor"', labels: [1, 2], voxel_count: 3, volume_ml: 0.003 },
        { id: 7, name: 'Thalamus', voxel_count: 0, volume_ml: 0 },
      ],
    } as unknown as Receipt
    expect(measurementsCsv('r1', receipt, 'verified')).toBe(
      'run_id,model_id,region_id,region_name,labels,voxel_count,volume_ml,count_check\n' +
      'r1,m,WT,"Whole, ""tumor""",1|2,3,0.003,verified\n' +
      'r1,m,7,Thalamus,7,0,0,verified\n')
    expect(measurementsCsv('r1', receipt, 'pending')).toContain(',0.003,pending\n')
  })
})
