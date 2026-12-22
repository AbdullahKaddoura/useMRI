import { describe, expect, it, vi } from 'vitest'
import type { Measurement, Receipt } from '../types'
import { createGuard } from './guard'
import { checkCounts, countStatus, sha256Hex, verifyRun } from './integrity'

const blob = (text: string) => new File([text], `${text}.nii.gz`)
const hash = (text: string) => sha256Hex(blob(text))

async function anatomy(over: { input?: string; output?: string; model?: string } = {}) {
  return {
    model: { id: over.model ?? 'anat' },
    input: { sha256: await hash(over.input ?? 'scan') },
    output: { file: 'segmentation.nii.gz', sha256: await hash(over.output ?? 'mask') },
  } as unknown as Receipt
}

const run = async (receipt: Receipt, fetchMask = vi.fn(async () => blob('mask') as Blob)) => ({
  runId: 'r1', receipt, modelId: 'anat', inputKeys: ['scan'], files: { scan: blob('scan') }, fetchMask,
})

describe('sha256Hex', () => {
  it('matches the known digest of "abc"', async () => {
    expect(await sha256Hex(new Blob(['abc']))).toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
  })
})

describe('verifyRun', () => {
  it('returns the mask when input and output hashes match', async () => {
    const verified = await verifyRun(await run(await anatomy()))
    expect(await verified.mask.text()).toBe('mask')
    expect(verified.runId).toBe('r1')
  })

  it('blocks a different scan and never downloads the mask', async () => {
    const fetchMask = vi.fn()
    await expect(verifyRun(await run(await anatomy({ input: 'other' }), fetchMask))).rejects.toThrow(/does not match/)
    expect(fetchMask).not.toHaveBeenCalled()
  })

  it('blocks a mask whose hash differs from the receipt', async () => {
    await expect(verifyRun(await run(await anatomy({ output: 'tampered' })))).rejects.toThrow(/mask/i)
  })

  it('blocks a run made with another model', async () => {
    await expect(verifyRun(await run(await anatomy({ model: 'tumor' })))).rejects.toThrow(/model/i)
  })

  it('checks every sequence and names swapped or missing files', async () => {
    const keys = ['t1n', 't1c', 't2w', 't2f']
    const sequences = Object.fromEntries(await Promise.all(keys.map(async (k) => [k, { sha256: await hash(k) }])))
    const receipt = { model: { id: 'tum' }, input: { sequences }, output: { sha256: await hash('mask') } } as unknown as Receipt
    const files = Object.fromEntries(keys.map((k) => [k, blob(k)]))
    const request = { runId: 'r', receipt, modelId: 'tum', inputKeys: keys, files, fetchMask: async () => blob('mask') }
    await expect(verifyRun(request)).resolves.toBeTruthy()
    await expect(verifyRun({ ...request, files: { ...files, t2w: files.t2f, t2f: files.t2w } })).rejects.toThrow(/t2w, t2f/)
    await expect(verifyRun({ ...request, files: { ...files, t1c: undefined } })).rejects.toThrow(/t1c/)
  })

  it('fails closed when the receipt has no input hash', async () => {
    const receipt = { model: { id: 'anat' }, input: {}, output: { sha256: await hash('mask') } } as unknown as Receipt
    await expect(verifyRun(await run(receipt))).rejects.toThrow(/does not match/)
  })
})

describe('count comparison', () => {
  const region = (id: number | string, voxel_count: number, labels?: number[]) =>
    ({ id, name: String(id), voxel_count, volume_ml: 0, labels }) as Measurement
  const nested = [region('WT', 6, [1, 2, 4]), region('TC', 4, [1, 4]), region('ET', 3, [4])]

  it('sums nested tumor labels', () => {
    const checks = checkCounts(nested, { 0: 99, 1: 1, 2: 2, 4: 3 })
    expect(checks.map((c) => c.ok)).toEqual([true, true, true])
    expect(countStatus(nested, { 0: 99, 1: 1, 2: 2, 4: 3 })).toBe('verified')
  })

  it('flags a differing count, including a zero-count anatomy region', () => {
    const regions = [region(1, 5), region(2, 0)]
    expect(countStatus(regions, { 1: 5 })).toBe('verified')
    expect(countStatus(regions, { 1: 4 })).toBe('mismatch')
    expect(countStatus(regions, { 1: 5, 2: 1 })).toBe('mismatch')
  })

  it('flags labels the receipt does not account for', () => {
    expect(countStatus([region(1, 5)], { 1: 5, 9: 1 })).toBe('mismatch')
  })

  it('is pending until the viewer reports', () => {
    expect(countStatus(nested, null)).toBe('pending')
  })
})

describe('stale-request guard', () => {
  it('invalidates earlier requests on a new one or on cancel', () => {
    const guard = createGuard()
    const first = guard.begin()
    expect(first()).toBe(true)
    const second = guard.begin()
    expect(first()).toBe(false)
    expect(second()).toBe(true)
    guard.cancel()
    expect(second()).toBe(false)
  })
})
