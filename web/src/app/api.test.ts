import { afterEach, describe, expect, it, vi } from 'vitest'
import { createRun, errorMessage, getMask, listRuns } from './api'

afterEach(() => vi.unstubAllGlobals())

const stub = (response: Response) => {
  const fetch = vi.fn(async (_url: string, _init?: RequestInit) => response)
  vi.stubGlobal('fetch', fetch)
  return fetch
}
const file = (name: string) => new File([name], name)
const created = () => new Response(JSON.stringify({ run_id: 'r', receipt: {} }), { status: 201 })

describe('createRun', () => {
  it('posts anatomy fields to /runs', async () => {
    const fetch = stub(created())
    await createRun(['scan'], { scan: file('a.nii') }, 'cpu', 'brainchop-mindsnap')
    const [url, init] = fetch.mock.calls[0]
    const form = init!.body as FormData
    expect(url).toBe('/runs')
    expect([...form.keys()].sort()).toEqual(['backend', 'model_id', 'scan', 'sequence'])
    expect(form.get('model_id')).toBe('brainchop-mindsnap')
    expect(form.get('sequence')).toBe('T1w')
  })

  it('posts exactly the four sequences and backend to /runs/tumor, ignoring other files', async () => {
    const fetch = stub(created())
    const keys = ['t1n', 't1c', 't2w', 't2f']
    await createRun(keys, { ...Object.fromEntries(keys.map((k) => [k, file(k)])), scan: file('s') }, 'mps', 'nnunet')
    const [url, init] = fetch.mock.calls[0]
    expect(url).toBe('/runs/tumor')
    expect([...(init!.body as FormData).keys()].sort()).toEqual(['backend', 't1c', 't1n', 't2f', 't2w'])
  })
})

describe('errors', () => {
  it('surfaces the server detail with its status', async () => {
    stub(new Response(JSON.stringify({ detail: 'Scan contains no nonzero voxels' }), { status: 422 }))
    await expect(listRuns()).rejects.toThrow('Scan contains no nonzero voxels (422)')
  })

  it('reads FastAPI validation lists and non-JSON bodies', () => {
    expect(errorMessage(422, JSON.stringify({ detail: [{ loc: ['body', 'scan'], msg: 'Field required' }] })))
      .toBe('scan: Field required (422)')
    expect(errorMessage(500, '')).toMatch(/500.*local server/)
  })

  it('reports an unreachable server', async () => {
    vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch') })
    await expect(getMask('r', 'segmentation')).rejects.toThrow(/Cannot reach the local server/)
  })
})
