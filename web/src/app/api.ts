import type { ModelInfo, RunResult, RunSummary } from '../types'

export class ApiError extends Error {}

export function errorMessage(status: number, body: string): string {
  let detail: unknown
  try {
    detail = JSON.parse(body).detail
  } catch {
    // Not JSON, e.g. the dev proxy's empty 500 when the API is down.
  }
  if (Array.isArray(detail)) {
    detail = detail.map((d) => `${d.loc?.at(-1) ?? 'request'}: ${d.msg}`).join('; ')
  }
  return typeof detail === 'string' && detail
    ? `${detail} (${status})`
    : `The request failed (${status}). Check that the local server is running on port 8765.`
}

async function request(url: string, init?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch {
    throw new ApiError('Cannot reach the local server. Start it with: uv run mri-lab serve --port 8765')
  }
  if (!response.ok) throw new ApiError(errorMessage(response.status, await response.text()))
  return response
}

const json = async <T>(url: string, init?: RequestInit) => (await request(url, init)).json() as Promise<T>
const runUrl = (id: string) => `/runs/${encodeURIComponent(id)}`

export const getModels = () => json<ModelInfo[]>('/models')
export const listRuns = () => json<RunSummary[]>('/runs')
export const getRun = (id: string) => json<RunResult>(runUrl(id))
export const getMask = async (id: string, kind: 'segmentation' | 'raw-segmentation') =>
  (await request(`${runUrl(id)}/${kind}`)).blob()

export function createRun(inputKeys: string[], files: Record<string, File | undefined>, backend: string, modelId: string) {
  const anatomy = inputKeys.length === 1 && inputKeys[0] === 'scan'
  const form = new FormData()
  for (const key of inputKeys) form.append(key, files[key]!)
  if (anatomy) {
    form.append('sequence', 'T1w')
    form.append('model_id', modelId)
  }
  form.append('backend', backend)
  return json<RunResult>(anatomy ? '/runs' : '/runs/tumor', { method: 'POST', body: form })
}
