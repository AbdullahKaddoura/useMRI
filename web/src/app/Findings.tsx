import { useState, type ReactNode } from 'react'
import { loadImage } from '../viewer/load'
import { toBinaryStl } from '../viewer/stl'
import { buildSurface } from '../viewer/surface'
import type { Cursor, LabelStyle, ModelInfo } from '../types'
import { getMask } from './api'
import { sha256Hex, type CountCheck, type Verified } from './integrity'
import { isTumor, measurementsCsv, readable } from './present'

function save(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}

const triple = (values: number[], digits: number) => values.map((v) => v.toFixed(digits)).join(', ')

export function Findings({ model, labels, result, checks, status, hidden, cursor, hasMask, onToggle, onFocus, onError, referencePanel }: {
  model?: ModelInfo
  labels: LabelStyle[]
  result: Verified | null
  checks: CountCheck[]
  status: 'pending' | 'verified' | 'mismatch' | 'failed'
  hidden: number[]
  cursor: Cursor | null
  hasMask: boolean
  onToggle: (id: number) => void
  onFocus: (ids: number[]) => void
  onError: (message: string) => void
  referencePanel?: ReactNode
}) {
  const tumor = !!model && isTumor(model)
  const style = new Map(labels.map((l) => [l.id, l]))
  const receipt = result?.receipt
  const [search, setSearch] = useState('')
  // The box is only shown for long lists, so a leftover search must not filter a short one.
  const wanted = (receipt?.regions.length ?? 0) > 20 ? search.trim().toLowerCase() : ''

  const toggle = (label: LabelStyle) => (
    <input
      type="checkbox" className="swatch" style={{ color: label.color }} aria-label={`Show ${label.name}`}
      title={`Show ${label.name}`} checked={!hidden.includes(label.id)} onChange={() => onToggle(label.id)}
    />
  )

  async function downloadRaw() {
    if (!result) return
    try {
      const blob = await getMask(result.runId, 'raw-segmentation')
      if ((await sha256Hex(blob)) !== result.receipt.output.raw_sha256) {
        throw new Error('The raw mask does not match the hash in the receipt, so it was not saved.')
      }
      save(blob, `raw_segmentation-${result.runId.slice(0, 8)}.nii.gz`)
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    }
  }

  async function downloadSurface() {
    if (!result) return
    try {
      const { volume } = await loadImage(result.mask)
      const shown = labels.filter((l) => !hidden.includes(l.id)).map((l) => (l.id - volume.inter) / volume.slope)
      const surface = buildSurface(volume.data, volume.dims, volume.affine, new Set(shown))
      if (!surface.indices.length) throw new Error('No shown label has any voxels, so there is no surface to save.')
      save(new Blob([toBinaryStl(surface)], { type: 'model/stl' }), `surface-${result.runId.slice(0, 8)}.stl`)
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    }
  }

  const suffix = result?.runId.slice(0, 8)

  return (
    <aside aria-label="Measurements and provenance">
      <section>
        <h2>Cursor</h2>
        {cursor ? (
          <dl className="num">
            <dt>Voxel</dt><dd>{triple(cursor.voxel, 0)}</dd>
            <dt>Position (mm)</dt><dd>{triple(cursor.mm, 1)}</dd>
            <dt>Intensity{tumor ? ` (${cursor.source})` : ''}</dt><dd>{Number(cursor.intensity.toPrecision(6))}</dd>
            <dt>Structure</dt>
            <dd>{!hasMask ? 'No mask' : cursor.label === 0 ? 'Background' : (style.get(cursor.label)?.name ?? `Label ${cursor.label}`)}</dd>
          </dl>
        ) : <p className="muted">Move the crosshair over a scan to read it.</p>}
      </section>

      <section>
        <h2>Measurements</h2>
        {!receipt ? (
          <p className="muted">Measurements appear after a run, or after reopening one with matching files.</p>
        ) : (
          <>
            <p role="status" className={status === 'mismatch' || status === 'failed' ? 'warn' : 'muted'}>
              {status === 'verified' && 'File hashes and voxel counts match the receipt.'}
              {status === 'pending' && 'File hashes match. Checking voxel counts in the viewer…'}
              {status === 'mismatch' && 'Voxel counts do not match the receipt.'}
              {status === 'failed' && 'File hashes match, but the viewer could not show the mask, so voxel counts are unchecked.'}
            </p>
            {receipt.regions.length > 20 && (
              <input type="search" aria-label="Find a structure" placeholder="Find a structure, e.g. left hippocampus"
                value={search} onChange={(e) => setSearch(e.target.value)} />
            )}
            <table>
              <thead>
                <tr><th scope="col">{tumor ? 'Region' : 'Structure'}</th><th scope="col">Voxels</th><th scope="col">mL</th><th scope="col"><span className="sr">Count check</span></th></tr>
              </thead>
              <tbody>
                {receipt.regions.map((region, i) => {
                  if (!readable(region.name).toLowerCase().includes(wanted)) return null
                  const ids = region.labels ?? [Number(region.id)]
                  const own = !region.labels && style.get(Number(region.id))
                  const check = checks[i]
                  // No row is ticked unless the whole study verified.
                  const [mark, state] =
                    status === 'verified' ? ['✓', 'Verified']
                    : status === 'mismatch' ? ['✕', `Mismatch: viewer read ${check?.seen}`]
                    : status === 'failed' ? ['–', 'Unchecked'] : ['…', 'Checking']
                  return (
                    <tr key={region.id}>
                      <th scope="row">
                        {own ? toggle(own) : (
                          <span className="chips" aria-hidden="true">
                            {ids.map((id) => <i key={id} style={{ background: style.get(id)?.color }} />)}
                          </span>
                        )}
                        <button
                          className="link" disabled={!hasMask || region.voxel_count === 0}
                          title="Move the crosshair to this region" onClick={() => onFocus(ids)}
                        >
                          {readable(region.name)}
                        </button>
                      </th>
                      <td>{region.voxel_count.toLocaleString('en-US')}</td>
                      <td>{region.volume_ml.toFixed(2)}</td>
                      <td title={state}><span aria-hidden="true">{mark}</span><span className="sr">{state}</span></td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            {tumor && (
              <>
                <p className="muted">These regions are nested and overlap. Do not add their volumes together.</p>
                <p className="muted">A zero volume does not establish absence of disease.</p>
                <fieldset className="key">
                  <legend>Overlay labels</legend>
                  {labels.map((label) => <label key={label.id}>{toggle(label)}{label.name} <span className="muted num">({label.id})</span></label>)}
                </fieldset>
              </>
            )}
            <div className="downloads">
              <button onClick={() => save(result.mask, `segmentation-${suffix}.nii.gz`)}>Canonical mask</button>
              {receipt.output.raw_file && <button onClick={downloadRaw}>Raw mask</button>}
              <button onClick={() => save(new Blob([JSON.stringify(receipt, null, 2)], { type: 'application/json' }), `receipt-${suffix}.json`)}>Receipt (JSON)</button>
              <button onClick={() => save(new Blob([measurementsCsv(result.runId, receipt, status)], { type: 'text/csv' }), `measurements-${suffix}.csv`)}>Measurements (CSV)</button>
              <button disabled={status !== 'verified'} title="One surface around every label that is switched on, in millimetres" onClick={downloadSurface}>Surface of shown labels (STL)</button>
            </div>
          </>
        )}
      </section>

      {referencePanel}

      {model && (
        <section>
          <h2>Provenance</h2>
          <dl>
            <dt>Model</dt><dd>{model.name}</dd>
            <dt>Licence</dt><dd>{model.license}</dd>
            <dt>Source</dt>
            <dd>{model.source.startsWith('https://') ? <a href={model.source} target="_blank" rel="noreferrer">{model.source}</a> : model.source}</dd>
            {receipt && (
              <>
                <dt>Run</dt><dd className="mono">{result.runId}</dd>
                <dt>Completed</dt><dd className="num">{new Date(receipt.completed_at).toLocaleString()}</dd>
                <dt>Backend</dt><dd>{String(receipt.execution.backend ?? 'not recorded')}</dd>
                <dt>Inference time</dt>
                <dd className="num">{typeof receipt.execution.elapsed_seconds === 'number' ? `${receipt.execution.elapsed_seconds.toFixed(1)} s` : 'not recorded'}</dd>
                {Object.entries(receipt.input.sequences ?? { scan: receipt.input }).map(([key, grid]) => (
                  <Hash key={key} name={`Input ${key === 'scan' ? '' : key}`} value={grid.sha256} />
                ))}
                <Hash name="Mask" value={receipt.output.sha256} />
                {receipt.output.raw_sha256 && <Hash name="Raw mask" value={receipt.output.raw_sha256} />}
              </>
            )}
          </dl>
          {tumor && <p className="muted">The tumor model weights are licensed CC BY-NC 4.0, for noncommercial use.</p>}
        </section>
      )}
    </aside>
  )
}

function Hash({ name, value }: { name: string; value?: string }) {
  return <><dt>{name} SHA-256</dt><dd className="mono">{value}</dd></>
}
