import { useEffect, useState } from 'react'
import type { ModelInfo, RunSummary } from '../types'
import type { Busy, Files } from './App'
import { sha256Hex } from './integrity'
import { isTumor, unavailableReason } from './present'

function FileField({ id, label, file, onFile }: { id: string; label: string; file?: File; onFile: (file?: File) => void }) {
  const [digest, setDigest] = useState<{ file: File; text: string } | null>(null)
  useEffect(() => {
    if (!file) return
    let live = true
    sha256Hex(file).then(
      (hex) => { if (live) setDigest({ file, text: `SHA-256 ${hex.slice(0, 16)}…` }) },
      () => { if (live) setDigest({ file, text: 'This file could not be read. Select it again.' }) },
    )
    return () => { live = false }
  }, [file])
  return (
    <div className="file">
      <label htmlFor={`file-${id}`}>{label}</label>
      <input id={`file-${id}`} type="file" accept=".nii,.gz,.nii.gz" onChange={(e) => onFile(e.target.files?.[0])} />
      {file && <p className="hash">{digest?.file === file ? digest.text : 'Computing SHA-256…'}</p>}
    </div>
  )
}

function Progress({ busy }: { busy: Busy }) {
  const [now, setNow] = useState(busy.since)
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 500)
    return () => clearInterval(timer)
  }, [busy])
  return (
    <p className="progress" role="status">
      {busy.kind === 'run' ? 'Running the model and verifying the result' : 'Verifying files against the receipt'}
      <span className="num" aria-hidden="true">{Math.max(0, Math.floor((now - busy.since) / 1000))} s</span>
    </p>
  )
}

export function StudyRail(props: {
  models: ModelInfo[]
  model?: ModelInfo
  files: Files
  confirmed: boolean
  backend: string
  runs: RunSummary[]
  runsError: string | null
  reopenId: string | null
  busy: Busy | null
  onModel: (id: string) => void
  onFile: (key: string, file?: File) => void
  onConfirm: (value: boolean) => void
  onBackend: (value: string) => void
  onRun: () => void
  onOpen: () => void
  onChooseRun: (run: RunSummary | null) => void
  onRetry: () => void
}) {
  const { models, model, files, reopenId, busy } = props
  const complete = !!model && model.required_inputs.every((key) => files[key])
  const modelName = (id: string) => models.find((m) => m.id === id)?.name ?? id

  return (
    <nav className="rail" aria-label="Study">
      <fieldset>
        <legend>Model</legend>
        {!models.length && <p className="muted">No models loaded. <button onClick={props.onRetry}>Try again</button></p>}
        {models.map((m) => (
          <label key={m.id} className="model">
            <input type="radio" name="model" checked={m.id === model?.id} onChange={() => props.onModel(m.id)} />
            <span>
              {m.name}
              <small>{isTumor(m) ? 'Tumor regions from four sequences' : 'Brain anatomy from one T1w scan'}</small>
              {!m.available && <small className="warn">Unavailable. {unavailableReason(m)}</small>}
            </span>
          </label>
        ))}
      </fieldset>

      {model && (
        <form onSubmit={(e) => { e.preventDefault(); if (reopenId) props.onOpen(); else props.onRun() }}>
          <h2>{reopenId ? `Reopen run ${reopenId.slice(0, 8)}` : 'New run'}</h2>
          {reopenId && <p className="muted">The server keeps no scans. Select the same files again.</p>}
          {model.required_inputs.map((key) => (
            <FileField
              key={`${model.id}-${key}`} id={key} file={files[key]} onFile={(file) => props.onFile(key, file)}
              label={`${model.input_names[key] ?? key}${key === 'scan' ? '' : ` (${key})`}`}
            />
          ))}

          {!reopenId && (
            <>
              <label className="row">Backend
                <select value={props.backend} onChange={(e) => props.onBackend(e.target.value)}>
                  {model.backends?.map((b) => <option key={b}>{b}</option>)}
                </select>
              </label>
              <label className="confirm">
                <input type="checkbox" checked={props.confirmed} onChange={(e) => props.onConfirm(e.target.checked)} />
                <span>
                  {isTumor(model)
                    ? 'These four files are the named sequences of one study, co-registered, skull-stripped and 1 mm isotropic.'
                    : 'This file is a T1-weighted structural brain MRI with millimetre units.'}
                </span>
              </label>
            </>
          )}

          <button
            type="submit" className="primary"
            disabled={!!busy || !complete || (!reopenId && (!props.confirmed || !model.available))}
          >
            {reopenId ? 'Verify and open' : 'Run segmentation'}
          </button>
          {reopenId && <button type="button" onClick={() => props.onChooseRun(null)}>Cancel reopening</button>}
          {busy && <Progress busy={busy} />}
        </form>
      )}

      <section>
        <h2>Previous runs</h2>
        {props.runsError && <p className="warn">{props.runsError} <button onClick={props.onRetry}>Try again</button></p>}
        {!props.runsError && !props.runs.length && <p className="muted">No completed runs yet.</p>}
        <ul className="runs">
          {props.runs.map((run) => (
            <li key={run.run_id}>
              <button aria-current={run.run_id === reopenId} onClick={() => props.onChooseRun(run)}>
                <span className="num">{new Date(run.completed_at).toLocaleString()}</span>
                <small>{modelName(run.model_id)}, {run.run_id.slice(0, 8)}</small>
              </button>
            </li>
          ))}
        </ul>
      </section>
    </nav>
  )
}
