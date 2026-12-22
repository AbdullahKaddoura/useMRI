import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { Cursor, CutFrom, ModelInfo, RunSummary, ViewerProps, ViewLayout } from '../types'
import { comparePlane } from '../viewer/layout'
import { Viewer } from '../viewer/Viewer'
import { createRun, getMask, getModels, getRun, listRuns } from './api'
import { Findings } from './Findings'
import { createGuard } from './guard'
import { checkCounts, countStatus, verifyRun, type Verified } from './integrity'
import { isTumor, labelStyles } from './present'
import { ReferencePanel } from './ReferencePanel'
import { StudyRail } from './StudyRail'
import './app.css'

export type Files = Record<string, File | undefined>
export type Busy = { kind: 'run' | 'reopen'; since: number }

const LAYOUTS: [ViewLayout, string][] = [
  ['multi', 'All planes'], ['axial', 'Axial'], ['coronal', 'Coronal'], ['sagittal', 'Sagittal'], ['render', '3D render'],
]
const COMPARE_LAYOUTS: [ViewLayout, string][] = [
  ['compare-axial', 'Sequences, axial'], ['compare-coronal', 'Sequences, coronal'], ['compare-sagittal', 'Sequences, sagittal'],
]
const CUTS: [CutFrom, string][] = [
  ['off', 'None'], ['left', 'Left'], ['right', 'Right'], ['anterior', 'Front'], ['posterior', 'Back'],
  ['superior', 'Top'], ['inferior', 'Bottom'],
]

const message = (error: unknown) => (error instanceof Error ? error.message : String(error))

export function App() {
  const [models, setModels] = useState<ModelInfo[]>([])
  const [modelId, setModelId] = useState('')
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [runsError, setRunsError] = useState<string | null>(null)
  const [files, setFiles] = useState<Files>({})
  const [confirmed, setConfirmed] = useState(false)
  const [chosenBackend, setBackend] = useState('')
  const [reopenId, setReopenId] = useState<string | null>(null)
  const [busy, setBusy] = useState<Busy | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [result, setResult] = useState<Verified | null>(null)
  const [stats, setStats] = useState<{ mask: File; counts: Record<number, number> | null } | null>(null)

  const [activeId, setActiveId] = useState('scan')
  const [chosenLayout, setLayout] = useState<ViewLayout>('multi')
  const [opacity, setOpacity] = useState(0.5)
  const [radiological, setRadiological] = useState(true)
  const [hidden, setHidden] = useState<number[]>([])
  const [focus, setFocus] = useState<ViewerProps['focus']>(null)
  const [cursor, setCursor] = useState<Cursor | null>(null)
  const [reference, setReference] = useState<File>()
  const [referenceError, setReferenceError] = useState<string | null>(null)
  const [showReference, setShowReference] = useState(true)
  const [cut, setCut] = useState<{ from: CutFrom; depth: number }>({ from: 'off', depth: 0 })
  const [tumorOnly, setTumorOnly] = useState(false)
  const [surfaces, setSurfaces] = useState(false)
  const [viewerError, setViewerError] = useState<string | null>(null)
  const nonce = useRef(0)
  const guard = useRef(createGuard()).current

  const model = models.find((m) => m.id === modelId)
  const backend = model?.backends?.includes(chosenBackend) ? chosenBackend : (model?.backends?.[0] ?? '')

  const refreshRuns = useCallback(() => {
    listRuns().then(
      (list) => { setRuns(list); setRunsError(null) },
      (e) => setRunsError(message(e)),
    )
  }, [])

  const loadModels = useCallback(() => {
    setError(null)
    getModels().then(
      (list) => {
        setModels(list)
        setModelId((id) => id || (list.find((m) => m.available) ?? list[0])?.id || '')
      },
      (e) => setError(message(e)),
    )
  }, [])

  useEffect(() => { loadModels(); refreshRuns() }, [loadModels, refreshRuns])

  /** Detach everything derived from the current selection, including requests still in flight. */
  function detach() {
    guard.cancel()
    setNotice(busy?.kind === 'run'
      ? 'The selection changed, so the run in progress is no longer attached. If it completes, it appears under previous runs.'
      : null)
    setBusy(null)
    setError(null)
    setResult(null)
    setStats(null)
    setFocus(null)
    setCursor(null)
    setHidden([])
    setConfirmed(false)
  }

  function chooseModel(id: string) {
    detach()
    setModelId(id)
    setFiles({})
    setReference(undefined)
    setReopenId(null)
  }

  function chooseFile(key: string, file: File | undefined) {
    detach()
    setReference(undefined)
    setFiles((current) => ({ ...current, [key]: file }))
  }

  function chooseRun(run: RunSummary | null) {
    if (run && run.model_id !== modelId) chooseModel(run.model_id)
    else detach()
    setReopenId(run?.run_id ?? null)
  }

  async function attach(kind: Busy['kind']) {
    if (!model) return
    const inputKeys = model.required_inputs
    const current = guard.begin()
    setBusy({ kind, since: Date.now() })
    setError(null)
    setNotice(null)
    setResult(null)
    setStats(null)
    setFocus(null)
    try {
      const response = kind === 'run' ? await createRun(inputKeys, files, backend, model.id) : await getRun(reopenId!)
      if (!current()) return
      const verified = await verifyRun({
        runId: response.run_id, receipt: response.receipt, modelId: model.id, inputKeys, files,
        fetchMask: () => getMask(response.run_id, 'segmentation'),
      })
      if (current()) setResult(verified)
    } catch (e) {
      if (current()) setError(message(e))
    } finally {
      if (current()) setBusy(null)
      if (kind === 'run') refreshRuns()
    }
  }

  const volumes = useMemo(
    () => (model?.required_inputs ?? []).flatMap((key) => {
      const file = files[key]
      return file ? [{ id: key, name: model!.input_names[key] ?? key, file }] : []
    }),
    [model, files],
  )
  const active = volumes.some((v) => v.id === activeId) ? activeId : (volumes[0]?.id ?? '')

  const comparable = !!model && isTumor(model) && volumes.length === model.required_inputs.length
  const layout = comparePlane(chosenLayout) && !comparable ? 'multi' : chosenLayout
  const shownReference = model && isTumor(model) && volumes.length && showReference ? (reference ?? null) : null
  const has3d = layout === 'render' || (layout === 'multi' && !(shownReference && !referenceError))

  const shownModel = result?.receipt.model ?? model
  const labels = useMemo(() => (shownModel ? labelStyles(shownModel) : []), [shownModel])

  const counts = result && stats?.mask === result.mask ? stats.counts : null
  const rejected = !!result && stats?.mask === result.mask && stats.counts === null
  const status = rejected ? 'failed' : result ? countStatus(result.receipt.regions, counts) : 'pending'
  const checks = result ? checkCounts(result.receipt.regions, counts) : []
  // A count mismatch removes the overlay. The stored counts keep the mismatch on screen.
  const mask = result && status !== 'mismatch' ? result.mask : null

  const onMaskStats = useCallback(
    (next: Record<number, number> | null, rejected: boolean) => {
      // A load starting clears the previous load's warnings; they are raised again if still true.
      if (!next && !rejected) setViewerError(null)
      else if (result) setStats({ mask: result.mask, counts: next })
    },
    [result],
  )
  const meshed = surfaces && layout === 'render' && status === 'verified'
  const input = result?.receipt.input
  const measured = input?.sequences?.t1n ?? input
  const grid = measured?.shape && measured.affine ? { shape: measured.shape, affine: measured.affine } : null

  return (
    <div className="shell">
      <header>
        <h1>useMRI workstation</h1>
        <p>Research and education only. Not for diagnosis or clinical decisions.</p>
      </header>

      <StudyRail
        models={models} model={model} files={files} confirmed={confirmed} backend={backend}
        runs={runs} runsError={runsError} reopenId={reopenId} busy={busy}
        onModel={chooseModel} onFile={chooseFile} onConfirm={setConfirmed} onBackend={setBackend}
        onRun={() => attach('run')} onOpen={() => attach('reopen')} onChooseRun={chooseRun}
        onRetry={() => { loadModels(); refreshRuns() }}
      />

      <main>
        <div className="toolbar" role="toolbar" aria-label="View controls">
          {model && isTumor(model) && volumes.length > 0 && !comparePlane(layout) && (
            <fieldset className="segments">
              <legend className="sr">Displayed sequence</legend>
              {volumes.map((v) => (
                <label key={v.id} title={v.name}>
                  <input type="radio" name="sequence" checked={active === v.id} onChange={() => setActiveId(v.id)} />
                  <span>{v.id}</span>
                </label>
              ))}
            </fieldset>
          )}
          <label>Layout
            <select value={layout} onChange={(e) => setLayout(e.target.value as ViewLayout)}>
              {[...LAYOUTS, ...(comparable ? COMPARE_LAYOUTS : [])].map(([value, text]) => <option key={value} value={value}>{text}</option>)}
            </select>
          </label>
          <label>Overlay
            <input type="range" min="0" max="1" step="0.05" value={opacity} disabled={!mask || meshed}
              onChange={(e) => setOpacity(Number(e.target.value))} />
            <span className="num">{Math.round(opacity * 100)}%</span>
          </label>
          <label title="Radiological convention shows the patient's right on the left of the screen">
            <input type="checkbox" checked={radiological} onChange={(e) => setRadiological(e.target.checked)} />
            Radiological
          </label>
          {has3d && !meshed && (
            <label title="Cuts the scan in the 3D view. Overlays stay whole.">3D cut
              <select value={cut.from} onChange={(e) => setCut({ ...cut, from: e.target.value as CutFrom })}>
                {CUTS.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
              </select>
            </label>
          )}
          {has3d && !meshed && cut.from !== 'off' && (
            <label>Cut amount
              {/* The plane's depth runs the other way: a lower depth removes more. */}
              <input type="range" min="-0.5" max="0.5" step="0.05" value={-cut.depth}
                onChange={(e) => setCut({ ...cut, depth: -Number(e.target.value) })} />
            </label>
          )}
          {layout === 'render' && model && isTumor(model) && (
            <label>
              <input type="checkbox" checked={tumorOnly || meshed} disabled={!mask || meshed}
                onChange={(e) => setTumorOnly(e.target.checked)} />
              Tumor only
            </label>
          )}
          {layout === 'render' && (
            <label title="Smoothed surfaces for viewing and export. Measurements stay voxel-based.">
              <input type="checkbox" checked={surfaces} disabled={status !== 'verified'}
                onChange={(e) => setSurfaces(e.target.checked)} />
              Surfaces
            </label>
          )}
        </div>

        {error && <p className="alert" role="alert">{error}</p>}
        {status === 'mismatch' && (
          <p className="alert" role="alert">
            The voxel counts read from the mask do not match the receipt. The overlay and focus are turned off. Do not use these measurements.
          </p>
        )}
        {volumes.length > 0 && viewerError && <p className="alert" role="alert">Viewer: {viewerError}</p>}
        {shownReference && referenceError && <p className="alert" role="alert">Reference not shown: {referenceError}</p>}
        {notice && <p className="note" role="status">{notice}</p>}

        <div className="viewport">
          {volumes.length ? (
            <Viewer
              volumes={volumes} activeVolumeId={active} mask={mask} grid={grid} labels={labels} hiddenLabels={hidden}
              opacity={opacity} layout={layout} radiological={radiological} focus={counts ? focus : null}
              onCursor={setCursor} onMaskStats={onMaskStats} onError={setViewerError}
              reference={shownReference} cut={cut} tumorOnly={tumorOnly} surfaces={meshed} onReference={setReferenceError}
            />
          ) : (
            <p className="empty">
              {reopenId ? 'Select the scan files used for this run to view it.' : 'Select a scan to view it. You can inspect it before running a model.'}
            </p>
          )}
        </div>
      </main>

      <Findings
        referencePanel={model && isTumor(model) && (
          <ReferencePanel
            key={model.id} file={reference} show={showReference} error={referenceError}
            onFile={setReference} onShow={setShowReference}
          />
        )}
        model={shownModel} labels={labels} result={result} checks={checks} status={status}
        hidden={hidden} cursor={volumes.length ? cursor : null} hasMask={mask !== null && counts !== null}
        onToggle={(id) => setHidden((h) => (h.includes(id) ? h.filter((x) => x !== id) : [...h, id]))}
        onFocus={(ids) => {
          setHidden((h) => h.filter((x) => !ids.includes(x)))
          setFocus({ labels: ids, nonce: ++nonce.current })
        }}
        onError={setError}
      />
    </div>
  )
}
