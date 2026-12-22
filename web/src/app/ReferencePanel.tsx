import { REFERENCE_STYLES } from '../viewer/reference'

/** An evaluation case's annotation. Read in the browser only: never uploaded, never verified. */
export function ReferencePanel({ file, show, error, onFile, onShow }: {
  file?: File
  show: boolean
  error: string | null
  onFile: (file?: File) => void
  onShow: (show: boolean) => void
}) {
  return (
    <section>
      <h2>Reference annotation</h2>
      <p className="muted">Optional, for evaluation cases. Drawn on slices, not in 3D; the prediction is filled. In All planes a slice through the top or bottom of a reference region looks filled; single-plane layouts show outlines only. The file is not uploaded and no receipt covers it.</p>
      <div className="file">
        <label htmlFor="file-reference">BraTS segmentation file (enhancing tumor = 3)</label>
        <input
          id="file-reference" type="file" accept=".nii,.gz,.nii.gz"
          // A cleared study must also clear the chosen file name.
          ref={(input) => { if (input && !file) input.value = '' }}
          onChange={(e) => onFile(e.target.files?.[0])}
        />
      </div>
      {file && (
        <>
          <label className="confirm">
            <input type="checkbox" checked={show} onChange={(e) => onShow(e.target.checked)} />
            <span>Show reference outlines</span>
          </label>
          {show && !error && (
            <ul className="outline-key">
              {REFERENCE_STYLES.map((l) => <li key={l.id}><i style={{ borderColor: l.color }} />{l.name}</li>)}
            </ul>
          )}
        </>
      )}
    </section>
  )
}
