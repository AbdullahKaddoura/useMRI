import { MULTIPLANAR_TYPE, Niivue, NVMesh, SHOW_RENDER, SLICE_TYPE } from '@niivue/niivue'
import { useCallback, useEffect, useRef, useState } from 'react'
import type { ViewerProps } from '../types'
import { countLabels, displayShift, displayWindow, focusVoxel, labelColormap, MAX_LABEL_ID, shiftLabels } from './labels'
import { clipPlane, comparePlane, panelIds, type Plane } from './layout'
import { loadImage, type Loaded } from './load'
import { REFERENCE_STYLES, referenceOutline } from './reference'
import { buildSurfaces, type Surface } from './surface'
import { cursorAt, fracFromRas, rasDims, rasFromFile, sameGrid, type Vec3 } from './spatial'

const SLICE: Record<Plane | 'multi' | 'render', SLICE_TYPE> = {
  multi: SLICE_TYPE.MULTIPLANAR,
  axial: SLICE_TYPE.AXIAL,
  coronal: SLICE_TYPE.CORONAL,
  sagittal: SLICE_TYPE.SAGITTAL,
  render: SLICE_TYPE.RENDER,
}

interface Study {
  key: string
  scans: Map<string, Loaded>
  mask: (Loaded & { maxId: number; counts: Record<number, number> }) | null
}

const fileIds = new WeakMap<File, number>()
let nextFileId = 0
function fileId(file: File): number {
  if (!fileIds.has(file)) fileIds.set(file, ++nextFileId)
  return fileIds.get(file)!
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error))

export function Viewer(props: ViewerProps) {
  const { volumes, activeVolumeId, mask, labels, hiddenLabels, opacity, layout, radiological, focus } = props
  const { reference, cut, tumorOnly, surfaces } = props
  const panels = panelIds(layout, volumes.map((v) => v.id), activeVolumeId)
  /** The one plane on screen, or null when the layout shows several. */
  const plane: Plane | null = comparePlane(layout) ?? (layout === 'multi' || layout === 'render' ? null : (layout as Plane))
  const host = useRef<HTMLDivElement>(null)
  /** One NiiVue per panel; empty until all are attached. */
  const [views, setViews] = useState<Niivue[]>([])
  const [study, setStudy] = useState<Study | null>(null)
  const latest = useRef(props)
  latest.current = props
  /** What is on each canvas now. */
  const shown = useRef<({ id: string; scan: Loaded; mask: Loaded | null } | null)[]>([])
  /** The panel the cursor readout follows: the last one touched. */
  const lead = useRef(0)
  /** Survives sequence switches and mask arrival; reset when the grid changes. */
  const crosshair = useRef<{ grid: string; frac: Vec3 } | null>(null)
  const cache = useRef(new WeakMap<File, Promise<Loaded>>())
  const [outline, setOutline] = useState<{ study: Study; file: File; image: Loaded['image'] } | null>(null)
  /** Meshes already built, per mask and label. */
  const built = useRef(new WeakMap<object, Map<number, Surface>>())
  const handledFocus = useRef<number | null>(null)
  /** Start-up failure. Shown here so that a later load cannot clear it. */
  const [fatal, setFatal] = useState<string | null>(null)

  // Identity of the inputs, so a new array with the same files does not reload anything.
  const key = `${volumes.map((v) => `${v.id}:${fileId(v.file)}`).join()}|${mask ? fileId(mask) : ''}`
  const current = study?.key === key ? study : null
  const styleKey = JSON.stringify([labels, hiddenLabels])

  /** The panel to read from: the last one touched, or the first that has a scan. */
  const leadPanel = (index = lead.current) => (shown.current[index] ? index : shown.current.findIndex(Boolean))

  /** Read the cursor from one panel and bring the others to the same place. */
  const report = useCallback((all: Niivue[], index: number) => {
    const from = leadPanel(index)
    const target = shown.current[from]
    if (!target) return
    lead.current = from
    const { id, scan, mask } = target
    const frac = all[from].scene.crosshairPos
    const grid = JSON.stringify([scan.volume.dims, scan.volume.affine])
    crosshair.current = { grid, frac: [frac[0], frac[1], frac[2]] }
    all.forEach((other, i) => {
      if (i === from || !shown.current[i]) return
      // Every panel is on the same grid, so the fraction means the same voxel.
      other.scene.crosshairPos = [...crosshair.current!.frac]
      other.drawScene()
    })
    latest.current.onCursor({ ...cursorAt(scan.volume, mask?.volume ?? null, frac), source: id })
  }, [])

  useEffect(() => {
    let dead = false
    setFatal(null)
    // A fresh canvas per mount: StrictMode mounts twice and a lost GL context cannot be reused.
    const made = Array.from({ length: panels.length }, () => {
      const cell = document.createElement('div')
      cell.className = 'panel'
      const canvas = document.createElement('canvas')
      cell.append(canvas)
      host.current!.append(cell)
      const viewer = new Niivue({
        backColor: [0, 0, 0, 1],
        crosshairColor: [0xf2 / 255, 0xc1 / 255, 0x4e / 255, 1],
        fontColor: [0.85, 0.85, 0.85, 1],
        // Applies to every layer: labels must never blend, and scan voxels are shown as stored.
        isNearestInterpolation: true,
        isForceMouseClickToVoxelCenters: true,
        showAllOrientationMarkers: true,
        isOrientCube: true,
        show3Dcrosshair: true,
        multiplanarShowRender: SHOW_RENDER.ALWAYS,
        multiplanarLayout: MULTIPLANAR_TYPE.GRID, // a narrow window would otherwise stack four small tiles
        clipPlaneColor: [0, 0, 0, 0], // the cut face is the point, not a tinted sheet over it
        dragAndDropEnabled: false,
        viewModeHotKey: '', // the layout belongs to the app
        clipPlaneHotKey: '', // and so does the cut
        cycleClipPlaneHotKey: '',
        loadingText: '',
        logLevel: 'error',
      })
      return { cell, canvas, viewer }
    })
    const all = made.map((m) => m.viewer)
    all.forEach((viewer, i) => {
      viewer.onLocationChange = () => report(all, i)
      // Scrolling and right-dragging move NiiVue's cut plane too. The toolbar owns it, so put it back.
      viewer.onClipPlaneChange = () => {
        const wanted = clipPlane(latest.current.cut.from, latest.current.cut.depth)
        if (!viewer.scene.clipPlaneDepthAziElevs[0]?.some((x, n) => x !== wanted[n])) return
        // NiiVue calls this from inside a drag's redraw, so redrawing here while the drag is still
        // flagged would call it again without end.
        const dragging = viewer.uiData.isDragging
        viewer.uiData.isDragging = false
        viewer.setClipPlane(wanted)
        viewer.uiData.isDragging = dragging
      }
    })
    const ready = (async () => {
      for (const { viewer, canvas } of made) await viewer.attachToCanvas(canvas)
      if (!dead) setViews(all)
    })().catch((error) => {
      if (!dead) setFatal(`The viewer needs WebGL2 and could not start: ${message(error)}`)
    })
    return () => {
      dead = true
      shown.current = []
      setViews([])
      made.forEach((m) => m.cell.remove())
      void ready.then(() => {
        for (const viewer of all) {
          try {
            viewer.cleanup()
            viewer.gl.getExtension('WEBGL_lose_context')?.loseContext()
          } catch {
            // never attached
          }
        }
      })
    }
  }, [panels.length, report])

  useEffect(() => {
    let stale = false
    const { volumes, mask } = latest.current
    latest.current.onMaskStats(null, false)
    latest.current.onCursor(null)

    const load = (file: File, name: string) => {
      let pending = cache.current.get(file)
      if (!pending) {
        pending = loadImage(file)
        cache.current.set(file, pending)
        pending.catch(() => cache.current.delete(file))
      }
      return pending.catch((error) => {
        if (!stale) latest.current.onError(`Could not load ${name}: ${message(error)}`)
        return null
      })
    }

    void Promise.all([
      Promise.all(volumes.map(async (v) => [v.id, await load(v.file, v.name)] as const)),
      mask ? load(mask, 'the segmentation mask') : null,
    ]).then(([entries, loadedMask]) => {
      if (stale) return
      const scans = new Map<string, Loaded>()
      const first = entries.find(([, loaded]) => loaded)?.[1]
      for (const [id, loaded] of entries) {
        if (!loaded) continue
        if (sameGrid(first!.volume, loaded.volume)) {
          ;[loaded.image.cal_min, loaded.image.cal_max] = displayWindow(loaded.volume)
          scans.set(id, loaded)
        }
        else latest.current.onError(`Scan "${id}" is on a different voxel grid and was not loaded.`)
      }
      let studyMask: Study['mask'] = null
      if (mask && !(loadedMask && first)) latest.current.onMaskStats(null, true)
      if (loadedMask && first) {
        try {
          const { grid } = latest.current
          const expected = grid && { ...first.volume, dims: grid.shape as Vec3, affine: grid.affine }
          if (expected && !sameGrid(first.volume, expected)) {
            throw new Error('the viewer reads this scan on a different grid from the one the backend measured.')
          }
          if (!sameGrid(first.volume, loadedMask.volume)) throw new Error('its voxel grid differs from the scan.')
          const counts = countLabels(loadedMask.volume)
          const maxId = Math.max(0, ...Object.keys(counts).map(Number))
          if (maxId > MAX_LABEL_ID) throw new Error(`label ids above ${MAX_LABEL_ID} cannot be displayed.`)
          const known = new Set(latest.current.labels.map((l) => l.id))
          const unknown = Object.keys(counts).filter((id) => !known.has(Number(id)))
          if (unknown.length) latest.current.onError(`Mask has unnamed labels (not drawn): ${unknown.join(', ')}.`)
          // NiiVue gives 16-bit "label intent" images an atlas shader that softens edges.
          loadedMask.image.hdr!.intent_code = 0
          // The copy is for drawing only; `volume.data` keeps the real ids for counts, cursor and surfaces.
          if (displayShift(maxId) && loadedMask.image.img === loadedMask.volume.data) {
            const { slope, inter, data } = loadedMask.volume
            if (slope !== 1 || inter !== 0) throw new Error('a scaled mask with this many labels cannot be displayed.')
            loadedMask.image.img = shiftLabels(data as Uint8Array, displayShift(maxId))
          }
          studyMask = { ...loadedMask, maxId, counts }
          latest.current.onMaskStats(counts, false)
        } catch (error) {
          latest.current.onError(`Segmentation not shown: ${message(error)}`)
          latest.current.onMaskStats(null, true)
        }
      }
      setStudy({ key, scans, mask: studyMask })
    })
    return () => {
      stale = true
    }
  }, [key])

  // The reference is checked against the scan grid on its own, so it never disturbs mask checks.
  useEffect(() => {
    let stale = false
    setOutline(null)
    latest.current.onReference(null)
    const first = current?.scans.values().next().value
    if (!reference || !current || !first) return
    void loadImage(reference)
      .then(({ image, volume }) => {
        if (stale) return
        if (!sameGrid(first.volume, volume)) throw new Error('its voxel grid differs from the scan.')
        // RAS axis of the plane's normal, then the file axis it came from.
        const across = plane && Math.abs(volume.perm[{ sagittal: 0, coronal: 1, axial: 2 }[plane]]) - 1
        const voxels = referenceOutline(volume, across ?? undefined)
        ;(image.img as Uint8Array).set(voxels)
        Object.assign(image.hdr!, { scl_slope: 1, scl_inter: 0, intent_code: 0 })
        image.setColormapLabel(labelColormap(REFERENCE_STYLES, [], Math.max(...REFERENCE_STYLES.map((l) => l.id))))
        // Across several planes it is a shell, so keep the prediction visible under its caps.
        image.opacity = plane ? 1 : 0.6
        setOutline({ study: current, file: reference, image })
      })
      .catch((error) => {
        if (!stale) latest.current.onReference(message(error))
      })
    return () => {
      stale = true
    }
  }, [current, reference, plane])

  const panelKey = panels.join()
  useEffect(() => {
    if (views.length !== panels.length) return
    // In 3D an outline becomes a closed shell that hides the prediction, so it is for slices only.
    const layer = layout !== 'render' && outline && outline.study === current && outline.file === reference
      ? outline.image : null
    try {
      shown.current = views.map(() => null)
      views.forEach((nv, i) => {
        const scan = current?.scans.get(panels[i]) ?? null
        const overlay = scan ? current!.mask : null
        const meshed = surfaces && layout === 'render' && !!overlay
        const alone = (tumorOnly || meshed) && layout === 'render' && !!overlay
        if (overlay) {
          const by = displayShift(overlay.maxId)
          overlay.image.setColormapLabel(labelColormap(
            latest.current.labels.map((l) => ({ ...l, id: l.id + by })),
            latest.current.hiddenLabels.map((id) => id + by),
            overlay.maxId + by,
          ))
          overlay.image.opacity = meshed ? 0 : alone ? 1 : latest.current.opacity
        }
        if (scan) scan.image.opacity = alone ? 0 : 1
        const wanted = [scan?.image, overlay?.image, scan ? layer : null].filter((image) => !!image)
        if (wanted.length !== nv.volumes.length || wanted.some((image, n) => image !== nv.volumes[n])) {
          for (const image of [...nv.volumes].reverse()) nv.removeVolume(image)
          for (const image of wanted) nv.addVolume(image)
        } else {
          nv.updateGLVolume()
        }
        if (!scan) return
        shown.current[i] = { id: panels[i], scan, mask: overlay }
        const saved = crosshair.current
        const grid = JSON.stringify([scan.volume.dims, scan.volume.affine])
        const centre = rasDims(scan.volume).map((n) => Math.floor(n / 2)) as Vec3
        nv.scene.crosshairPos = [...(saved?.grid === grid ? saved.frac : fracFromRas(scan.volume, centre))]
        nv.drawScene()
      })
      if (shown.current.some(Boolean)) report(views, lead.current)
      else latest.current.onCursor(null)
    } catch (error) {
      latest.current.onError(`Could not display the scan: ${message(error)}`)
    }
  }, [views, current, outline, reference, panelKey, layout, tumorOnly, surfaces, styleKey, opacity, report])

  // Every mesh is built and added once; hiding a label only flips its visibility. NiiVue's addMesh and
  // removeMesh reprocess the volumes on every call, so the list is changed in one go instead.
  const drawn = useRef(new Map<number, NVMesh>())
  useEffect(() => {
    const nv = views[0]
    const mask = current?.mask
    if (!surfaces || layout !== 'render' || !nv || !mask) return
    const { volume, counts } = mask
    const made = new Map<number, NVMesh>()
    try {
      let cached = built.current.get(mask)
      const present = latest.current.labels.filter((l) => counts[l.id])
      if (!cached) {
        // One pass over the volume builds every label.
        const all = buildSurfaces(volume.data, volume.dims, volume.affine,
          present.map((l) => new Set([(l.id - volume.inter) / volume.slope])))
        cached = new Map(present.map((l, i) => [l.id, all[i]]))
        built.current.set(mask, cached)
      }
      for (const { id, name, color } of present) {
        const surface = cached.get(id)!
        const rgb = parseInt(color.slice(1), 16)
        const rgba = new Uint8Array([rgb >> 16, (rgb >> 8) & 255, rgb & 255, 255])
        const visible = !latest.current.hiddenLabels.includes(id)
        made.set(id, new NVMesh(surface.positions, surface.indices, name, rgba, 1, visible, nv.gl))
      }
      drawn.current = made
      nv.meshes = [...made.values()]
      nv.updateGLVolume()
    } catch (error) {
      latest.current.onError(`Could not build surfaces: ${message(error)}`)
    }
    return () => {
      drawn.current = new Map()
      for (const mesh of made.values()) mesh.unloadMesh(nv.gl)
      nv.meshes = []
      try {
        nv.updateGLVolume()
      } catch {
        // the viewer is being torn down
      }
    }
  }, [views, current, surfaces, layout])

  useEffect(() => {
    for (const [id, mesh] of drawn.current) mesh.visible = !latest.current.hiddenLabels.includes(id)
    if (drawn.current.size) views[0]?.drawScene()
  }, [views, styleKey])

  // Nothing can be drawn, so the app must not treat a loaded mask as shown.
  const failed = useRef(false)
  useEffect(() => {
    if (!current?.mask) return
    if (fatal) latest.current.onMaskStats(null, true)
    else if (failed.current) latest.current.onMaskStats(current.mask.counts, false)
    failed.current = !!fatal
  }, [fatal, current])

  useEffect(() => {
    const plane = comparePlane(layout) ?? (layout as 'multi' | 'render' | Plane)
    for (const nv of views) {
      // With a reference on the slices, the 3D tile would be hidden behind its shell.
      nv.opts.multiplanarShowRender = reference && outline?.file === reference ? SHOW_RENDER.NEVER : SHOW_RENDER.ALWAYS
      nv.setSliceType(SLICE[plane])
      nv.setRadiologicalConvention(radiological)
      nv.setClipPlane(clipPlane(cut.from, cut.depth))
    }
  }, [views, layout, radiological, cut.from, cut.depth, current, outline, reference])

  // Declared after the display effect so a focus that arrives with its mask applies on top.
  useEffect(() => {
    const index = leadPanel()
    const target = shown.current[index]
    if (!views[index] || !focus || !target?.mask || !current?.mask || handledFocus.current === focus.nonce) return
    handledFocus.current = focus.nonce
    const voxel = focusVoxel(target.mask.volume, focus.labels)
    if (!voxel) {
      latest.current.onError('No voxels in this mask carry the selected label.')
      return
    }
    views[index].scene.crosshairPos = fracFromRas(target.scan.volume, rasFromFile(target.scan.volume, voxel))
    views[index].drawScene()
    report(views, index)
  }, [views, current, focus?.nonce, report])

  return (
    <div ref={host} className={panels.length > 1 ? 'panels grid' : 'panels'}>
      {panels.length > 1 && panels.map((id, i) => (
        <span key={id} className={`panel-name p${i}`}>{volumes.find((v) => v.id === id)?.name ?? id}</span>
      ))}
      {fatal && <p role="alert" style={{ color: '#f2c14e', padding: 20 }}>{fatal}</p>}
    </div>
  )
}
