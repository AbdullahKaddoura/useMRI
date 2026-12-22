import { NVImage } from '@niivue/niivue'
import { nibabelAffine, type Volume } from './spatial'

export interface Loaded {
  image: NVImage
  volume: Volume
}

/** The first 348 bytes of a .nii or .nii.gz. */
async function readHeader(file: File): Promise<Uint8Array> {
  const magic = new Uint8Array(await file.slice(0, 2).arrayBuffer())
  if (magic[0] !== 0x1f || magic[1] !== 0x8b) return new Uint8Array(await file.slice(0, 348).arrayBuffer())
  const reader = file.stream().pipeThrough(new DecompressionStream('gzip')).getReader()
  const header = new Uint8Array(348)
  let have = 0
  while (have < 348) {
    const { value, done } = await reader.read()
    if (done) throw new Error('File is too short to be NIfTI.')
    header.set(value.subarray(0, 348 - have), have)
    have += Math.min(value.length, 348 - have)
  }
  await reader.cancel()
  return header
}

export function describe(image: NVImage): Volume {
  const { hdr, img, permRAS } = image
  if (!hdr || !img || !permRAS) throw new Error('Not a readable 3D image.')
  const dims: Volume['dims'] = [hdr.dims[1], hdr.dims[2], hdr.dims[3]]
  if (img.length < dims[0] * dims[1] * dims[2]) throw new Error('Image data is truncated.')
  return { dims, perm: permRAS, affine: hdr.affine, data: img, slope: hdr.scl_slope, inter: hdr.scl_inter }
}

export async function loadImage(file: File): Promise<Loaded> {
  const image = await NVImage.loadFromFile({ file })
  const affine = nibabelAffine(await readHeader(file))
  if (affine && image.hdr) {
    image.hdr.affine = affine
    image.calculateRAS()
  }
  return { image, volume: describe(image) }
}
