// The on-disk form of a manifest: how scripts/convert-gguf.ts writes manifest.json.
//
// The committed manifests (models/*/manifest.json) were first written by the Python converter
// this replaced, with json.dump(indent=1). This serializer reproduces that file byte for byte,
// so regenerating a model's manifest shows up as a diff only when the manifest really changed.
// Two things differ from JSON.stringify: Python writes a float as its repr ("1000000.0",
// "9.999999974752427e-07") where JavaScript would write "1000000" and "9.999999974752427e-7",
// and a manifest number does not say which it is, so the float-valued fields are named here.
import type { Manifest } from '../src/types'

/** Manifest fields that hold floats (GGUF f32 metadata); every other number is an integer. */
const FLOAT_FIELDS = new Set(['rms_eps', 'rope_theta', 'factor'])
const MARK = '\u0000pyfloat:'

/** Python's repr() of a finite float: shortest round-trip digits, fixed notation for
 *  1e-4 <= |x| < 1e16 (always with a fraction), else scientific with a 2-digit exponent. */
export function pyFloat(x: number): string {
  if (!Number.isFinite(x)) throw new Error(`manifest-json: non-finite float ${x}`)
  if (x === 0) return Object.is(x, -0) ? '-0.0' : '0.0'
  const [mant, expStr] = x.toExponential().split('e') // shortest digits that round-trip
  const exp = Number(expStr)
  const neg = mant.startsWith('-')
  const digits = mant.replace('-', '').replace('.', '')
  let body: string
  if (exp >= -4 && exp < 16) {
    if (exp >= 0) {
      const int = digits.slice(0, exp + 1).padEnd(exp + 1, '0')
      body = `${int}.${digits.slice(exp + 1) || '0'}`
    } else body = `0.${'0'.repeat(-exp - 1)}${digits}`
  } else {
    const m = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits
    body = `${m}e${exp < 0 ? '-' : '+'}${String(Math.abs(exp)).padStart(2, '0')}`
  }
  return neg ? `-${body}` : body
}

/** manifest.json text, byte-identical to the Python converter's json.dump(manifest, indent=1). */
export function manifestJson(manifest: Manifest): string {
  const text = JSON.stringify(manifest, (key, value) => (FLOAT_FIELDS.has(key) && typeof value === 'number' ? MARK + pyFloat(value) : value), 1)
  return text.replace(/"\\u0000pyfloat:([^"]+)"/g, '$1')
}
