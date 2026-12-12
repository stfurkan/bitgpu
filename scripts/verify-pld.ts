// Headless checks for the prompt-lookup drafter (the CPU half of speculative decoding).
// The GPU half (batched verify + acceptance) is gated in examples/verify.html.
import { draftNgram, pldWorthIt } from '../src/pld'

let failures = 0
function check(name: string, got: number[], want: number[]): void {
  const ok = got.length === want.length && got.every((v, i) => v === want[i])
  if (!ok) failures++
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}  got=[${got}] want=[${want}]`)
}

// trailing [2,3] recurs at index 1; the draft is everything that follows it, up to maxDraft
check('basic 2-gram match', draftNgram([1, 2, 3, 4, 5, 6, 2, 3], 3, 8), [4, 5, 6, 2, 3])
// trailing 3-gram [1,2,3] recurs at 0; prefer the longer gram over the 2-gram match
check('longest gram wins', draftNgram([1, 2, 3, 9, 1, 2, 3], 3, 2), [9, 1])
// most RECENT prior occurrence wins: [5,5] at index 3 (continuation 7), not index 0 (6)
check('most recent occurrence', draftNgram([5, 5, 6, 5, 5, 7, 5, 5], 2, 1), [7])
// draft can extend into the suffix itself (self-extension of a repeating pattern), but never past seq's end
check('overlapping repetition', draftNgram([8, 9, 8, 9, 8, 9], 2, 4), [8, 9])
check('no match', draftNgram([1, 2, 3, 4, 5], 3, 8), [])
check('maxDraft 0', draftNgram([1, 2, 1, 2], 2, 0), [])
check('tiny sequence', draftNgram([7], 3, 8), [])
check('maxDraft caps the draft', draftNgram([1, 2, 3, 4, 5, 6, 2, 3], 3, 2), [4, 5])
// sizes that are not whole numbers are taken as their whole part (2.5 used to index between the
// tokens: every lookup matched at once and drafted the last token)
check('fractional ngramSize = its whole part', draftNgram([1, 2, 3, 9, 4, 5, 6, 1, 2, 3], 3.7, 8), draftNgram([1, 2, 3, 9, 4, 5, 6, 1, 2, 3], 3, 8))
check('ngramSize 2.5 finds no match where 2 finds none', draftNgram([1, 2, 3, 4, 5], 2.5, 8), [])
check('fractional maxDraft = its whole part', draftNgram([1, 2, 3, 4, 5, 6, 2, 3], 3, 2.9), [4, 5])
check('maxDraft NaN drafts nothing', draftNgram([1, 2, 1, 2], 2, Number.NaN), [])

// promptLookup:'auto' bail decision (pldWorthIt): mode-aware break-even in tokens-per-step
function checkB(name: string, got: boolean, want: boolean): void {
  const ok = got === want
  if (!ok) failures++
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}  got=${got} want=${want}`)
}
checkB('greedy: 1.45 tok/step bails (plain greedy chains syncs)', pldWorthIt(32, 22, false), false)
checkB('greedy: 2.0 tok/step keeps', pldWorthIt(48, 24, false), true)
checkB('sampled: 1.0 tok/step bails', pldWorthIt(24, 24, true), false)
checkB('sampled: 1.5 tok/step keeps', pldWorthIt(36, 24, true), true)
checkB('sampled: 1.45 tok/step bails (below 1.5)', pldWorthIt(29, 20, true), false)
checkB('zero steps never keeps', pldWorthIt(0, 0, true), false)

if (failures) {
  console.error(`${failures} FAILURE(S)`)
  process.exit(1)
}
console.log('ALL PLD DRAFTER CHECKS PASSED')
