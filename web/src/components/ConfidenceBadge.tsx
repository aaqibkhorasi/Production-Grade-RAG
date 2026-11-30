import { ShieldAlert, ShieldCheck } from 'lucide-react'
import { useId, useState } from 'react'
import type { Confidence } from '../lib/types'

const TONES = {
  green:
    'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900/60 dark:bg-emerald-950/40 dark:text-emerald-200',
  amber:
    'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200',
} as const

/** Green when the answer verified cleanly, amber when the reader should check the sources. */
export default function ConfidenceBadge({ confidence }: { confidence: Confidence }) {
  const [open, setOpen] = useState(false)
  const listId = useId()
  const tone = confidence.tier === 'strong' || confidence.tier === 'verified' ? 'green' : 'amber'
  const Icon = tone === 'green' ? ShieldCheck : ShieldAlert
  const reasons = confidence.reasons.filter((r): r is string => typeof r === 'string')

  return (
    <div className="text-xs">
      <div
        data-testid="confidence-badge"
        data-tone={tone}
        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${TONES[tone]}`}
      >
        <Icon className="size-3.5 shrink-0" aria-hidden />
        <span>{confidence.label}</span>
        {reasons.length > 0 && (
          <button
            type="button"
            aria-expanded={open}
            aria-controls={listId}
            onClick={() => setOpen((o) => !o)}
            className="ml-0.5 font-normal underline decoration-dotted underline-offset-2 opacity-80 hover:opacity-100"
          >
            why?
          </button>
        )}
      </div>
      {open && reasons.length > 0 && (
        <ul id={listId} className="mt-2 list-disc space-y-1 pl-5 text-zinc-600 dark:text-zinc-400">
          {reasons.map((r, i) => (
            <li key={i}>{r}</li>
          ))}
        </ul>
      )}
    </div>
  )
}
