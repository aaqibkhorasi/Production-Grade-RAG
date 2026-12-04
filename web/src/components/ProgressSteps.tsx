import { Check, Loader2 } from 'lucide-react'
import { PROGRESS_LABELS } from '../copy'

/** Steps received so far; the last one is the step in progress. */
export default function ProgressSteps({ steps }: { steps: string[] }) {
  const shown = steps.filter((s) => s in PROGRESS_LABELS)
  return (
    <ol role="status" aria-live="polite" aria-label="Progress" className="space-y-1.5 text-sm">
      {shown.length === 0 && (
        <li className="flex items-center gap-2 text-zinc-500 dark:text-zinc-400">
          <Loader2 className="size-4 animate-spin" aria-hidden />
          <span className="sr-only">Working…</span>
        </li>
      )}
      {shown.map((step, i) => {
        const current = i === shown.length - 1
        return (
          <li
            key={`${step}-${i}`}
            className={`flex items-center gap-2 ${current ? 'text-zinc-800 dark:text-zinc-100' : 'text-zinc-500 dark:text-zinc-400'}`}
          >
            {current ? (
              <Loader2 className="size-4 animate-spin" aria-hidden />
            ) : (
              <Check className="size-4 text-emerald-600 dark:text-emerald-400" aria-hidden />
            )}
            <span>{PROGRESS_LABELS[step]}</span>
          </li>
        )
      })}
    </ol>
  )
}
