import { ArrowUpRight, SearchX } from 'lucide-react'
import { useId } from 'react'
import { DECLINE_BODY, DECLINE_HEADING, EXAMPLE_QUESTIONS } from '../copy'

type Props = { question?: string; onReask?: (question: string) => void }

/** Shown instead of an answer when the assistant declined (grounded === false). */
export default function DeclineCard({ question, onReask }: Props) {
  const headingId = useId()
  const asked = question?.trim()
  const suggestions = EXAMPLE_QUESTIONS.filter((q) => q !== asked).slice(0, 2)

  return (
    <section
      aria-labelledby={headingId}
      className="rounded-xl border border-zinc-200 bg-zinc-50 px-4 py-3.5 text-sm dark:border-zinc-800 dark:bg-zinc-900/60"
    >
      <div className="flex items-center gap-2">
        <SearchX className="size-4 shrink-0 text-zinc-500 dark:text-zinc-400" aria-hidden />
        <h2 id={headingId} className="font-semibold text-zinc-900 dark:text-zinc-100">{DECLINE_HEADING}</h2>
      </div>
      <p className="mt-1.5 text-zinc-600 dark:text-zinc-400">{DECLINE_BODY}</p>
      <ul className="mt-2.5 space-y-1.5">
        {suggestions.map((q) => (
          <li key={q}>
            <button
              type="button"
              disabled={!onReask}
              onClick={() => onReask?.(q)}
              className="group flex w-full items-start gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2 text-left text-zinc-800 hover:border-zinc-300 hover:bg-zinc-100 disabled:cursor-default disabled:hover:bg-white dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800"
            >
              <span className="flex-1">{q}</span>
              <ArrowUpRight className="mt-0.5 size-3.5 shrink-0 text-zinc-400 group-hover:text-zinc-600" aria-hidden />
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
