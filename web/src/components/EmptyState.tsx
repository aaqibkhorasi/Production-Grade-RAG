import { MessageSquareText } from 'lucide-react'
import { useEffect, useState } from 'react'
import { EXAMPLE_QUESTIONS } from '../copy'
import { fetchMeta, type MetaDocument } from '../lib/api'

function scopeLine(docs: MetaDocument[]): string {
  const list = docs.map((d) => `${d.title} (effective ${d.effective_date})`).join(', ')
  return `Answers from ${docs.length} SBA documents: ${list}`
}

export default function EmptyState({ onAsk }: { onAsk(question: string): void }) {
  const [docs, setDocs] = useState<MetaDocument[] | null>(null)

  useEffect(() => {
    let live = true
    fetchMeta()
      .then((m) => {
        if (live && Array.isArray(m?.documents) && m.documents.length > 0) setDocs(m.documents)
      })
      .catch((err: unknown) => console.error(err)) // the line is simply omitted
    return () => {
      live = false
    }
  }, [])

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center px-4 py-10">
      <div className="mb-8 text-center">
        <MessageSquareText className="mx-auto mb-3 size-8 text-zinc-400" aria-hidden />
        <h1 className="text-2xl font-semibold tracking-tight">Ask about SBA 7(a) lending rules</h1>
        {docs && <p className="mx-auto mt-2 max-w-xl text-sm text-zinc-500 dark:text-zinc-400">{scopeLine(docs)}</p>}
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        {EXAMPLE_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            onClick={() => onAsk(q)}
            className="rounded-xl border border-zinc-200 bg-white p-4 text-left text-sm leading-snug text-zinc-700 transition hover:border-zinc-300 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:border-zinc-700 dark:hover:bg-zinc-800/60"
          >
            {q}
          </button>
        ))}
      </div>
    </div>
  )
}
