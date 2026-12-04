import { ExternalLink } from 'lucide-react'
import { useId, useState } from 'react'
import type { Citation } from '../lib/types'

const str = (v: unknown) => (typeof v === 'string' ? v : '')

/**
 * The chunk body without its leading heading line. Chunks with a heading
 * start with the heading path, a blank line, then the body.
 */
function excerptOf(chunkText: string, headingPath: string): string {
  if (headingPath) {
    const nl = chunkText.indexOf('\n')
    const first = nl === -1 ? chunkText : chunkText.slice(0, nl)
    if (first.trim() === headingPath.trim()) return chunkText.slice(first.length).trim()
  }
  return chunkText.trim()
}

/** Only http(s) links are rendered, so a bad saved URL can't become a script link. */
function safeUrl(url: string): string | null {
  try {
    const u = new URL(url)
    return u.protocol === 'http:' || u.protocol === 'https:' ? u.href : null
  } catch {
    return null
  }
}

export default function SourceCard({ citation, index }: { citation: Partial<Citation>; index: number }) {
  const [expanded, setExpanded] = useState(false)
  const titleId = useId()
  const excerptId = useId()
  const title = str(citation.title) || str(citation.source_doc) || 'Source'
  const heading = str(citation.heading_path)
  const date = str(citation.effective_date)
  const excerpt = excerptOf(str(citation.chunk_text), heading)
  const href = safeUrl(str(citation.url))

  return (
    <article
      aria-labelledby={titleId}
      className="rounded-xl border border-zinc-200 bg-white p-3 text-sm dark:border-zinc-800 dark:bg-zinc-900"
    >
      <div className="flex items-start gap-2.5">
        <span className="flex size-5 shrink-0 items-center justify-center rounded-full bg-zinc-100 text-[11px] font-semibold text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
          {index}
        </span>
        <div className="min-w-0 flex-1">
          <h3 id={titleId} className="font-medium text-zinc-900 dark:text-zinc-100">
            {title}
          </h3>
          {heading && (
            <p data-testid="source-section" className="mt-0.5 truncate text-xs text-zinc-500 dark:text-zinc-400" title={heading}>
              {heading}
            </p>
          )}
          {date && <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400">Effective {date}</p>}
        </div>
      </div>

      {excerpt && (
        <p
          id={excerptId}
          data-testid="source-excerpt"
          className={`mt-2 whitespace-pre-line text-zinc-700 dark:text-zinc-300 ${expanded ? '' : 'line-clamp-2'}`}
        >
          {excerpt}
        </p>
      )}

      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs font-medium">
        {excerpt && (
          <button
            type="button"
            aria-expanded={expanded}
            aria-controls={excerptId}
            onClick={() => setExpanded((e) => !e)}
            className="text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
          >
            {expanded ? 'Show less' : 'Show more'}
          </button>
        )}
        {href && (
          <a
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-blue-700 hover:underline dark:text-blue-400"
          >
            View official source
            <ExternalLink className="size-3" aria-hidden />
          </a>
        )}
      </div>
    </article>
  )
}
