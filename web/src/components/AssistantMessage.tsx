import { Check, Copy } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import type { Citation, Confidence, FeedbackReason, Message } from '../lib/types'
import ConfidenceBadge from './ConfidenceBadge'
import DeclineCard from './DeclineCard'
import FeedbackBar from './FeedbackBar'
import SourceCard from './SourceCard'

type Props = {
  message: Message
  /** The user question this message answers; decline suggestions skip it. */
  question?: string
  /** Called when the user rates the answer. */
  onFeedback?: (value: 1 | -1, reason?: FeedbackReason, comment?: string) => void
  /** Puts text into the composer without sending it. */
  onPrefill?: (text: string) => void
  /** Sends a new question, e.g. a decline suggestion. */
  onReask?: (question: string) => void
}

/** Saved messages come from localStorage, so their shape isn't guaranteed. */
function validCitations(value: unknown): Partial<Citation>[] {
  if (!Array.isArray(value)) return []
  return value.filter((c): c is Partial<Citation> => typeof c === 'object' && c !== null)
}

function validConfidence(value: unknown): Confidence | null {
  if (typeof value !== 'object' || value === null) return null
  const c = value as Record<string, unknown>
  if (typeof c.label !== 'string' || typeof c.tier !== 'string' || !Array.isArray(c.reasons)) return null
  return value as Confidence
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      return
    }
    setCopied(true)
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setCopied(false), 2000)
  }

  const Icon = copied ? Check : Copy
  return (
    <button
      type="button"
      aria-label={copied ? 'Copied' : 'Copy answer'}
      title={copied ? 'Copied' : 'Copy'}
      onClick={() => void copy()}
      className="rounded-md p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
    >
      <Icon className="size-4" aria-hidden />
    </button>
  )
}

/** A finished assistant message: a decline card, or the answer with its confidence and sources. */
export default function AssistantMessage({ message, question, onFeedback, onPrefill, onReask }: Props) {
  if (message.grounded === false) return <DeclineCard question={question} onReask={onReask} />

  const content = typeof message.content === 'string' ? message.content : ''
  const confidence = validConfidence(message.confidence)
  const citations = validCitations(message.citations)

  return (
    <div className="space-y-3">
      <div className="markdown text-[15px] leading-relaxed">
        <Markdown>{content}</Markdown>
      </div>
      {confidence && <ConfidenceBadge confidence={confidence} />}
      {citations.length > 0 && (
        <section aria-label="Sources" className="space-y-2">
          <h2 className="text-xs font-semibold tracking-wide text-zinc-500 uppercase dark:text-zinc-400">Sources</h2>
          <div className="grid gap-2 sm:grid-cols-2">
            {citations.map((c, i) => (
              <SourceCard key={i} citation={c} index={i + 1} />
            ))}
          </div>
        </section>
      )}
      <div className="-ml-1.5 flex flex-wrap items-center gap-1">
        <CopyButton text={content} />
        {onFeedback && (
          <FeedbackBar
            message={message}
            originalQuestion={question}
            onSubmit={onFeedback}
            onReask={(q) => onReask?.(q)}
            onPrefill={(q) => onPrefill?.(q)}
          />
        )}
      </div>
    </div>
  )
}
