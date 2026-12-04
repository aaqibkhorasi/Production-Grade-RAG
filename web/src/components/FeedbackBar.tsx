import { ThumbsDown, ThumbsUp } from 'lucide-react'
import { useRef, useState } from 'react'
import type { FeedbackReason, Message } from '../lib/types'

const REASONS: { label: string; reason: FeedbackReason }[] = [
  { label: 'Wrong loan program', reason: 'wrong_program' },
  { label: 'Missing detail', reason: 'missing_detail' },
  { label: 'Not what I asked', reason: 'not_what_i_asked' },
  { label: 'Other…', reason: 'other' },
]
const PROGRAMS = ['Standard 7(a)', '7(a) Express', '7(a) Working Capital Pilot', '504']
const COMMENT_MAX = 300

type Props = {
  message: Message
  originalQuestion?: string
  onSubmit(value: 1 | -1, reason?: FeedbackReason, comment?: string): void
  onReask(question: string): void
  onPrefill(question: string): void
}

const chip =
  'rounded-full border border-zinc-300 px-2.5 py-1 text-xs hover:bg-zinc-100 dark:border-zinc-700 dark:hover:bg-zinc-800'
const chipOn = 'border-zinc-900 bg-zinc-100 font-medium dark:border-zinc-200 dark:bg-zinc-800'

export default function FeedbackBar({ message, originalQuestion, onSubmit, onReask, onPrefill }: Props) {
  const saved = message.feedback
  const [open, setOpen] = useState(false)
  const [reason, setReason] = useState<FeedbackReason | undefined>(saved?.value === -1 ? saved.reason : undefined)
  const [comment, setComment] = useState('')

  // Last submission, so repeat clicks (double-click, re-click) don't send duplicates.
  const lastKey = useRef(saved ? `${saved.value}|${saved.reason ?? ''}|` : undefined)

  if (!message.traceId) return null

  function submit(value: 1 | -1, r?: FeedbackReason, c?: string): boolean {
    const key = `${value}|${r ?? ''}|${c ?? ''}`
    if (lastKey.current === key) return false
    lastKey.current = key
    onSubmit(value, r, c)
    return true
  }

  const down = open || saved?.value === -1
  const iconBtn = (on: boolean) =>
    `rounded-md p-1.5 hover:bg-zinc-100 dark:hover:bg-zinc-800 ${on ? 'text-zinc-900 dark:text-zinc-100' : 'text-zinc-500 dark:text-zinc-400'}`

  function pickReason(r: FeedbackReason) {
    setReason(r)
    if (r === 'other') return
    if (!submit(-1, r)) return
    if ((r === 'missing_detail' || r === 'not_what_i_asked') && originalQuestion) onPrefill(originalQuestion)
  }

  return (
    <>
      <button
        type="button"
        aria-label="Helpful"
        title="Helpful"
        aria-pressed={saved?.value === 1}
        onClick={() => {
          setOpen(false)
          submit(1)
        }}
        className={iconBtn(saved?.value === 1)}
      >
        <ThumbsUp className="size-4" aria-hidden />
      </button>
      <button
        type="button"
        aria-label="Not helpful"
        title="Not helpful"
        aria-pressed={saved?.value === -1}
        onClick={() => setOpen(true)}
        className={iconBtn(saved?.value === -1)}
      >
        <ThumbsDown className="size-4" aria-hidden />
      </button>
      {down && (
        <div className="basis-full space-y-2 pt-1 pl-1.5">
          <div className="flex flex-wrap gap-1.5">
            {REASONS.map((r) => (
              <button
                key={r.reason}
                type="button"
                aria-pressed={reason === r.reason}
                onClick={() => pickReason(r.reason)}
                className={`${chip} ${reason === r.reason ? chipOn : ''}`}
              >
                {r.label}
              </button>
            ))}
          </div>
          {reason === 'wrong_program' && originalQuestion && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs text-zinc-500 dark:text-zinc-400">Ask again for:</span>
              {PROGRAMS.map((p) => (
                <button key={p} type="button" onClick={() => onReask(`${originalQuestion} (for ${p})`)} className={chip}>
                  {p}
                </button>
              ))}
            </div>
          )}
          {reason === 'other' && (
            <div className="flex items-start gap-2">
              <textarea
                aria-label="Comment"
                rows={2}
                value={comment}
                maxLength={COMMENT_MAX}
                onChange={(e) => setComment(e.target.value.slice(0, COMMENT_MAX))}
                className="min-w-0 flex-1 resize-none rounded-lg border border-zinc-300 bg-transparent px-2 py-1 text-sm dark:border-zinc-700"
              />
              <button
                type="button"
                onClick={() => submit(-1, 'other', comment.trim() || undefined)}
                className="rounded-lg bg-zinc-900 px-2.5 py-1 text-xs text-white dark:bg-zinc-100 dark:text-zinc-900"
              >
                Send feedback
              </button>
            </div>
          )}
        </div>
      )}
    </>
  )
}
