import { ArrowUp } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { FOOTER, QUESTION_MAX } from '../copy'

/** `prefill.nonce` changes on every request so the same text can be prefilled twice. */
type Props = { onSend(question: string): void; busy: boolean; prefill?: { text: string; nonce: number } }

export default function Composer({ onSend, busy, prefill }: Props) {
  const [value, setValue] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)
  const atLimit = value.length >= QUESTION_MAX
  const canSend = !busy && value.trim().length > 0

  // Adjust state during render when a new prefill arrives (no effect needed).
  const [seen, setSeen] = useState(prefill)
  if (prefill !== seen) {
    setSeen(prefill)
    if (prefill) setValue(prefill.text.slice(0, QUESTION_MAX))
  }
  useEffect(() => {
    if (prefill) ref.current?.focus()
  }, [prefill])

  // Grow with the text, up to a cap; then scroll inside the box.
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`
  }, [value])

  function submit(e?: FormEvent) {
    e?.preventDefault()
    if (!canSend) return
    onSend(value)
    setValue('')
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit()
    }
  }

  return (
    <form onSubmit={submit} className="mx-auto w-full max-w-3xl px-4 pb-3">
      <div className="flex items-end gap-2 rounded-2xl border border-zinc-300 bg-white p-2 shadow-sm focus-within:border-zinc-400 dark:border-zinc-700 dark:bg-zinc-900 dark:focus-within:border-zinc-500">
        <textarea
          ref={ref}
          aria-label="Message"
          rows={1}
          value={value}
          maxLength={QUESTION_MAX}
          onChange={(e) => setValue(e.target.value.slice(0, QUESTION_MAX))}
          onKeyDown={onKeyDown}
          placeholder="Ask about SBA 7(a) lending rules…"
          className="max-h-[200px] flex-1 resize-none bg-transparent px-2 py-1.5 text-[15px] leading-6 outline-none placeholder:text-zinc-400 dark:placeholder:text-zinc-500"
        />
        <button
          type="submit"
          aria-label="Send"
          disabled={!canSend}
          className="flex size-9 shrink-0 items-center justify-center rounded-full bg-zinc-900 text-white transition hover:bg-zinc-700 disabled:cursor-not-allowed disabled:bg-zinc-300 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-white dark:disabled:bg-zinc-700 dark:disabled:text-zinc-400"
        >
          <ArrowUp className="size-4" aria-hidden />
        </button>
      </div>
      <p className="mt-2 text-center text-xs text-zinc-500 dark:text-zinc-400">
        {atLimit ? (
          <span className="text-amber-700 dark:text-amber-400">
            You've reached the 2,000 character limit for a question.
          </span>
        ) : (
          FOOTER
        )}
      </p>
    </form>
  )
}
