import { AlertCircle, Menu, RotateCw, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import AssistantMessage from './AssistantMessage'
import { useChat } from '../hooks/useChat'
import type { ConversationsStore } from '../hooks/useConversations'
import { sendFeedback } from '../lib/api'
import type { FeedbackReason, Message } from '../lib/types'
import Composer from './Composer'
import EmptyState from './EmptyState'
import ProgressSteps from './ProgressSteps'
import UserMessage from './UserMessage'

/**
 * An error reply (with Retry) or the in-flight streaming answer, which stays
 * plain markdown: grounding and confidence aren't known until it finishes.
 */
function AssistantReply({ message, onRetry }: { message: Message; onRetry?: () => void }) {
  if (message.error) {
    return (
      <div className="flex items-center gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-200">
        <AlertCircle className="size-4 shrink-0" aria-hidden />
        <span className="flex-1">{message.content}</span>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="flex items-center gap-1.5 rounded-lg border border-red-300 bg-white px-2.5 py-1 text-xs font-medium hover:bg-red-100 dark:border-red-800 dark:bg-transparent dark:hover:bg-red-900/40"
          >
            <RotateCw className="size-3.5" aria-hidden />
            Retry
          </button>
        )}
      </div>
    )
  }
  return (
    <div className="markdown text-[15px] leading-relaxed">
      <Markdown>{message.content}</Markdown>
    </div>
  )
}

type Props = { store: ConversationsStore; onOpenSidebar(): void }

export default function ChatView({ store, onOpenSidebar }: Props) {
  const { active, storageNotice, dismissNotice } = store
  const { send, retry, inFlight, steps, streaming } = useChat(active.id, store)
  const pending = streaming?.conversationId === active.id ? streaming.message : null
  const messages = active.messages
  const [prefill, setPrefill] = useState<{ text: string; nonce: number }>()
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = scrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages.length, pending?.content, steps.length])

  function submitFeedback(m: Message, value: 1 | -1, reason?: FeedbackReason, comment?: string) {
    store.updateMessage(active.id, m.id, { feedback: reason ? { value, reason } : { value } })
    if (!m.traceId) return
    sendFeedback(m.traceId, value, reason, comment).catch((e: unknown) => console.error('Feedback failed', e))
  }

  const empty = messages.length === 0 && !pending

  return (
    <main className="flex min-w-0 flex-1 flex-col">
      <header className="flex h-12 shrink-0 items-center gap-2 border-b border-zinc-200 px-3 md:border-transparent dark:border-zinc-800 md:dark:border-transparent">
        <button
          type="button"
          aria-label="Open sidebar"
          onClick={onOpenSidebar}
          className="rounded-md p-1.5 text-zinc-600 hover:bg-zinc-100 md:hidden dark:text-zinc-300 dark:hover:bg-zinc-800"
        >
          <Menu className="size-5" aria-hidden />
        </button>
        <span className="truncate text-sm font-medium text-zinc-700 dark:text-zinc-300">
          {empty ? 'SBA 7(a) Lending Assistant' : active.title}
        </span>
      </header>

      <div ref={scrollRef} className="flex flex-1 flex-col overflow-y-auto">
        {empty ? (
          <EmptyState onAsk={(q) => void send(q)} />
        ) : (
          <div role="log" aria-label="Conversation" className="mx-auto w-full max-w-3xl space-y-6 px-4 py-6">
            {messages.map((m, i) =>
              m.role === 'user' ? (
                <UserMessage key={m.id} content={m.content} />
              ) : m.error ? (
                <AssistantReply
                  key={m.id}
                  message={m}
                  onRetry={i === messages.length - 1 && !inFlight ? retry : undefined}
                />
              ) : (
                <AssistantMessage
                  key={m.id}
                  message={m}
                  question={messages[i - 1]?.role === 'user' ? messages[i - 1].content : undefined}
                  onReask={(q) => void send(q)}
                  onPrefill={(text) => setPrefill({ text, nonce: Date.now() })}
                  onFeedback={(value, reason, comment) => submitFeedback(m, value, reason, comment)}
                />
              ),
            )}
            {pending &&
              (pending.content ? <AssistantReply message={pending} /> : <ProgressSteps steps={steps} />)}
          </div>
        )}
      </div>

      {storageNotice && (
        <div
          role="status"
          className="mx-auto mb-2 flex w-full max-w-3xl items-center gap-2 px-4 text-xs text-amber-800 dark:text-amber-300"
        >
          <span className="flex-1 rounded-lg bg-amber-50 px-3 py-2 dark:bg-amber-950/40">{storageNotice}</span>
          <button type="button" aria-label="Dismiss notice" onClick={dismissNotice} className="rounded p-1 hover:bg-amber-100 dark:hover:bg-amber-900/40">
            <X className="size-3.5" aria-hidden />
          </button>
        </div>
      )}
      <Composer onSend={(q) => void send(q)} busy={inFlight} prefill={prefill} />
    </main>
  )
}
