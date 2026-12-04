import { Info, Pencil, SquarePen, Trash2, X } from 'lucide-react'
import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { groupByDate } from '../lib/grouping'
import type { Conversation } from '../lib/types'

type Props = {
  conversations: Conversation[]
  activeId: string
  /** Fixed time for grouping (tests); defaults to a live clock. */
  now?: number
  /** Drawer state below 768 px; ignored on wider screens. */
  open: boolean
  onClose(): void
  onNewChat(): void
  onSelect(id: string): void
  onRename(id: string, title: string): void
  onRemove(id: string): void
  onClearAll(): void
  onAbout(): void
}

const iconButton =
  'rounded-md p-1 text-zinc-500 hover:bg-zinc-200 hover:text-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-700 dark:hover:text-zinc-100'

function ChatRow({
  conversation: c,
  active,
  onSelect,
  onRename,
  onRemove,
}: {
  conversation: Conversation
  active: boolean
  onSelect(): void
  onRename(title: string): void
  onRemove(): void
}) {
  const [draft, setDraft] = useState<string | null>(null)
  // Enter/Escape end the edit; ignore the blur that may follow as the input unmounts.
  const done = useRef(false)

  function start() {
    done.current = false
    setDraft(c.title)
  }

  function finish(commit: boolean) {
    if (done.current) return
    done.current = true
    if (commit && draft !== null && draft.trim() && draft.trim() !== c.title) onRename(draft.trim())
    setDraft(null)
  }

  function onKeyDown(e: KeyboardEvent<HTMLInputElement>) {
    if (e.key === 'Enter') finish(true)
    else if (e.key === 'Escape') finish(false)
  }

  if (draft !== null) {
    return (
      <li className="px-1 py-0.5">
        <input
          aria-label="Chat title"
          autoFocus
          value={draft}
          maxLength={120}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
          onBlur={() => finish(true)}
          className="w-full rounded-md border border-zinc-300 bg-white px-2 py-1.5 text-sm outline-none focus:border-zinc-500 dark:border-zinc-600 dark:bg-zinc-900"
        />
      </li>
    )
  }

  return (
    <li
      className={`group flex items-center rounded-lg ${active ? 'bg-zinc-200/80 dark:bg-zinc-800' : 'hover:bg-zinc-200/50 dark:hover:bg-zinc-800/50'}`}
    >
      <button
        type="button"
        onClick={onSelect}
        aria-current={active ? 'page' : undefined}
        title={c.title}
        className="min-w-0 flex-1 truncate px-2.5 py-2 text-left text-sm"
      >
        {c.title}
      </button>
      <div
        className={`flex shrink-0 gap-0.5 pr-1 group-focus-within:opacity-100 group-hover:opacity-100 ${active ? 'opacity-100' : 'opacity-0'}`}
      >
        <button type="button" aria-label={`Rename ${c.title}`} onClick={start} className={iconButton}>
          <Pencil className="size-3.5" aria-hidden />
        </button>
        <button type="button" aria-label={`Delete ${c.title}`} onClick={onRemove} className={iconButton}>
          <Trash2 className="size-3.5" aria-hidden />
        </button>
      </div>
    </li>
  )
}

function ConfirmClear({ onCancel, onConfirm }: { onCancel(): void; onConfirm(): void }) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onClick={onCancel}>
      <div
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="clear-title"
        aria-describedby="clear-desc"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={(e) => e.key === 'Escape' && onCancel()}
        className="w-full max-w-sm rounded-2xl bg-white p-6 shadow-xl dark:bg-zinc-900"
      >
        <h2 id="clear-title" className="text-base font-semibold">
          Delete all chats?
        </h2>
        <p id="clear-desc" className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">
          This removes every saved chat from this browser. It can't be undone.
        </p>
        <div className="mt-5 flex justify-end gap-2">
          <button
            type="button"
            autoFocus
            onClick={onCancel}
            className="rounded-lg px-3 py-2 text-sm font-medium hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            className="rounded-lg bg-red-600 px-3 py-2 text-sm font-medium text-white hover:bg-red-700"
          >
            Delete all
          </button>
        </div>
      </div>
    </div>
  )
}

/** The current time, refreshed each minute so date groups roll over at midnight. */
function useClock(): number {
  const [time, setTime] = useState(Date.now)
  useEffect(() => {
    const t = setInterval(() => setTime(Date.now()), 60_000)
    return () => clearInterval(t)
  }, [])
  return time
}

export default function Sidebar({
  conversations,
  activeId,
  now,
  open,
  onClose,
  onNewChat,
  onSelect,
  onRename,
  onRemove,
  onClearAll,
  onAbout,
}: Props) {
  const [confirming, setConfirming] = useState(false)
  const clock = useClock()
  const groups = groupByDate(conversations, now ?? clock)

  return (
    <>
      {open && <div className="fixed inset-0 z-30 bg-black/30 md:hidden" onClick={onClose} aria-hidden />}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 shrink-0 flex-col border-r border-zinc-200 bg-zinc-50 transition-transform md:static md:w-64 md:translate-x-0 dark:border-zinc-800 dark:bg-zinc-950 ${open ? 'translate-x-0' : '-translate-x-full'}`}
      >
        <div className="flex items-center gap-2 p-3">
          <button
            type="button"
            onClick={onNewChat}
            className="flex flex-1 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2 text-sm font-medium shadow-xs hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-900 dark:hover:bg-zinc-800"
          >
            <SquarePen className="size-4" aria-hidden />
            New chat
          </button>
          <button type="button" aria-label="Close sidebar" onClick={onClose} className={`${iconButton} md:hidden`}>
            <X className="size-5" aria-hidden />
          </button>
        </div>

        <nav aria-label="Chats" className="flex-1 overflow-y-auto px-2 pb-2">
          {groups.length === 0 && (
            <p className="px-2.5 py-2 text-sm text-zinc-500 dark:text-zinc-400">Your chats will appear here.</p>
          )}
          {groups.map(({ label, items }) => (
            <div key={label} role="group" aria-label={label} className="mb-3">
              <h2 className="px-2.5 pt-2 pb-1 text-xs font-medium text-zinc-500 dark:text-zinc-400">{label}</h2>
              <ul>
                {items.map((c) => (
                  <ChatRow
                    key={c.id}
                    conversation={c}
                    active={c.id === activeId}
                    onSelect={() => onSelect(c.id)}
                    onRename={(t) => onRename(c.id, t)}
                    onRemove={() => onRemove(c.id)}
                  />
                ))}
              </ul>
            </div>
          ))}
        </nav>

        <div className="flex flex-col gap-0.5 border-t border-zinc-200 p-2 dark:border-zinc-800">
          <button
            type="button"
            onClick={onAbout}
            className="flex items-center gap-2 rounded-lg px-2.5 py-2 text-sm text-zinc-600 hover:bg-zinc-200/60 dark:text-zinc-400 dark:hover:bg-zinc-800"
          >
            <Info className="size-4" aria-hidden />
            About &amp; privacy
          </button>
          <button
            type="button"
            onClick={() => setConfirming(true)}
            disabled={conversations.length === 0}
            className="flex items-center gap-2 rounded-lg px-2.5 py-2 text-sm text-zinc-600 hover:bg-zinc-200/60 disabled:opacity-50 disabled:hover:bg-transparent dark:text-zinc-400 dark:hover:bg-zinc-800"
          >
            <Trash2 className="size-4" aria-hidden />
            Clear all
          </button>
        </div>
      </aside>
      {confirming && (
        <ConfirmClear
          onCancel={() => setConfirming(false)}
          onConfirm={() => {
            setConfirming(false)
            onClearAll()
          }}
        />
      )}
    </>
  )
}
