import { X } from 'lucide-react'
import { Fragment, useEffect, useRef, type ReactNode } from 'react'
import { DISCLAIMER, PRIVACY, type DisclaimerItem } from '../copy'

function withLinks({ text, links = [] }: DisclaimerItem): ReactNode[] {
  let parts: ReactNode[] = [text]
  for (const { label, href } of links) {
    parts = parts.flatMap((p) => {
      if (typeof p !== 'string' || !p.includes(label)) return [p]
      const [before, ...rest] = p.split(label)
      return [
        before,
        <a key={href} href={href} target="_blank" rel="noreferrer" className="underline underline-offset-2">
          {label}
        </a>,
        rest.join(label),
      ]
    })
  }
  return parts.map((p, i) => <Fragment key={i}>{p}</Fragment>)
}

export default function AboutDialog({ onClose }: { onClose(): void }) {
  const closeRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    closeRef.current?.focus()
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="about-title"
        onClick={(e) => e.stopPropagation()}
        className="max-h-[85vh] w-full max-w-lg overflow-y-auto rounded-2xl bg-white p-6 shadow-xl dark:bg-zinc-900"
      >
        <div className="mb-4 flex items-start justify-between gap-4">
          <h2 id="about-title" className="text-lg font-semibold">
            {DISCLAIMER.heading}
          </h2>
          <button
            ref={closeRef}
            type="button"
            aria-label="Close"
            onClick={onClose}
            className="rounded-md p-1 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="size-5" aria-hidden />
          </button>
        </div>
        <p className="mb-3 text-sm font-semibold">{DISCLAIMER.lead}</p>
        <ul className="mb-5 list-disc space-y-2 pl-5 text-sm text-zinc-700 dark:text-zinc-300">
          {DISCLAIMER.items.map((item) => (
            <li key={item.lead}>
              <strong className="font-semibold">{item.lead}</strong> {withLinks(item)}
            </li>
          ))}
        </ul>
        <h3 className="mb-1 text-sm font-semibold">Privacy</h3>
        <p className="text-sm text-zinc-700 dark:text-zinc-300">{PRIVACY}</p>
      </div>
    </div>
  )
}
