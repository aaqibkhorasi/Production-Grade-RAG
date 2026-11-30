export default function UserMessage({ content }: { content: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl bg-zinc-100 px-4 py-2.5 text-[15px] leading-relaxed whitespace-pre-wrap break-words dark:bg-zinc-800">
        {content}
      </div>
    </div>
  )
}
