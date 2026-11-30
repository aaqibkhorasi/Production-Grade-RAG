export default function App() {
  return (
    <div className="flex h-screen bg-white text-slate-900">
      <aside className="flex w-64 shrink-0 flex-col gap-2 border-r border-slate-200 bg-slate-50 p-3">
        <button
          type="button"
          className="rounded-md bg-slate-900 px-3 py-2 text-sm font-medium text-white hover:bg-slate-700"
        >
          New chat
        </button>
      </aside>
      <main className="flex-1" />
    </div>
  )
}
