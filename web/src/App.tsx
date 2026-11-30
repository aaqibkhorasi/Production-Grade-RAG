import { useCallback, useState } from 'react'
import AboutDialog from './components/AboutDialog'
import ChatView from './components/ChatView'
import Sidebar from './components/Sidebar'
import { useConversations } from './hooks/useConversations'

export default function App() {
  const store = useConversations()
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [aboutOpen, setAboutOpen] = useState(false)
  const closeDrawer = () => setDrawerOpen(false)
  const closeAbout = useCallback(() => setAboutOpen(false), [])

  return (
    <div className="flex h-dvh bg-white text-zinc-900 dark:bg-zinc-900 dark:text-zinc-100">
      <Sidebar
        conversations={store.conversations}
        activeId={store.active.id}
        open={drawerOpen}
        onClose={closeDrawer}
        onNewChat={() => {
          store.newChat()
          closeDrawer()
        }}
        onSelect={(id) => {
          store.select(id)
          closeDrawer()
        }}
        onRename={store.rename}
        onRemove={store.remove}
        onClearAll={store.clearAll}
        onAbout={() => {
          setAboutOpen(true)
          closeDrawer()
        }}
      />
      <ChatView store={store} onOpenSidebar={() => setDrawerOpen(true)} />
      {aboutOpen && <AboutDialog onClose={closeAbout} />}
    </div>
  )
}
