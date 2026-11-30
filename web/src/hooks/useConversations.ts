import { useCallback, useMemo, useRef, useState } from "react";
import { CORRUPT_NOTICE, EVICTED_NOTICE, STORAGE_FULL_NOTICE } from "../copy";
import { loadConversationsWithStatus, saveConversations, titleFrom } from "../lib/storage";
import type { Conversation, Message } from "../lib/types";

export function newId(): string {
  // randomUUID needs a secure context; fall back for plain-http deployments.
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export type ConversationsStore = ReturnType<typeof useConversations>;

/**
 * Saved chats plus the active one. A new chat is a draft (not in the list,
 * not saved) until its first user message is appended; it is then titled
 * from that question.
 */
export function useConversations() {
  const [initial] = useState(loadConversationsWithStatus);
  const [conversations, setConversations] = useState<Conversation[]>(initial.conversations);
  const [activeId, setActiveId] = useState<string>(newId);
  const [storageNotice, setStorageNotice] = useState<string | null>(
    initial.quarantined ? CORRUPT_NOTICE : null,
  );
  // The latest list, so callbacks fired from async code never act on a stale copy.
  const listRef = useRef(conversations);

  const commit = useCallback((next: Conversation[]) => {
    const sorted = [...next].sort((a, b) => b.updatedAt - a.updatedAt);
    const { evicted, saved } = saveConversations(sorted);
    // Mirror storage's eviction so the list doesn't keep re-evicting.
    const kept = evicted > 0 ? sorted.slice(0, sorted.length - evicted) : sorted;
    listRef.current = kept;
    setConversations(kept);
    if (!saved) setStorageNotice(STORAGE_FULL_NOTICE);
    else if (evicted > 0) setStorageNotice(EVICTED_NOTICE);
    else setStorageNotice((n) => (n === STORAGE_FULL_NOTICE ? null : n));
  }, []);

  const patch = useCallback(
    (id: string, f: (c: Conversation) => Conversation) => {
      const list = listRef.current;
      if (!list.some((c) => c.id === id)) return;
      commit(list.map((c) => (c.id === id ? f(c) : c)));
    },
    [commit],
  );

  const newChat = useCallback(() => {
    const id = newId();
    setActiveId(id);
    return id;
  }, []);

  const select = useCallback((id: string) => setActiveId(id), []);

  const rename = useCallback(
    (id: string, title: string) => patch(id, (c) => ({ ...c, title: title.trim() || c.title })),
    [patch],
  );

  const remove = useCallback(
    (id: string) => {
      commit(listRef.current.filter((c) => c.id !== id));
      setActiveId((cur) => (cur === id ? newId() : cur));
    },
    [commit],
  );

  const clearAll = useCallback(() => {
    commit([]);
    setActiveId(newId());
  }, [commit]);

  const appendMessage = useCallback(
    (id: string, m: Message) => {
      const now = Date.now();
      const list = listRef.current;
      if (list.some((c) => c.id === id)) {
        commit(list.map((c) => (c.id === id ? { ...c, updatedAt: now, messages: [...c.messages, m] } : c)));
      } else if (m.role === "user") {
        // First question of a draft chat. (An assistant reply for a chat deleted
        // mid-request is dropped rather than resurrecting the chat.)
        commit([{ id, title: titleFrom(m.content), createdAt: now, updatedAt: now, messages: [m] }, ...list]);
      }
    },
    [commit],
  );

  const updateMessage = useCallback(
    (id: string, msgId: string, change: Partial<Message>) =>
      patch(id, (c) => ({
        ...c,
        messages: c.messages.map((m) => (m.id === msgId ? { ...m, ...change } : m)),
      })),
    [patch],
  );

  const removeMessage = useCallback(
    (id: string, msgId: string) =>
      patch(id, (c) => ({ ...c, messages: c.messages.filter((m) => m.id !== msgId) })),
    [patch],
  );

  /** Current messages for a chat, read from the latest list (safe in async code). */
  const messagesOf = useCallback(
    (id: string): Message[] => listRef.current.find((c) => c.id === id)?.messages ?? [],
    [],
  );

  const dismissNotice = useCallback(() => setStorageNotice(null), []);

  const active = useMemo<Conversation>(
    () =>
      conversations.find((c) => c.id === activeId) ?? {
        id: activeId,
        title: "New chat",
        createdAt: 0,
        updatedAt: 0,
        messages: [],
      },
    [conversations, activeId],
  );

  return {
    conversations,
    active,
    newChat,
    select,
    rename,
    remove,
    clearAll,
    appendMessage,
    updateMessage,
    removeMessage,
    messagesOf,
    storageNotice,
    dismissNotice,
  };
}
