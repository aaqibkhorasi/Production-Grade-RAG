import type { Conversation } from "./types";

export const STORAGE_KEY = "sba-chat:v1";
export const CORRUPT_KEY = "sba-chat:corrupt";
export const MAX_CONVERSATIONS = 50;

const TITLE_MAX = 60;

export function titleFrom(question: string): string {
  const q = question.trim();
  return q.length > TITLE_MAX ? q.slice(0, TITLE_MAX).trimEnd() + "…" : q;
}

function isMessage(m: unknown): boolean {
  if (typeof m !== "object" || m === null) return false;
  const o = m as Record<string, unknown>;
  return (
    typeof o.id === "string" &&
    (o.role === "user" || o.role === "assistant") &&
    typeof o.content === "string"
  );
}

function isConversation(c: unknown): c is Conversation {
  if (typeof c !== "object" || c === null) return false;
  const o = c as Record<string, unknown>;
  return (
    typeof o.id === "string" &&
    typeof o.title === "string" &&
    typeof o.createdAt === "number" &&
    typeof o.updatedAt === "number" &&
    Array.isArray(o.messages) &&
    o.messages.every(isMessage)
  );
}

const newestFirst = (a: Conversation, b: Conversation) => b.updatedAt - a.updatedAt;

function quarantine(raw: string): void {
  try {
    localStorage.setItem(CORRUPT_KEY, raw);
  } catch {
    // Backup failed: leave the original in place rather than discard it.
    return;
  }
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

/**
 * Loads saved chats. `quarantined` is true when the stored value was
 * unparseable or wrong-shaped (whether or not the backup copy succeeded).
 */
export function loadConversationsWithStatus(): { conversations: Conversation[]; quarantined: boolean } {
  let raw: string | null;
  try {
    raw = localStorage.getItem(STORAGE_KEY);
  } catch {
    return { conversations: [], quarantined: false };
  }
  if (raw === null) return { conversations: [], quarantined: false };
  try {
    const parsed: unknown = JSON.parse(raw);
    if (Array.isArray(parsed) && parsed.every(isConversation)) {
      return { conversations: [...parsed].sort(newestFirst), quarantined: false };
    }
  } catch {
    // fall through to quarantine
  }
  quarantine(raw);
  return { conversations: [], quarantined: true };
}

export function loadConversations(): Conversation[] {
  return loadConversationsWithStatus().conversations;
}

export function saveConversations(list: Conversation[]): { evicted: number; saved: boolean } {
  const sorted = [...list].sort(newestFirst);
  let kept = sorted.slice(0, MAX_CONVERSATIONS);
  let evicted = sorted.length - kept.length;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(kept));
    return { evicted, saved: true };
  } catch {
    // Quota (or storage unavailable): drop the oldest once and retry once.
  }
  if (kept.length > 1) {
    kept = kept.slice(0, -1);
    evicted += 1;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(kept));
      return { evicted, saved: true };
    } catch {
      // fall through
    }
  }
  return { evicted: 0, saved: false };
}
