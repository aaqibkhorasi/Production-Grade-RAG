import type { ApiHistory, Message } from "./types";

const MAX_HISTORY = 6;

export function toApiHistory(messages: Message[]): ApiHistory[] {
  return messages
    .filter((m) => !m.error)
    .slice(-MAX_HISTORY)
    .map((m) => ({ role: m.role === "user" ? "human" : "ai", content: m.content }));
}
