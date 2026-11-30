import { useCallback, useEffect, useRef, useState } from "react";
import { ERROR_MESSAGE, PROGRESS_LABELS } from "../copy";
import { streamQuery } from "../lib/api";
import { toApiHistory } from "../lib/history";
import type { ApiHistory, Message } from "../lib/types";
import { newId, type ConversationsStore } from "./useConversations";

export type Streaming = { conversationId: string; message: Message };

type Store = Pick<ConversationsStore, "appendMessage" | "removeMessage" | "messagesOf">;

/**
 * Sends questions for one conversation and streams the answer. The in-flight
 * answer lives here, not in storage: it is saved once, either complete or as
 * an error, so partial text is never stored as a real answer.
 */
export function useChat(conversationId: string, store: Store) {
  const { appendMessage, removeMessage, messagesOf } = store;
  const [inFlight, setInFlight] = useState(false);
  const [steps, setSteps] = useState<string[]>([]);
  const [streaming, setStreaming] = useState<Streaming | null>(null);
  const busy = useRef(false);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => () => controllerRef.current?.abort(), []);

  const run = useCallback(
    async (id: string, question: string, history: ApiHistory[]) => {
      busy.current = true;
      setInFlight(true);
      setSteps([]);
      const controller = new AbortController();
      controllerRef.current = controller;
      const answer: Message = { id: newId(), role: "assistant", content: "" };
      const show = () => setStreaming({ conversationId: id, message: { ...answer } });
      show();
      try {
        await streamQuery(
          question,
          history,
          {
            onProgress: (step) => {
              if (step in PROGRESS_LABELS) setSteps((s) => [...s, step]);
            },
            onCitations: (c) => {
              answer.citations = c;
            },
            onToken: (t) => {
              answer.content += t;
              show();
            },
            onGrounded: (g) => {
              answer.grounded = g;
            },
            onConfidence: (c) => {
              answer.confidence = c;
            },
            onTrace: (traceId) => {
              answer.traceId = traceId;
            },
          },
          controller.signal,
        );
        appendMessage(id, answer);
      } catch (err) {
        if (controller.signal.aborted) return; // unmounted: nothing to show
        console.error(err);
        appendMessage(id, { id: answer.id, role: "assistant", content: ERROR_MESSAGE, error: true });
      } finally {
        if (controllerRef.current === controller) controllerRef.current = null;
        busy.current = false;
        setInFlight(false);
        setSteps([]);
        setStreaming(null);
      }
    },
    [appendMessage],
  );

  const send = useCallback(
    async (question: string) => {
      const q = question.trim();
      if (!q || busy.current) return;
      const history = toApiHistory(messagesOf(conversationId));
      appendMessage(conversationId, { id: newId(), role: "user", content: q });
      await run(conversationId, q, history);
    },
    [conversationId, appendMessage, messagesOf, run],
  );

  /** Re-sends the question behind a trailing error, with the history before it. */
  const retry = useCallback(() => {
    if (busy.current) return;
    const messages = messagesOf(conversationId);
    const failed = messages.at(-1);
    const question = messages.at(-2);
    if (!failed?.error || question?.role !== "user") return;
    removeMessage(conversationId, failed.id);
    void run(conversationId, question.content, toApiHistory(messages.slice(0, -2)));
  }, [conversationId, messagesOf, removeMessage, run]);

  return { send, retry, inFlight, steps, streaming };
}
