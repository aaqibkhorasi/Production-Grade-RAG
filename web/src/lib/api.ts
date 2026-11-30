import { parseSSE } from "./sse";
import type { ApiHistory, Citation, Confidence, FeedbackReason } from "./types";

export class StreamError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "StreamError";
  }
}

export type StreamHandlers = {
  onProgress(step: string): void;
  onCitations(c: Citation[]): void;
  onToken(t: string): void;
  onGrounded(g: boolean): void;
  onConfidence(c: Confidence): void;
  onTrace(id: string): void;
};

/**
 * Streams an answer. Rejects with StreamError on non-2xx, network failure, a
 * stream that ends without `done`, or an aborted signal (abort is also a
 * StreamError, with the original error as `cause`).
 */
export async function streamQuery(
  question: string,
  history: ApiHistory[],
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  try {
    const res = await fetch("/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
      signal,
    });
    if (!res.ok) throw new StreamError(`Request failed with status ${res.status}`);
    if (!res.body) throw new StreamError("Response has no body");
    let done = false;
    for await (const { event, data } of parseSSE(res.body)) {
      const d = data as Record<string, unknown>;
      switch (event) {
        case "progress":
          handlers.onProgress(d.step as string);
          break;
        case "citations":
          handlers.onCitations(d.citations as Citation[]);
          break;
        case "token":
          handlers.onToken(d.text as string);
          break;
        case "grounded":
          handlers.onGrounded(d.grounded as boolean);
          break;
        case "confidence":
          handlers.onConfidence(d as unknown as Confidence);
          break;
        case "trace":
          handlers.onTrace(d.trace_id as string);
          break;
        case "done":
          done = true;
          break;
      }
    }
    if (!done) throw new StreamError("Stream ended before completion");
  } catch (err) {
    if (err instanceof StreamError) throw err;
    throw new StreamError(err instanceof Error ? err.message : "Network error", { cause: err });
  }
}

export type MetaDocument = {
  source_doc: string;
  title: string;
  effective_date: string;
  url: string;
};

export async function fetchMeta(): Promise<{ documents: MetaDocument[] }> {
  const res = await fetch("/meta");
  if (!res.ok) throw new Error(`Meta request failed with status ${res.status}`);
  return res.json();
}

export async function sendFeedback(
  traceId: string,
  value: 1 | -1,
  reason?: FeedbackReason,
  comment?: string,
): Promise<void> {
  const res = await fetch("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ trace_id: traceId, value, reason, comment }),
  });
  if (!res.ok) throw new Error(`Feedback failed with status ${res.status}`);
}
