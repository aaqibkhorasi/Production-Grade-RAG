import { describe, expect, it, vi, afterEach } from "vitest";
import { parseSSE } from "./sse";
import { streamQuery, StreamError, type StreamHandlers } from "./api";

function streamOf(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(c) {
      for (const ch of chunks) c.enqueue(enc.encode(ch));
      c.close();
    },
  });
}

function handlers() {
  const calls: string[] = [];
  const h: StreamHandlers = {
    onProgress: (s) => calls.push(`progress:${s}`),
    onCitations: (c) => calls.push(`citations:${c.length}`),
    onToken: (t) => calls.push(`token:${t}`),
    onGrounded: (g) => calls.push(`grounded:${g}`),
    onConfidence: (c) => calls.push(`confidence:${c.tier}`),
    onTrace: (id) => calls.push(`trace:${id}`),
  };
  return { calls, h };
}

const ev = (name: string, data: unknown) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;

afterEach(() => vi.unstubAllGlobals());

describe("parseSSE", () => {
  it("parses events split across chunk boundaries", async () => {
    const full = ev("token", { text: "héllo" }) + ev("done", {});
    const bytes = new TextEncoder().encode(full);
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        for (let i = 0; i < bytes.length; i += 3) c.enqueue(bytes.slice(i, i + 3));
        c.close();
      },
    });
    const out = [];
    for await (const e of parseSSE(body)) out.push(e);
    expect(out).toEqual([
      { event: "token", data: { text: "héllo" } },
      { event: "done", data: {} },
    ]);
  });
});

describe("streamQuery", () => {
  it("dispatches progress, citations, tokens, grounded, confidence, trace in order", async () => {
    const body = streamOf([
      ev("progress", { step: "retrieve" }),
      ev("citations", { citations: [{ source_doc: "a" }] }),
      ev("token", { text: "Hi" }),
      ev("token", { text: " there" }),
      ev("grounded", { grounded: true }),
      ev("confidence", { tier: "strong", label: "x", reasons: [] }),
      ev("trace", { trace_id: "t1" }),
      ev("mystery", { x: 1 }),
      ev("done", {}),
    ]);
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body, { status: 200 })));
    const { calls, h } = handlers();
    await streamQuery("q", [], h);
    expect(calls).toEqual([
      "progress:retrieve",
      "citations:1",
      "token:Hi",
      "token: there",
      "grounded:true",
      "confidence:strong",
      "trace:t1",
    ]);
  });

  it("throws StreamError when the stream ends without done", async () => {
    const body = streamOf([ev("token", { text: "Hi" })]);
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body, { status: 200 })));
    await expect(streamQuery("q", [], handlers().h)).rejects.toBeInstanceOf(StreamError);
  });

  it("throws StreamError on HTTP 500", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("boom", { status: 500 })));
    await expect(streamQuery("q", [], handlers().h)).rejects.toBeInstanceOf(StreamError);
  });

  it("throws StreamError on network failure", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fail")));
    await expect(streamQuery("q", [], handlers().h)).rejects.toBeInstanceOf(StreamError);
  });
});
