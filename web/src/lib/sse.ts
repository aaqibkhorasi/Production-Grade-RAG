export type SSEEvent = { event: string; data: unknown };

function parseBlock(block: string): SSEEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith(":")) continue;
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  if (data.length === 0) return null;
  try {
    return { event, data: JSON.parse(data.join("\n")) };
  } catch {
    return null;
  }
}

/** Parses an SSE byte stream into events; tolerates events split across chunks. */
export async function* parseSSE(body: ReadableStream<Uint8Array>): AsyncGenerator<SSEEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1) {
        const parsed = parseBlock(buf.slice(0, idx));
        buf = buf.slice(idx + 2);
        if (parsed) yield parsed;
      }
    }
    buf += decoder.decode();
    if (buf.trim()) {
      const parsed = parseBlock(buf);
      if (parsed) yield parsed;
    }
  } finally {
    reader.releaseLock();
  }
}
