import { describe, expect, it } from "vitest";
import { toApiHistory } from "./history";
import type { Message } from "./types";

describe("toApiHistory", () => {
  it("keeps the last 6, skips error messages, maps roles", () => {
    const msgs: Message[] = Array.from({ length: 8 }, (_, i) => ({
      id: String(i),
      role: i % 2 === 0 ? "user" : "assistant",
      content: `m${i}`,
    }));
    msgs[7] = { ...msgs[7], error: true };
    expect(toApiHistory(msgs)).toEqual([
      { role: "ai", content: "m1" },
      { role: "human", content: "m2" },
      { role: "ai", content: "m3" },
      { role: "human", content: "m4" },
      { role: "ai", content: "m5" },
      { role: "human", content: "m6" },
    ]);
  });
});
