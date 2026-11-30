import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CORRUPT_KEY, MAX_CONVERSATIONS, STORAGE_KEY, loadConversations, loadConversationsWithStatus, saveConversations, titleFrom } from "./storage";
import type { Conversation } from "./types";

const conv = (id: string, updatedAt: number): Conversation => ({
  id,
  title: `t${id}`,
  createdAt: updatedAt,
  updatedAt,
  messages: [{ id: `m${id}`, role: "user", content: "hi" }],
});

beforeEach(() => localStorage.clear());
afterEach(() => vi.restoreAllMocks());

describe("storage", () => {
  it("round-trips conversations", () => {
    const list = [conv("a", 2), conv("b", 1)];
    expect(saveConversations(list)).toEqual({ evicted: 0, saved: true });
    expect(loadConversations()).toEqual(list);
  });

  it("returns newest updatedAt first", () => {
    saveConversations([conv("old", 1), conv("new", 5)]);
    expect(loadConversations().map((c) => c.id)).toEqual(["new", "old"]);
  });

  it("keeps only the 50 most recently updated", () => {
    const list = Array.from({ length: 53 }, (_, i) => conv(String(i), i));
    expect(saveConversations(list)).toEqual({ evicted: 3, saved: true });
    const loaded = loadConversations();
    expect(loaded).toHaveLength(MAX_CONVERSATIONS);
    expect(loaded[0].id).toBe("52");
    expect(loaded.at(-1)?.id).toBe("3");
  });

  it("moves an unparseable store to sba-chat:corrupt and starts empty", () => {
    localStorage.setItem(STORAGE_KEY, "{not json");
    expect(loadConversations()).toEqual([]);
    expect(localStorage.getItem(CORRUPT_KEY)).toBe("{not json");
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  it.each([["an object", '{"a":1}'], ["wrong element shape", '[{"id":1}]'], ["null element", "[null]"]])(
    "treats valid JSON of the wrong shape (%s) as corrupt",
    (_n, raw) => {
      localStorage.setItem(STORAGE_KEY, raw);
      expect(loadConversations()).toEqual([]);
      expect(localStorage.getItem(CORRUPT_KEY)).toBe(raw);
    },
  );

  it("on QuotaExceededError evicts the oldest and retries once, reporting evicted count", () => {
    const real = Storage.prototype.setItem;
    let calls = 0;
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (this: Storage, k: string, v: string) {
      calls += 1;
      if (calls === 1) throw new DOMException("full", "QuotaExceededError");
      real.call(this, k, v);
    });
    expect(saveConversations([conv("a", 3), conv("b", 2), conv("c", 1)])).toEqual({ evicted: 1, saved: true });
    expect(loadConversations().map((c) => c.id)).toEqual(["a", "b"]);
  });

  it("reports saved: false when storage stays full", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("full", "QuotaExceededError");
    });
    expect(saveConversations([conv("a", 2), conv("b", 1)])).toEqual({ evicted: 0, saved: false });
    expect(saveConversations([conv("a", 1)])).toEqual({ evicted: 0, saved: false });
  });

  it("keeps the original data when the corrupt backup cannot be written", () => {
    localStorage.setItem(STORAGE_KEY, "{not json");
    const real = Storage.prototype.setItem;
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (this: Storage, k: string, v: string) {
      if (k === CORRUPT_KEY) throw new DOMException("full", "QuotaExceededError");
      real.call(this, k, v);
    });
    expect(loadConversations()).toEqual([]);
    expect(localStorage.getItem(STORAGE_KEY)).toBe("{not json");
  });

  it("returns [] when localStorage is unavailable", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("denied");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("denied");
    });
    expect(loadConversations()).toEqual([]);
    expect(saveConversations([conv("a", 1)])).toEqual({ evicted: 0, saved: false });
  });

  it("reports quarantined for unparseable or wrong-shaped data, even if the backup fails", () => {
    expect(loadConversationsWithStatus()).toEqual({ conversations: [], quarantined: false });
    localStorage.setItem(STORAGE_KEY, "{not json");
    expect(loadConversationsWithStatus()).toEqual({ conversations: [], quarantined: true });
    localStorage.setItem(STORAGE_KEY, JSON.stringify([{ id: 1 }]));
    expect(loadConversationsWithStatus().quarantined).toBe(true);
    localStorage.setItem(STORAGE_KEY, "{not json");
    const spy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("full");
    });
    expect(loadConversationsWithStatus().quarantined).toBe(true);
    spy.mockRestore();
    localStorage.setItem(STORAGE_KEY, JSON.stringify([]));
    expect(loadConversationsWithStatus().quarantined).toBe(false);
  });

  it("titleFrom truncates at 60 chars with an ellipsis", () => {
    expect(titleFrom("  short  ")).toBe("short");
    expect(titleFrom("x".repeat(60))).toBe("x".repeat(60));
    expect(titleFrom("x".repeat(61))).toBe("x".repeat(60) + "…");
  });
});
