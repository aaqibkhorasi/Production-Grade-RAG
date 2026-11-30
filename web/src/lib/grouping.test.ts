import { describe, expect, it } from "vitest";
import { groupByDate } from "./grouping";
import type { Conversation } from "./types";

const c = (id: string, updatedAt: number): Conversation => ({ id, title: id, createdAt: updatedAt, updatedAt, messages: [] });

describe("groupByDate", () => {
  const now = new Date(2026, 10, 30, 15, 0).getTime();
  const day = (offset: number, h = 12) => new Date(2026, 10, 30 + offset, h).getTime();

  it("groups into Today / Last 7 days / Older, omitting empty groups", () => {
    const list = [c("old", day(-20)), c("today-early", day(0, 0)), c("week", day(-3)), c("edge", day(-7, 0)), c("justOut", day(-8, 23))];
    const g = groupByDate(list, now);
    expect(g.map((x) => x.label)).toEqual(["Today", "Last 7 days", "Older"]);
    expect(g[0].items.map((i) => i.id)).toEqual(["today-early"]);
    expect(g[1].items.map((i) => i.id)).toEqual(["week", "edge"]);
    expect(g[2].items.map((i) => i.id)).toEqual(["justOut", "old"]);
  });

  it("omits empty groups and handles empty input", () => {
    expect(groupByDate([], now)).toEqual([]);
    expect(groupByDate([c("a", day(0))], now).map((x) => x.label)).toEqual(["Today"]);
  });
});
