import type { Conversation } from "./types";

export type GroupLabel = "Today" | "Last 7 days" | "Older";

export function groupByDate(
  list: Conversation[],
  now: number,
): { label: GroupLabel; items: Conversation[] }[] {
  const d = new Date(now);
  const todayStart = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const weekStart = new Date(d.getFullYear(), d.getMonth(), d.getDate() - 7).getTime();

  const groups: Record<GroupLabel, Conversation[]> = { Today: [], "Last 7 days": [], Older: [] };
  for (const c of [...list].sort((a, b) => b.updatedAt - a.updatedAt)) {
    if (c.updatedAt >= todayStart) groups.Today.push(c);
    else if (c.updatedAt >= weekStart) groups["Last 7 days"].push(c);
    else groups.Older.push(c);
  }
  return (["Today", "Last 7 days", "Older"] as const)
    .filter((label) => groups[label].length > 0)
    .map((label) => ({ label, items: groups[label] }));
}
