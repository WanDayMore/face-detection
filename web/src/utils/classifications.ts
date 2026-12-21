import type { AttireState, FaceDemographics, TagOccurrenceSpan } from "../types";

export function formatDemographicsBadge(demo: FaceDemographics | null | undefined): string {
  if (!demo) return "";
  const parts: string[] = [];
  if (demo.gender === "female") parts.push("Female");
  else if (demo.gender === "male") parts.push("Male");

  if (demo.age != null) {
    parts.push(`~${demo.age}y`);
  } else if (demo.age_bracket) {
    parts.push(`${demo.age_bracket}y`);
  }

  if (demo.apparent_race) {
    parts.push(demo.apparent_race.replace(/_/g, "/"));
  }
  return parts.join(" · ");
}

export function attireBadgeMeta(state: AttireState | null | undefined): {
  label: string;
  colorHex: string;
  pillClass: string;
} {
  switch (state) {
    case "clothed":
      return {
        label: "Clothed",
        colorHex: "#10b981",
        pillClass: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
      };
    case "partially_clothed":
      return {
        label: "Partially Clothed",
        colorHex: "#f59e0b",
        pillClass: "bg-amber-500/15 text-amber-300 border-amber-500/40",
      };
    case "naked":
      return {
        label: "Naked",
        colorHex: "#f43f5e",
        pillClass: "bg-rose-500/15 text-rose-300 border-rose-500/40",
      };
    default:
      return {
        label: "Unclassified",
        colorHex: "#64748b",
        pillClass: "bg-slate-800 text-slate-400 border-slate-700",
      };
  }
}

export function sortedProbabilityEntries(
  probs: Record<string, number> | undefined,
  limit = 7,
): Array<{ label: string; prob: number }> {
  if (!probs) return [];
  return Object.entries(probs)
    .filter(([, p]) => typeof p === "number" && p > 0)
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([label, prob]) => ({ label: label.replace(/_/g, "/"), prob }));
}

export type ObservationTagCategory = "all" | "attire" | "body" | "clothes" | "demographics";

export function classifyObservationTag(tag: string): Exclude<ObservationTagCategory, "all"> {
  if (
    tag === "clothed" ||
    tag === "partially_clothed" ||
    tag === "naked" ||
    tag.startsWith("region:")
  ) {
    return "attire";
  }
  if (tag.startsWith("clothes:")) {
    return "clothes";
  }
  if (tag.startsWith("gender:") || tag.startsWith("age:") || tag.startsWith("race:")) {
    return "demographics";
  }
  return "body";
}

export function filterTagOccurrences(
  tagIndex: TagOccurrenceSpan[],
  query: string,
  category: ObservationTagCategory,
): TagOccurrenceSpan[] {
  const q = query.trim().toLowerCase();
  return tagIndex.filter((item) => {
    if (category !== "all" && classifyObservationTag(item.tag) !== category) {
      return false;
    }
    if (q && !item.tag.toLowerCase().includes(q)) {
      return false;
    }
    return true;
  });
}
