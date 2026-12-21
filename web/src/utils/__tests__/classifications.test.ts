import { describe, expect, it } from "vitest";
import type { FaceDemographics, TagOccurrenceSpan } from "../../types";
import {
  attireBadgeMeta,
  classifyObservationTag,
  filterTagOccurrences,
  formatDemographicsBadge,
  sortedProbabilityEntries,
} from "../classifications";

describe("Stage 1 Classifications & Observations UI helpers", () => {
  it("formats demographic summary badges cleanly", () => {
    const demo: FaceDemographics = {
      gender: "female",
      gender_score: 0.94,
      age: 26,
      age_bracket: "20-29",
      apparent_race: "Latino_Hispanic",
      race_score: 0.72,
      sample_count: 8,
    };
    expect(formatDemographicsBadge(demo)).toBe("Female · ~26y · Latino/Hispanic");
    expect(formatDemographicsBadge(null)).toBe("");
  });

  it("maps read-only attire states to distinct UI badge metadata", () => {
    expect(attireBadgeMeta("clothed").label).toBe("Clothed");
    expect(attireBadgeMeta("partially_clothed").label).toBe("Partially Clothed");
    expect(attireBadgeMeta("naked").label).toBe("Naked");
    expect(attireBadgeMeta("unknown").label).toBe("Unclassified");
  });

  it("sorts and limits probability distributions descending", () => {
    const entries = sortedProbabilityEntries(
      { White: 0.12, East_Asian: 0.76, Southeast_Asian: 0.12, Zero: 0 },
      2,
    );
    expect(entries).toHaveLength(2);
    expect(entries[0]).toEqual({ label: "East/Asian", prob: 0.76 });
  });

  it("classifies and filters searchable observation tags by category and query", () => {
    const tags: TagOccurrenceSpan[] = [
      { tag: "clothed", total_frames: 120, spans: [] },
      { tag: "naked", total_frames: 30, spans: [] },
      { tag: "stomach:exposed", total_frames: 45, spans: [] },
      { tag: "clothes:dress", total_frames: 90, spans: [] },
      { tag: "gender:female", total_frames: 150, spans: [] },
    ];

    expect(classifyObservationTag("naked")).toBe("attire");
    expect(classifyObservationTag("stomach:exposed")).toBe("body");
    expect(classifyObservationTag("clothes:dress")).toBe("clothes");
    expect(classifyObservationTag("gender:female")).toBe("demographics");

    expect(filterTagOccurrences(tags, "", "attire").map((t) => t.tag)).toEqual([
      "clothed",
      "naked",
    ]);
    expect(filterTagOccurrences(tags, "stomach", "all").map((t) => t.tag)).toEqual([
      "stomach:exposed",
    ]);
  });
});
