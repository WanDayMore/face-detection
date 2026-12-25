"""Project-wide & per-track observational classification aggregator (`ProjectObservationsReport`).

Aggregates read-only demographic distributions, attire/nudity state time-spans (`clothed`, `partially_clothed`,
`naked`), body-part visibility/exposure ratios (`hands`, `stomach`, `torso`, `feet`), wardrobe inventories,
and a searchable tag timeline index dynamically over non-destructive `TrackEditFile` edits.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal

from face_pipeline.storage.schemas import (
    AttireSpan,
    AttireState,
    BodyPartSummaryStat,
    ClothingSummaryStat,
    FaceDemographics,
    ProjectObservationsReport,
    TagOccurrenceSpan,
    TrackEditFile,
    TrackObservationProfile,
    TracksIndex,
    TrackSpan,
)

from .demographics import age_to_bracket
from .edits import TrackResolver, iter_chunk_records

_ATTIRE_PRIORITY: dict[str, int] = {
    "naked": 3,
    "partially_clothed": 2,
    "clothed": 1,
    "unknown": 0,
}


def merge_face_demographics(samples: list[FaceDemographics]) -> FaceDemographics | None:
    """Combine demographic snapshots (including across merged raw tracks) weighted by `sample_count`."""
    if not samples:
        return None
    if len(samples) == 1:
        return samples[0]

    # Pick latest converged snapshot per distinct monotonic chain, or weight across snapshots
    latest = max(samples, key=lambda d: d.sample_count)
    g_acc: dict[str, float] = defaultdict(float)
    ab_acc: dict[str, float] = defaultdict(float)
    r_acc: dict[str, float] = defaultdict(float)
    age_sum = 0.0
    age_w = 0.0

    # Use tail snapshots when sample_count increases monotonically, while preserving merged-track votes
    for s in samples:
        w = float(max(1, s.sample_count))
        if s.gender_probs:
            for k, v in s.gender_probs.items():
                g_acc[k] += w * float(v)
        elif s.gender != "unknown":
            g_acc[s.gender] += w * max(0.5, float(s.gender_score))

        if s.age is not None:
            age_sum += w * float(s.age)
            age_w += w

        if s.age_bracket_probs:
            for k, v in s.age_bracket_probs.items():
                ab_acc[k] += w * float(v)
        elif s.age_bracket:
            ab_acc[s.age_bracket] += w

        if s.race_probs:
            for k, v in s.race_probs.items():
                r_acc[k] += w * float(v)
        elif s.apparent_race:
            r_acc[s.apparent_race] += w * float(s.race_score or 0.6)

    gender: Literal["female", "male", "unknown"] = latest.gender
    gender_score = latest.gender_score
    gender_probs: dict[str, float] = {}
    g_tot = sum(g_acc.values())
    if g_tot > 1e-9:
        gender_probs = {k: round(v / g_tot, 4) for k, v in sorted(g_acc.items(), key=lambda kv: -kv[1])}
        top_g = max(gender_probs.items(), key=lambda kv: kv[1])
        if top_g[0] in ("female", "male"):
            gender = top_g[0]  # type: ignore[assignment]
            gender_score = top_g[1]

    age_val = round(age_sum / age_w) if age_w > 1e-9 else latest.age
    age_bracket: str | None = latest.age_bracket
    age_bracket_probs: dict[str, float] = {}
    ab_tot = sum(ab_acc.values())
    if ab_tot > 1e-9:
        age_bracket_probs = {k: round(v / ab_tot, 4) for k, v in ab_acc.items() if (v / ab_tot) >= 0.005}
        age_bracket = max(age_bracket_probs.items(), key=lambda kv: kv[1])[0]
    elif age_val is not None and age_bracket is None:
        age_bracket = age_to_bracket(age_val)

    apparent_race: str | None = latest.apparent_race
    race_score: float | None = latest.race_score
    race_probs: dict[str, float] = {}
    r_tot = sum(r_acc.values())
    if r_tot > 1e-9:
        race_probs = {
            k: round(v / r_tot, 4)
            for k, v in sorted(r_acc.items(), key=lambda kv: -kv[1])
            if (v / r_tot) >= 0.005
        }
        top_r = max(race_probs.items(), key=lambda kv: kv[1])
        if top_r[1] >= 0.25:
            apparent_race = top_r[0]
            race_score = top_r[1]

    return FaceDemographics(
        gender=gender,
        gender_score=gender_score,
        gender_probs=gender_probs,
        age=age_val,
        age_bracket=age_bracket,
        age_bracket_probs=age_bracket_probs,
        apparent_race=apparent_race,
        race_score=race_score,
        race_probs=race_probs,
        sample_count=latest.sample_count,
    )


def _canonical_body_group(kind: str) -> str:
    if kind in ("hand_left", "hand_right", "hand"):
        return "hands"
    if kind in ("foot_left", "foot_right", "feet"):
        return "feet"
    if kind in ("arm",):
        return "arms"
    if kind in ("leg",):
        return "legs"
    return kind


def _build_attire_spans(
    events: list[tuple[int, float, AttireState, set[str]]],
    max_gap_frames: int,
) -> list[AttireSpan]:
    if not events:
        return []
    events_sorted = sorted(events, key=lambda x: x[0])
    spans: list[AttireSpan] = []
    cur_start_f, cur_start_t, cur_state, cur_tags = (
        events_sorted[0][0],
        events_sorted[0][1],
        events_sorted[0][2],
        set(events_sorted[0][3]),
    )
    prev_f, prev_t = cur_start_f, cur_start_t
    count = 1
    for fidx, pts, st, tset in events_sorted[1:]:
        if st != cur_state or (fidx - prev_f) > max_gap_frames:
            spans.append(
                AttireSpan(
                    state=cur_state,
                    start_frame=cur_start_f,
                    end_frame=prev_f,
                    start_sec=round(cur_start_t, 3),
                    end_sec=round(prev_t, 3),
                    frame_count=count,
                    tags=sorted(cur_tags),
                )
            )
            cur_start_f, cur_start_t, cur_state, cur_tags = fidx, pts, st, set(tset)
            count = 1
        else:
            count += 1
            cur_tags.update(tset)
        prev_f, prev_t = fidx, pts
    spans.append(
        AttireSpan(
            state=cur_state,
            start_frame=cur_start_f,
            end_frame=prev_f,
            start_sec=round(cur_start_t, 3),
            end_sec=round(prev_t, 3),
            frame_count=count,
            tags=sorted(cur_tags),
        )
    )
    return spans


def _build_tag_spans(frames: list[tuple[int, float]], max_gap_frames: int) -> list[TrackSpan]:
    if not frames:
        return []
    ordered = sorted(frames, key=lambda x: x[0])
    spans: list[TrackSpan] = []
    s_f, s_t = ordered[0]
    p_f, p_t = s_f, s_t
    cnt = 1
    for fidx, pts in ordered[1:]:
        if fidx == p_f:
            continue
        if (fidx - p_f) > max_gap_frames:
            spans.append(
                TrackSpan(
                    start_frame=s_f,
                    end_frame=p_f,
                    start_sec=round(s_t, 3),
                    end_sec=round(p_t, 3),
                    frame_count=cnt,
                )
            )
            s_f, s_t = fidx, pts
            cnt = 1
        else:
            cnt += 1
        p_f, p_t = fidx, pts
    spans.append(
        TrackSpan(
            start_frame=s_f,
            end_frame=p_f,
            start_sec=round(s_t, 3),
            end_sec=round(p_t, 3),
            frame_count=cnt,
        )
    )
    return spans


def build_observations_report_from_chunks(
    project_id: str,
    chunk_paths: list[Path],
    tracks_index: TracksIndex,
    edits: TrackEditFile | None = None,
) -> ProjectObservationsReport:
    """Build structured read-only `ProjectObservationsReport` from Stage 1 chunks + non-destructive edits."""
    resolver = TrackResolver(edits)
    fps = tracks_index.fps if tracks_index.fps > 0 else 30.0
    max_gap_frames = max(6, round(fps * 0.6))

    # Per-track accumulators
    track_demos: dict[int, list[FaceDemographics]] = defaultdict(list)
    track_attire_events: dict[int, list[tuple[int, float, AttireState, set[str]]]] = defaultdict(list)
    track_attire_counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    track_body_frames: dict[int, dict[str, dict[str, float | int | set[int]]]] = defaultdict(dict)
    track_cloth_frames: dict[int, dict[str, dict[str, float | int | set[int]]]] = defaultdict(dict)
    track_tags_set: dict[int, set[str]] = defaultdict(set)

    # Scene-wide accumulators
    scene_attire_events: list[tuple[int, float, AttireState, set[str]]] = []
    scene_attire_counts: dict[str, int] = defaultdict(int)
    scene_body_frames: dict[str, dict[str, float | int | set[int]]] = {}
    scene_cloth_frames: dict[str, dict[str, float | int | set[int]]] = {}
    tag_to_frames: dict[str, list[tuple[int, float]]] = defaultdict(list)

    def _record_body_stat(
        bucket: dict[str, dict[str, float | int | set[int]]],
        group: str,
        fidx: int,
        exposure: str,
        score: float,
    ) -> None:
        entry = bucket.get(group)
        if entry is None:
            entry = {
                "frames": set(),
                "covered": set(),
                "exposed": set(),
                "best_frame": fidx,
                "best_score": score,
            }
            bucket[group] = entry
        frames_set: set[int] = entry["frames"]  # type: ignore[assignment]
        frames_set.add(fidx)
        if exposure == "covered":
            entry["covered"].add(fidx)  # type: ignore[union-attr]
        elif exposure == "exposed":
            entry["exposed"].add(fidx)  # type: ignore[union-attr]
        if score > float(entry["best_score"]):  # type: ignore[arg-type]
            entry["best_score"] = score
            entry["best_frame"] = fidx

    def _record_cloth_stat(
        bucket: dict[str, dict[str, float | int | set[int]]],
        cat: str,
        fidx: int,
        area_ratio: float,
        score: float,
    ) -> None:
        entry = bucket.get(cat)
        if entry is None:
            entry = {
                "frames": set(),
                "area_sum": 0.0,
                "count": 0,
                "first_frame": fidx,
                "best_frame": fidx,
                "best_metric": score * max(0.001, area_ratio),
            }
            bucket[cat] = entry
        entry["frames"].add(fidx)  # type: ignore[union-attr]
        entry["area_sum"] = float(entry["area_sum"]) + area_ratio  # type: ignore[arg-type]
        entry["count"] = int(entry["count"]) + 1  # type: ignore[arg-type]
        if fidx < int(entry["first_frame"]):  # type: ignore[arg-type]
            entry["first_frame"] = fidx
        metric = score * max(0.001, area_ratio)
        if metric > float(entry["best_metric"]):  # type: ignore[arg-type]
            entry["best_metric"] = metric
            entry["best_frame"] = fidx

    observed_frame_total = 0
    for raw_rec in iter_chunk_records(chunk_paths):
        rec = resolver.resolve_frame(raw_rec, drop_ignored=False)
        fidx = rec.frame_idx
        pts = rec.pts_sec
        observed_frame_total += 1
        frame_tags: set[str] = set(rec.scene_tags)

        for face in rec.faces:
            tid = face.track_id
            if face.demographics is not None and face.demographics.sample_count > 0:
                track_demos[tid].append(face.demographics)
                if face.demographics.gender != "unknown":
                    g_tag = f"gender:{face.demographics.gender}"
                    frame_tags.add(g_tag)
                    track_tags_set[tid].add(g_tag)
                if face.demographics.age_bracket:
                    a_tag = f"age:{face.demographics.age_bracket}"
                    frame_tags.add(a_tag)
                    track_tags_set[tid].add(a_tag)
                if face.demographics.apparent_race:
                    r_tag = f"race:{face.demographics.apparent_race}"
                    frame_tags.add(r_tag)
                    track_tags_set[tid].add(r_tag)

        for bp in rec.body_parts:
            group = _canonical_body_group(bp.kind)
            _record_body_stat(scene_body_frames, group, fidx, bp.exposure, bp.score)
            frame_tags.add(f"body:{group}")
            if bp.exposure != "unknown":
                frame_tags.add(f"{group}:{bp.exposure}")
            if bp.track_id is not None and not resolver.is_ignored(bp.track_id):
                _record_body_stat(track_body_frames[bp.track_id], group, fidx, bp.exposure, bp.score)
                track_tags_set[bp.track_id].add(f"body:{group}")
                if bp.exposure != "unknown":
                    track_tags_set[bp.track_id].add(f"{group}:{bp.exposure}")

        for cl in rec.clothes:
            _record_cloth_stat(scene_cloth_frames, cl.category, fidx, cl.area_ratio, cl.score)
            frame_tags.add(f"clothes:{cl.category}")
            if cl.track_id is not None and not resolver.is_ignored(cl.track_id):
                _record_cloth_stat(track_cloth_frames[cl.track_id], cl.category, fidx, cl.area_ratio, cl.score)
                track_tags_set[cl.track_id].add(f"clothes:{cl.category}")

        # Per-track and scene-level attire state resolution
        non_ignored_attire = [
            a for a in rec.attire if a.track_id is None or not resolver.is_ignored(a.track_id)
        ]
        per_tid_best: dict[int, tuple[AttireState, set[str]]] = {}
        for a in non_ignored_attire:
            frame_tags.update(a.tags)
            if a.state != "unknown":
                frame_tags.add(a.state)
            if a.track_id is not None:
                track_tags_set[a.track_id].update(a.tags)
                if a.state != "unknown":
                    track_tags_set[a.track_id].add(a.state)
                    prev = per_tid_best.get(a.track_id)
                    if prev is None or _ATTIRE_PRIORITY[a.state] > _ATTIRE_PRIORITY[prev[0]]:
                        per_tid_best[a.track_id] = (a.state, set(a.exposed_regions) | set(a.covered_regions))
                    else:
                        prev[1].update(a.exposed_regions)
                        prev[1].update(a.covered_regions)

        for tid, (st, rtags) in per_tid_best.items():
            track_attire_counts[tid][st] += 1
            track_attire_events[tid].append((fidx, pts, st, rtags))

        known_states = [a for a in non_ignored_attire if a.state != "unknown"]
        if known_states:
            top_scene = max(known_states, key=lambda a: _ATTIRE_PRIORITY[a.state])
            s_regions: set[str] = set()
            for a in known_states:
                s_regions.update(a.exposed_regions)
                s_regions.update(a.covered_regions)
            scene_attire_counts[top_scene.state] += 1
            scene_attire_events.append((fidx, pts, top_scene.state, s_regions))

        for tg in frame_tags:
            tag_to_frames[tg].append((fidx, pts))

    denom_total = max(1, observed_frame_total, tracks_index.total_frames)

    def _compile_body_list(
        bucket: dict[str, dict[str, float | int | set[int]]],
        ref_frames: int,
    ) -> list[BodyPartSummaryStat]:
        out: list[BodyPartSummaryStat] = []
        safe_ref = max(1, ref_frames)
        for group, entry in bucket.items():
            fcount = len(entry["frames"])  # type: ignore[arg-type]
            out.append(
                BodyPartSummaryStat(
                    kind=group,
                    frame_count=fcount,
                    presence_ratio=round(min(1.0, fcount / safe_ref), 4),
                    covered_frames=len(entry["covered"]),  # type: ignore[arg-type]
                    exposed_frames=len(entry["exposed"]),  # type: ignore[arg-type]
                    best_frame=int(entry["best_frame"]),  # type: ignore[arg-type]
                    best_score=round(float(entry["best_score"]), 3),  # type: ignore[arg-type]
                )
            )
        out.sort(key=lambda b: (-b.frame_count, b.kind))
        return out

    def _compile_cloth_list(
        bucket: dict[str, dict[str, float | int | set[int]]],
        ref_frames: int,
    ) -> list[ClothingSummaryStat]:
        out: list[ClothingSummaryStat] = []
        safe_ref = max(1, ref_frames)
        for cat, entry in bucket.items():
            fcount = len(entry["frames"])  # type: ignore[arg-type]
            cnt = max(1, int(entry["count"]))  # type: ignore[arg-type]
            out.append(
                ClothingSummaryStat(
                    category=cat,
                    frame_count=fcount,
                    presence_ratio=round(min(1.0, fcount / safe_ref), 4),
                    mean_area_ratio=round(float(entry["area_sum"]) / cnt, 4),  # type: ignore[arg-type]
                    first_frame=int(entry["first_frame"]),  # type: ignore[arg-type]
                    best_frame=int(entry["best_frame"]),  # type: ignore[arg-type]
                )
            )
        out.sort(key=lambda c: (-c.frame_count, c.category))
        return out

    track_profiles: list[TrackObservationProfile] = []
    for ts in tracks_index.tracks:
        tid = ts.track_id
        demo = merge_face_demographics(track_demos.get(tid, [])) or ts.demographics
        acounts = dict(track_attire_counts.get(tid, {}))
        atot = sum(acounts.values())
        if atot > 0:
            dom_att: AttireState = max(acounts.items(), key=lambda kv: kv[1])[0]  # type: ignore[assignment]
            aratios = {k: round(v / atot, 4) for k, v in acounts.items()}
        else:
            dom_att = "unknown"
            aratios = {}

        track_profiles.append(
            TrackObservationProfile(
                track_id=tid,
                label=ts.label,
                role=ts.role,
                ignored=ts.ignored,
                frame_count=ts.frame_count,
                thumbnail_rel_path=ts.thumbnail_rel_path,
                demographics=demo,
                dominant_attire=dom_att,
                attire_frame_counts=acounts,
                attire_ratios=aratios,
                attire_spans=_build_attire_spans(track_attire_events.get(tid, []), max_gap_frames),
                body_parts=_compile_body_list(track_body_frames.get(tid, {}), ts.frame_count),
                wardrobe=_compile_cloth_list(track_cloth_frames.get(tid, {}), ts.frame_count),
                observed_tags=sorted(track_tags_set.get(tid, set())),
            )
        )

    scene_atot = sum(scene_attire_counts.values())
    if scene_atot > 0:
        dom_scene_att: AttireState = max(scene_attire_counts.items(), key=lambda kv: kv[1])[0]  # type: ignore[assignment]
        scene_aratios = {k: round(v / scene_atot, 4) for k, v in scene_attire_counts.items()}
    else:
        dom_scene_att = "unknown"
        scene_aratios = {}

    tag_index: list[TagOccurrenceSpan] = []
    for tg, flist in sorted(tag_to_frames.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        unique_frames = len({f for f, _ in flist})
        tag_index.append(
            TagOccurrenceSpan(
                tag=tg,
                total_frames=unique_frames,
                spans=_build_tag_spans(flist, max_gap_frames),
            )
        )

    return ProjectObservationsReport(
        project_id=project_id,
        total_frames=tracks_index.total_frames,
        fps=fps,
        dominant_scene_attire=dom_scene_att,
        scene_attire_ratios=scene_aratios,
        scene_attire_spans=_build_attire_spans(scene_attire_events, max_gap_frames),
        tracks=track_profiles,
        scene_wardrobe=_compile_cloth_list(scene_cloth_frames, denom_total),
        scene_body_parts=_compile_body_list(scene_body_frames, denom_total),
        tag_index=tag_index,
        occluders=list(tracks_index.occluders),
    )
