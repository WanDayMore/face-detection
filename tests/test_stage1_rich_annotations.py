"""Phase 18 unit, smoke, and integration tests: 106-pt landmarks, demographics, body/clothes/attire observations & API."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import onnx
from fastapi.testclient import TestClient
from onnx import TensorProto, helper

from face_pipeline.config import Stage1Config
from face_pipeline.dfl.exporter import prepare_dfl_workspace
from face_pipeline.models.registry import MODEL_SPECS, ModelRegistry
from face_pipeline.stage1.body_scene_analyzer import (
    NUDENET_V3_LABELS,
    BodySceneAnalyzer,
    NudeNetDetection,
    NudeNetObservationalAnalyzer,
    PersonEnvelope,
    associate_head_to_face_track,
    build_pose_body_parts,
    classify_attire_observation,
    extract_clothes_from_class_map,
)
from face_pipeline.stage1.demographics import (
    FAIRFACE_AGE_BRACKETS,
    FAIRFACE_RACE_LABELS,
    FairFaceClassifier,
    FairFacePrediction,
    TrackDemographicsAggregator,
)
from face_pipeline.stage1.detector import DetectedFace
from face_pipeline.stage1.pipeline import Stage1Runner, draw_frame_annotations
from face_pipeline.storage.schemas import (
    BodyPartAnnotation,
    ClothingAnnotation,
    FrameDetection,
    FrameRecord,
)
from face_pipeline.storage.workspace import WorkspaceManager
from face_pipeline.video import probe_video
from server.app import create_app


def _write_synthetic_fairface_onnx(path: Path) -> Path:
    """Create a tiny valid ONNX model taking `[1, 3, 224, 224]` and outputting `[1, 18]` FairFace logits."""
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 18])

    # Constant 18-dim bias favoring East Asian (idx 3), Female (idx 7+1=8), Age 20-29 (idx 9+3=12)
    logits_vec = np.full((1, 18), -1.5, dtype=np.float32)
    logits_vec[0, 3] = 3.2   # East Asian
    logits_vec[0, 8] = 2.8   # Female
    logits_vec[0, 12] = 2.6  # 20-29
    const_tensor = helper.make_tensor("const_logits", TensorProto.FLOAT, [1, 18], logits_vec.flatten().tolist())

    reduced = helper.make_node("ReduceMean", inputs=["input"], outputs=["mean_val"], keepdims=0)
    zero_mul = helper.make_node("Sub", inputs=["mean_val", "mean_val"], outputs=["zero_scalar"])
    add_node = helper.make_node("Add", inputs=["const_logits", "zero_scalar"], outputs=["logits"])

    graph = helper.make_graph(
        [reduced, zero_mul, add_node],
        "synthetic_fairface",
        [inp],
        [out],
        initializer=[const_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_phase18_registry_specs_and_legacy_jsonl_backward_compatibility(tmp_path: Path):
    for key in ("fairface", "pose_landmarker", "hand_landmarker", "nudenet_detector", "clothes_segmenter"):
        assert key in MODEL_SPECS
        assert MODEL_SPECS[key].stage == "stage1"
        assert MODEL_SPECS[key].optional is True

    # Legacy FrameRecord JSON (no kps_106, demographics, body_parts, clothes, attire, scene_tags)
    legacy_json = (
        '{"frame_idx": 12, "pts_sec": 0.4, "is_scene_cut": false, '
        '"faces": [{"track_id": 1, "bbox": [10, 20, 110, 140], "det_score": 0.95, '
        '"kps": [[35, 55], [75, 55], [55, 80], [40, 105], [70, 105]]}]}'
    )
    rec = FrameRecord.model_validate_json(legacy_json)
    assert rec.frame_idx == 12
    assert rec.faces[0].kps_106 is None
    assert rec.faces[0].demographics is None
    assert rec.body_parts == []
    assert rec.clothes == []
    assert rec.attire == []
    assert rec.scene_tags == []


def test_fairface_onnx_classifier_and_frontality_weighted_aggregator(tmp_path: Path):
    reg = ModelRegistry(tmp_path / "models")
    onnx_path = _write_synthetic_fairface_onnx(tmp_path / "fairface.onnx")
    clf = FairFaceClassifier(reg, device="cpu", auto_download=False, model_path=onnx_path)

    img = np.full((320, 320, 3), 140, dtype=np.uint8)
    frontal_kps = np.array(
        [[120.0, 120.0], [200.0, 120.0], [160.0, 160.0], [132.0, 205.0], [188.0, 205.0]],
        dtype=np.float32,
    )
    pred = clf.predict(img, [100.0, 90.0, 220.0, 240.0], frontal_kps)
    assert pred is not None
    assert np.isclose(float(np.sum(pred.race_probs)), 1.0, atol=1e-4)
    assert FAIRFACE_RACE_LABELS[int(np.argmax(pred.race_probs))] == "East Asian"
    assert FAIRFACE_AGE_BRACKETS[int(np.argmax(pred.age_probs))] == "20-29"

    # Frontality-weighted voting: 3 crisp frontal samples vs 1 blurry extreme-profile outlier
    agg = TrackDemographicsAggregator(interval=10)
    for fidx in (0, 10, 20):
        assert agg.should_sample(1, fidx)
        agg.update(
            track_id=1,
            frame_idx=fidx,
            det_score=0.96,
            kps=frontal_kps,
            fairface_pred=pred,
            genderage_pred=("female", 25),
        )
    assert not agg.should_sample(1, 25)

    # Outlier extreme-profile low-score frame claiming Male, White, 65y
    profile_kps = np.array(
        [[150.0, 120.0], [162.0, 120.0], [185.0, 160.0], [155.0, 205.0], [165.0, 205.0]],
        dtype=np.float32,
    )
    outlier_pred = FairFacePrediction(
        race_probs=np.array([0.90, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01], dtype=np.float32),
        gender_probs=np.array([0.95, 0.05], dtype=np.float32),
        age_probs=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.90, 0.05], dtype=np.float32),
    )
    demo = agg.update(
        track_id=1,
        frame_idx=30,
        det_score=0.46,
        kps=profile_kps,
        fairface_pred=outlier_pred,
        genderage_pred=("male", 65),
    )
    assert demo is not None
    assert demo.gender == "female"
    assert demo.apparent_race == "East Asian"
    assert demo.age_bracket == "20-29"
    assert demo.age is not None and 23 <= demo.age <= 29
    assert demo.sample_count == 4

    # Checkpoint serialization round-trip
    exported = agg.export_state()
    agg_resumed = TrackDemographicsAggregator(interval=10)
    agg_resumed.load_state(exported)
    resumed_demo = agg_resumed.get(1)
    assert resumed_demo is not None
    assert resumed_demo.gender == "female"
    assert resumed_demo.apparent_race == "East Asian"
    assert resumed_demo.sample_count == 4


def test_pose_body_parts_clothes_extraction_and_attire_observation_rules(tmp_path: Path):
    # 1. Pose -> torso, stomach, hands, feet + face Track ID association
    face = FrameDetection(
        track_id=7,
        bbox=[260.0, 40.0, 340.0, 130.0],
        det_score=0.95,
        kps=[[280, 75], [320, 75], [300, 95], [285, 112], [315, 112]],
    )
    pose_pts = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.ones((33,), dtype=np.float32) * 0.92
    # Head landmarks inside face bbox
    for idx in range(11):
        pose_pts[idx] = [300.0, 85.0]
    # Shoulders & hips
    pose_pts[11], pose_pts[12] = [240.0, 160.0], [360.0, 160.0]
    pose_pts[23], pose_pts[24] = [255.0, 320.0], [345.0, 320.0]
    # Wrists / hands
    for idx in (15, 17, 19, 21):
        pose_pts[idx] = [190.0 + (idx - 15) * 3.0, 290.0 + (idx - 15) * 2.0]
    for idx in (16, 18, 20, 22):
        pose_pts[idx] = [410.0 + (idx - 16) * 3.0, 290.0 + (idx - 16) * 2.0]
    # Feet
    pose_pts[27], pose_pts[29], pose_pts[31] = [260.0, 490.0], [255.0, 505.0], [275.0, 510.0]
    pose_pts[28], pose_pts[30], pose_pts[32] = [340.0, 490.0], [335.0, 505.0], [355.0, 510.0]

    tid = associate_head_to_face_track(pose_pts[:11], [face], 640, 540)
    assert tid == 7
    parts, env = build_pose_body_parts(pose_pts, pose_vis, 640, 540, tid)
    assert env is not None and env.track_id == 7
    kinds = {p.kind for p in parts}
    assert {"torso", "stomach", "hand_left", "hand_right", "foot_left", "foot_right"} <= kinds

    # 2. SegFormer 18-class map -> ClothingAnnotation boxes
    cmap = np.zeros((128, 128), dtype=np.int32)
    cmap[35:68, 45:85] = 4   # upper_clothes
    cmap[68:110, 48:82] = 6  # pants
    cmap[110:122, 46:58] = 9  # left shoe
    cmap[110:122, 70:82] = 10  # right shoe
    conf = np.full((128, 128), 0.91, dtype=np.float32)
    clothes = extract_clothes_from_class_map(cmap, conf, 640, 540, [env], [face])
    cloth_cats = {c.category for c in clothes}
    assert {"upper_clothes", "pants", "shoes"} <= cloth_cats
    assert all(c.track_id == 7 for c in clothes)

    # 3. Attire / Nudity read-only observational classification rules
    obs_clothed = classify_attire_observation(
        [NudeNetDetection("BELLY_COVERED", [260, 230, 340, 315], 0.88)],
        clothes,
        track_id=7,
    )
    assert obs_clothed.state == "clothed"

    obs_partial = classify_attire_observation(
        [NudeNetDetection("BELLY_EXPOSED", [260, 230, 340, 315], 0.89)],
        clothes,
        track_id=7,
    )
    assert obs_partial.state == "partially_clothed"
    assert "belly_exposed" in obs_partial.exposed_regions

    obs_naked = classify_attire_observation(
        [
            NudeNetDetection("FEMALE_BREAST_EXPOSED", [250, 170, 350, 235], 0.92),
            NudeNetDetection("FEMALE_GENITALIA_EXPOSED", [280, 320, 320, 360], 0.90),
        ],
        [],
        track_id=7,
    )
    assert obs_naked.state == "naked"

    # 4. YOLOv8 NudeNet ONNX output tensor decoding (shape `[1, 22, 10]`)
    reg = ModelRegistry(tmp_path / "models_nn")
    nn_an = NudeNetObservationalAnalyzer(reg, device="cpu", auto_download=False, conf_thresh=0.4)
    raw_yolo = np.zeros((1, 4 + len(NUDENET_V3_LABELS), 5), dtype=np.float32)
    belly_idx = NUDENET_V3_LABELS.index("BELLY_EXPOSED")
    feet_idx = NUDENET_V3_LABELS.index("FEET_EXPOSED")
    raw_yolo[0, :4, 0] = [320.0, 300.0, 90.0, 70.0]
    raw_yolo[0, 4 + belly_idx, 0] = 0.87
    raw_yolo[0, :4, 1] = [310.0, 560.0, 80.0, 40.0]
    raw_yolo[0, 4 + feet_idx, 1] = 0.81
    decoded = nn_an.decode_yolo_output(raw_yolo, 640, 640, scale=1.0, pad_x=0, pad_y=0)
    assert {d.label for d in decoded} == {"BELLY_EXPOSED", "FEET_EXPOSED"}


class _RichStubDetector:
    """Offline Stage 1 stub detector emitting 106-pt contours + genderage + 2 distinct subjects."""

    def load(self) -> None:
        return None

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        h, w = frame_bgr.shape[:2]
        bbox = np.array([w * 0.30, h * 0.15, w * 0.55, h * 0.55], dtype=np.float32)
        kps = np.array(
            [
                [w * 0.37, h * 0.28],
                [w * 0.48, h * 0.28],
                [w * 0.425, h * 0.36],
                [w * 0.38, h * 0.45],
                [w * 0.47, h * 0.45],
            ],
            dtype=np.float32,
        )
        # 106 points evenly distributed inside bbox
        xs = np.linspace(bbox[0] + 4, bbox[2] - 4, 106, dtype=np.float32)
        ys = np.linspace(bbox[1] + 4, bbox[3] - 4, 106, dtype=np.float32)
        kps_106 = np.stack([xs, ys], axis=1)
        return [DetectedFace(bbox=bbox, det_score=0.96, kps=kps, kps_106=kps_106)]

    def extract_embedding(self, frame_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        _ = (frame_bgr, kps)
        v = np.zeros((512,), dtype=np.float32)
        v[0] = 1.0
        return v

    def extract_genderage(self, frame_bgr: np.ndarray, bbox: np.ndarray) -> tuple[Literal["female", "male"], int]:
        _ = (frame_bgr, bbox)
        return "female", 26


class _StubPoseHands:
    def __init__(self) -> None:
        self.calls = 0

    def detect(
        self, frame_bgr: np.ndarray, faces: list[FrameDetection]
    ) -> tuple[list[BodyPartAnnotation], list[PersonEnvelope]]:
        self.calls += 1
        _ = frame_bgr
        tid = faces[0].track_id if faces else None
        hand_kps = [[float(50 + i * 2), float(120 + (i % 5) * 3)] for i in range(21)]
        parts = [
            BodyPartAnnotation(kind="hand_left", bbox=[45.0, 110.0, 105.0, 165.0], score=0.91, track_id=tid, keypoints=hand_kps),
            BodyPartAnnotation(kind="stomach", bbox=[90.0, 140.0, 170.0, 205.0], score=0.89, track_id=tid),
            BodyPartAnnotation(kind="foot_left", bbox=[95.0, 210.0, 140.0, 236.0], score=0.84, track_id=tid),
        ]
        envs = [PersonEnvelope(track_id=tid, full_bbox=[40.0, 20.0, 200.0, 238.0], head_bbox=faces[0].bbox if faces else None)]
        return parts, envs


class _StubClothes:
    def detect(
        self,
        frame_bgr: np.ndarray,
        envelopes: list[PersonEnvelope],
        faces: list[FrameDetection],
    ) -> list[ClothingAnnotation]:
        _ = (frame_bgr, envelopes)
        tid = faces[0].track_id if faces else None
        return [
            ClothingAnnotation(category="upper_clothes", bbox=[80.0, 110.0, 180.0, 175.0], score=0.93, area_ratio=0.14, track_id=tid),
            ClothingAnnotation(category="pants", bbox=[85.0, 175.0, 175.0, 230.0], score=0.90, area_ratio=0.12, track_id=tid),
        ]


class _StubNudeNet:
    def __init__(self) -> None:
        self.frame_calls = 0

    def detect(self, frame_bgr: np.ndarray) -> list[NudeNetDetection]:
        _ = frame_bgr
        self.frame_calls += 1
        # First half clothed, second half belly_exposed -> partially_clothed
        if self.frame_calls <= 5:
            return [
                NudeNetDetection("BELLY_COVERED", [90.0, 140.0, 170.0, 205.0], 0.88),
                NudeNetDetection("FEET_EXPOSED", [95.0, 210.0, 140.0, 236.0], 0.86),
            ]
        return [
            NudeNetDetection("BELLY_EXPOSED", [90.0, 140.0, 170.0, 205.0], 0.90),
            NudeNetDetection("FEET_EXPOSED", [95.0, 210.0, 140.0, 236.0], 0.86),
        ]


def test_stage1_pipeline_observations_api_track_edits_and_zero_downstream_impact(
    synthetic_video: Path,
    tmp_path: Path,
):
    ws = WorkspaceManager(tmp_path / "ws_phase18")
    meta = probe_video(synthetic_video, relative_path="source/target.mp4")
    proj = ws.create_project("Phase18RichObs", meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "target.mp4")

    reg = ModelRegistry(ws.models_dir)
    ff_onnx = _write_synthetic_fairface_onnx(tmp_path / "fairface_stub.onnx")
    ff_clf = FairFaceClassifier(reg, device="cpu", auto_download=False, model_path=ff_onnx)
    pose_stub = _StubPoseHands()
    nn_stub = _StubNudeNet()
    body_an = BodySceneAnalyzer(
        reg,
        device="cpu",
        interval=3,
        auto_download=False,
        pose_analyzer=pose_stub,  # type: ignore[arg-type]
        clothes_segmenter=_StubClothes(),  # type: ignore[arg-type]
        nudenet_analyzer=nn_stub,  # type: ignore[arg-type]
    )

    cfg = Stage1Config(
        chunk_frames=30,
        render_annotated_qa=True,
        demographics_interval=10,
        scene_analysis_interval=3,
    )
    idx = Stage1Runner(
        ws,
        device="cpu",
        detector=_RichStubDetector(),  # type: ignore[arg-type]
        fairface_classifier=ff_clf,
        body_scene_analyzer=body_an,
    ).run(proj.project_id, config=cfg)

    assert len(idx.tracks) == 1
    t0 = idx.tracks[0]
    assert t0.demographics is not None
    assert t0.demographics.gender == "female"
    assert t0.demographics.apparent_race == "East Asian"
    assert t0.dominant_attire in ("clothed", "partially_clothed")
    assert "upper_clothes" in t0.clothing_tags
    # Keyframe stride = 3 ran far fewer times than total frames
    assert pose_stub.calls <= (meta.frame_count // 3) + 4

    # Verify draw_frame_annotations renders 106-pt, demographics, 21-pt hand skeleton, clothes & HUD cleanly
    chunk0 = min(ws.stage1_chunks_dir(proj.project_id).glob("chunk_*.jsonl"))
    first_rec = FrameRecord.model_validate_json(chunk0.read_text(encoding="utf-8").splitlines()[0])
    assert first_rec.faces[0].kps_106 is not None and len(first_rec.faces[0].kps_106) == 106
    canvas = np.zeros((meta.height, meta.width, 3), dtype=np.uint8)
    drawn = draw_frame_annotations(canvas, first_rec, config=cfg)
    assert drawn.shape == canvas.shape and drawn.dtype == np.uint8
    assert int(np.sum(drawn)) > 0

    # FastAPI `/api/projects/{id}/tracks/observations` + non-destructive split/rename propagation
    app = create_app(workspace_root=ws.root)
    client = TestClient(app)
    r_obs = client.get(f"/api/projects/{proj.project_id}/tracks/observations")
    assert r_obs.status_code == 200
    obs_json = r_obs.json()["observations"]
    assert obs_json is not None
    assert len(obs_json["tracks"]) == 1
    prof = obs_json["tracks"][0]
    assert prof["demographics"]["gender"] == "female"
    assert len(prof["attire_spans"]) >= 2  # Clothed -> Partially Clothed transition!
    body_kinds = {b["kind"] for b in prof["body_parts"]}
    assert {"hands", "stomach", "feet"} <= body_kinds
    stomach_stat = next(b for b in prof["body_parts"] if b["kind"] == "stomach")
    assert stomach_stat["covered_frames"] > 0 and stomach_stat["exposed_frames"] > 0
    tag_names = {t["tag"] for t in obs_json["tag_index"]}
    assert {"clothed", "partially_clothed", "stomach:exposed", "feet:exposed", "clothes:upper_clothes"} <= tag_names

    # Non-destructive rename updates TrackObservationProfile immediately
    r_edit = client.post(
        f"/api/projects/{proj.project_id}/tracks/edits",
        json={"op": "rename", "track_id": 1, "label": "Lead Actress"},
    )
    assert r_edit.status_code == 200
    r_obs2 = client.get(f"/api/projects/{proj.project_id}/tracks/observations")
    assert r_obs2.json()["observations"]["tracks"][0]["label"] == "Lead Actress"

    # Strict Zero-Downstream-Impact Verification: DFL exporter exports identical target frames regardless of tags
    src_ds = ws.source_dataset_dir(proj.project_id, "src_obs_noop")
    src_ds.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(src_ds / "ref.jpg"), np.full((128, 128, 3), 128, dtype=np.uint8))
    fake_repo = tmp_path / "DeepFaceLab"
    fake_repo.mkdir()
    (fake_repo / "main.py").write_text("# stub", encoding="utf-8")

    exp = prepare_dfl_workspace(
        ws,
        proj.project_id,
        "run_obs_noop",
        "src_obs_noop",
        track_id=1,
        dfl_python=Path("python"),
        dfl_repo=fake_repo,
        run_dfl_extract=False,
    )
    # Every single tracked frame was exported without any filtering or alteration by attire/demographic tags
    assert exp["dst_raw_count"] == t0.frame_count
