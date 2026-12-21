"""Phase 14 tests: DFMSwapperPlugin (.dfm ONNX), LaMaInpainter (Jaw/Neck Shape Editing) & OpticalFlowTemporalStabilizer."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from face_pipeline.config import Stage1Config, Stage2Config
from face_pipeline.dense.landmarker import DenseLandmarksResult
from face_pipeline.stage1.pipeline import Stage1Runner
from face_pipeline.stage2 import (
    DFMSwapperPlugin,
    IdentitySpec,
    LaMaInpainter,
    OpticalFlowTemporalStabilizer,
    Stage2Runner,
    VFXCompositor,
    compute_exposed_jaw_mask,
    swapper_registry,
)
from face_pipeline.storage import (
    TrackSwapAssignment,
    TrimWindow,
    VFXBlendConfig,
    WorkspaceManager,
)
from face_pipeline.video import probe_video
from tests.test_stage1_pipeline import _StubDetector


def _make_wide_and_pointed_masks(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(target_wide_mask, celeb_pointed_mask)` float32 in `[0, 1]` where celeb has a narrower/pointed chin."""
    tgt = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(
        tgt,
        (size // 2, int(size * 0.54)),
        (int(size * 0.42), int(size * 0.42)),
        0,
        0,
        360,
        1.0,
        -1,
    )

    celeb = np.zeros((size, size), dtype=np.float32)
    pts = np.array(
        [
            [int(size * 0.14), int(size * 0.30)],
            [int(size * 0.50), int(size * 0.14)],
            [int(size * 0.86), int(size * 0.30)],
            [int(size * 0.72), int(size * 0.62)],
            [int(size * 0.50), int(size * 0.80)],
            [int(size * 0.28), int(size * 0.62)],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(celeb, pts, 1.0)
    return tgt, celeb


def _write_synthetic_dfm_onnx(
    path: Path,
    *,
    resolution: int = 128,
    nchw: bool = False,
    with_morph: bool = False,
) -> Path:
    """Create a valid DeepFaceLive `.dfm` ONNX graph runnable by `onnxruntime.InferenceSession`."""
    tgt_mask, celeb_mask = _make_wide_and_pointed_masks(resolution)

    if nchw:
        in_shape = [1, 3, resolution, resolution]
        mask_shape = [1, 1, resolution, resolution]
        celeb_m_arr = celeb_mask[None, None, :, :]
        tgt_m_arr = tgt_mask[None, None, :, :]
        bias_arr = np.array([[[[0.05]], [[0.10]], [[0.15]]]], dtype=np.float32)
    else:
        in_shape = [1, resolution, resolution, 3]
        mask_shape = [1, resolution, resolution, 1]
        celeb_m_arr = celeb_mask[None, :, :, None]
        tgt_m_arr = tgt_mask[None, :, :, None]
        bias_arr = np.array([[[[0.05, 0.10, 0.15]]]], dtype=np.float32)

    inputs = [helper.make_tensor_value_info("in_face:0", TensorProto.FLOAT, in_shape)]
    if with_morph:
        inputs.append(helper.make_tensor_value_info("morph_value:0", TensorProto.FLOAT, [1]))

    outputs = [
        helper.make_tensor_value_info("out_celeb_face:0", TensorProto.FLOAT, in_shape),
        helper.make_tensor_value_info("out_celeb_face_mask:0", TensorProto.FLOAT, mask_shape),
        helper.make_tensor_value_info("out_face_mask:0", TensorProto.FLOAT, mask_shape),
    ]

    initializers = [
        numpy_helper.from_array(bias_arr, name="color_bias"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="clip_min"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="clip_max"),
        numpy_helper.from_array(celeb_m_arr.astype(np.float32), name="const_celeb_mask"),
        numpy_helper.from_array(tgt_m_arr.astype(np.float32), name="const_face_mask"),
    ]

    nodes = [
        helper.make_node("Add", ["in_face:0", "color_bias"], ["shifted_face"]),
        helper.make_node("Clip", ["shifted_face", "clip_min", "clip_max"], ["out_celeb_face:0"]),
        helper.make_node("Identity", ["const_celeb_mask"], ["out_celeb_face_mask:0"]),
        helper.make_node("Identity", ["const_face_mask"], ["out_face_mask:0"]),
    ]

    graph = helper.make_graph(nodes, "synthetic_dfm", inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _write_synthetic_lama_onnx(path: Path, *, size: int = 128, fill_rgb: tuple[float, float, float] = (0.55, 0.55, 0.55)) -> Path:
    """Create a valid ONNX LaMa-like inpainter replacing masked pixels with `fill_rgb`."""
    inputs = [
        helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, size, size]),
        helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, size, size]),
    ]
    outputs = [
        helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, size, size]),
    ]
    fill = np.zeros((1, 3, size, size), dtype=np.float32)
    fill[0, 0] = fill_rgb[0]
    fill[0, 1] = fill_rgb[1]
    fill[0, 2] = fill_rgb[2]

    initializers = [
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(fill, name="fill_tensor"),
    ]
    nodes = [
        helper.make_node("Sub", ["one", "mask"], ["inv_mask"]),
        helper.make_node("Mul", ["image", "inv_mask"], ["kept"]),
        helper.make_node("Mul", ["fill_tensor", "mask"], ["filled"]),
        helper.make_node("Add", ["kept", "filled"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "synthetic_lama", inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


class _StubDenseLandmarker:
    """Lightweight 478-pt dense landmarker stub for testing rigid-skull WF alignment in DFMSwapperPlugin."""

    def __init__(self) -> None:
        self.calls = 0

    def detect_in_bbox(self, frame_bgr: np.ndarray, bbox: np.ndarray) -> DenseLandmarksResult:
        self.calls += 1
        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
        pts = np.zeros((478, 3), dtype=np.float32)
        pts[:, 0] = x1 + bw * 0.5
        pts[:, 1] = y1 + bh * 0.5
        # Place rigid skull anchor indices realistically inside bbox
        anchors = {
            33: (0.28, 0.38),
            133: (0.42, 0.39),
            362: (0.58, 0.39),
            263: (0.72, 0.38),
            168: (0.50, 0.36),
            6: (0.50, 0.44),
            1: (0.50, 0.57),
            10: (0.50, 0.14),
            234: (0.14, 0.44),
            454: (0.86, 0.44),
            152: (0.50, 0.90),
        }
        for idx, (rx, ry) in anchors.items():
            pts[idx] = [x1 + bw * rx, y1 + bh * ry, 0.0]
        return DenseLandmarksResult(
            landmarks_px=pts,
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            mouth_open=0.0,
            smile_score=0.0,
            eye_blink=0.0,
        )


def _seed_stage1_project(synthetic_video: Path, tmp_path: Path, name: str) -> tuple[WorkspaceManager, str]:
    ws = WorkspaceManager(tmp_path / "ws")
    meta = probe_video(synthetic_video, relative_path="source/sample.mp4")
    proj = ws.create_project(name, meta)
    shutil.copy2(synthetic_video, ws.source_dir(proj.project_id) / "sample.mp4")
    s1 = Stage1Runner(ws, device="cpu", detector=_StubDetector())
    s1.run(proj.project_id, config=Stage1Config(chunk_frames=30, render_annotated_qa=False))
    return ws, proj.project_id


# ---------------------------------------------------------------------------
# Subphase 14.1: DFMSwapperPlugin Unit, Smoke & Integration Tests
# ---------------------------------------------------------------------------


def test_dfm_swapper_registry_nhwc_and_nchw_inference(tmp_path: Path):
    assert swapper_registry.get("dfm") is DFMSwapperPlugin

    frame = np.full((320, 320, 3), (90, 120, 150), dtype=np.uint8)
    bbox = np.array([80.0, 60.0, 240.0, 240.0], dtype=np.float32)
    kps = np.array(
        [[125.0, 125.0], [195.0, 125.0], [160.0, 165.0], [135.0, 200.0], [185.0, 200.0]],
        dtype=np.float32,
    )

    for nchw, with_morph, res in [(False, False, 128), (True, True, 96)]:
        dfm_path = _write_synthetic_dfm_onnx(
            tmp_path / f"model_{'nchw' if nchw else 'nhwc'}.dfm",
            resolution=res,
            nchw=nchw,
            with_morph=with_morph,
        )
        plugin = DFMSwapperPlugin()
        plugin.load(providers=["CPUExecutionProvider"], model_path=dfm_path)
        assert plugin.input_size == res

        ident = plugin.prepare_identity(IdentitySpec(mode="trained_model", model_path=dfm_path))
        result = plugin.swap_face(frame, bbox, kps, ident)

        assert result.swapped_crop_bgr.shape == (res, res, 3)
        assert result.swapped_crop_bgr.dtype == np.uint8
        assert result.target_crop_bgr.shape == (res, res, 3)
        assert result.affine_matrix.shape == (2, 3)
        assert result.pred_mask is not None and result.pred_mask.shape == (res, res)
        assert result.target_mask is not None and result.target_mask.shape == (res, res)
        assert float(result.pred_mask.min()) >= 0.0 and float(result.pred_mask.max()) <= 1.0
        assert float(result.target_mask.min()) >= 0.0 and float(result.target_mask.max()) <= 1.0
        # Target mask is wider than pointed celeb mask
        assert float(result.target_mask.sum()) > float(result.pred_mask.sum())


def test_dfm_swapper_integration_merge_previews_dense_and_5pt(synthetic_video: Path, tmp_path: Path):
    ws, pid = _seed_stage1_project(synthetic_video, tmp_path, "DFMPreviewTest")
    dfm_path = _write_synthetic_dfm_onnx(
        ws.project_dir(pid) / "training" / "run_001" / "model.dfm",
        resolution=128,
        nchw=False,
    )
    assigns = [
        TrackSwapAssignment(
            track_id=1,
            mode="trained_model",
            trained_backend="dfm",
            trained_model_path="training/run_001/model.dfm",
            enabled=True,
        )
    ]

    # 1. With 478-pt dense rigid-skull WF alignment
    stub_lm = _StubDenseLandmarker()
    runner_dense = Stage2Runner(ws, device="cpu", landmarker=stub_lm)  # type: ignore[arg-type]
    previews_dense = runner_dense.render_sample_merge_previews(
        pid,
        assignments=assigns,
        vfx_config=VFXBlendConfig(jaw_inpaint_enabled=True, use_bisenet_parsing=False, use_xseg_occluder=False),
        num_samples=3,
    )
    assert len(previews_dense) == 3
    assert stub_lm.calls == 3
    for item in previews_dense:
        assert (ws.project_dir(pid) / str(item["compare_rel_path"])).is_file()

    # 2. With 5-pt fallback (no dense landmarker)
    runner_5pt = Stage2Runner(ws, device="cpu", landmarker=None)
    previews_5pt = runner_5pt.render_sample_merge_previews(
        pid,
        assignments=assigns,
        vfx_config=VFXBlendConfig(jaw_inpaint_enabled=True, use_bisenet_parsing=False, use_xseg_occluder=False),
        num_samples=2,
    )
    assert len(previews_5pt) == 2
    assert dfm_path.is_file()


# ---------------------------------------------------------------------------
# Subphase 14.2: LaMaInpainter & Jaw/Neck Shape Editing Tests
# ---------------------------------------------------------------------------


def test_compute_exposed_jaw_mask_and_lama_onnx_plus_telea(tmp_path: Path):
    size = 128
    tgt_mask, celeb_mask = _make_wide_and_pointed_masks(size)
    exposed = compute_exposed_jaw_mask(tgt_mask, celeb_mask, dilate_px=8)

    assert exposed.shape == (size, size) and exposed.dtype == np.float32
    # Upper face (forehead & eyes, y < 40%) must be strictly protected
    assert float(exposed[: int(size * 0.40), :].max()) < 0.05
    # Lower protruding jaw region (y > 60%) must be strongly highlighted
    assert float((exposed[int(size * 0.60) :, :] > 0.5).sum()) > 120.0

    # Synthetic scene: neutral gray neck/bg (140,140,140) + vivid orange protruding jaw ring (20,120,240)
    img = np.full((size, size, 3), (140, 140, 140), dtype=np.uint8)
    img[exposed > 0.4] = (20, 120, 240)

    # 1. Offline OpenCV Telea fallback
    telea_inp = LaMaInpainter()
    assert not telea_inp.is_loaded
    telea_out = telea_inp.inpaint(img, exposed)
    assert telea_out.shape == img.shape and telea_out.dtype == np.uint8
    # Orange protruding jaw strip must be replaced cleanly toward neutral gray
    orig_err = float(np.abs(img[exposed > 0.6].astype(np.float32) - 140.0).mean())
    telea_err = float(np.abs(telea_out[exposed > 0.6].astype(np.float32) - 140.0).mean())
    assert telea_err < orig_err * 0.25

    # 2. Real ONNX Runtime LaMa execution with synthetic LaMa ONNX model
    lama_onnx = _write_synthetic_lama_onnx(tmp_path / "lama_fp32.onnx", size=128)
    onnx_inp = LaMaInpainter()
    assert onnx_inp.load(["CPUExecutionProvider"], lama_onnx) is True
    assert onnx_inp.is_loaded
    onnx_out = onnx_inp.inpaint(img, exposed)
    onnx_err = float(np.abs(onnx_out[exposed > 0.6].astype(np.float32) - 140.0).mean())
    assert onnx_err < 12.0


def test_vfx_compositor_jaw_inpainting_eliminates_ghost_jaw_across_all_blend_modes(tmp_path: Path):
    fh, fw = 256, 256
    crop_sz = 128
    tgt_mask, celeb_mask = _make_wide_and_pointed_masks(crop_sz)

    # Frame with neutral gray background/neck (140,140,140) and wide vivid-orange target jaw (20,120,240)
    frame = np.full((fh, fw, 3), (140, 140, 140), dtype=np.uint8)
    oy, ox = 64, 64
    frame[oy : oy + crop_sz, ox : ox + crop_sz][tgt_mask > 0.5] = (20, 120, 240)
    target_crop = frame[oy : oy + crop_sz, ox : ox + crop_sz].copy()
    # Narrower pointed source face in cool skin tone
    swapped_crop = np.full((crop_sz, crop_sz, 3), (150, 165, 190), dtype=np.uint8)

    # Affine mapping frame -> crop: crop_x = frame_x - ox, crop_y = frame_y - oy
    M = np.array([[1.0, 0.0, -float(ox)], [0.0, 1.0, -float(oy)]], dtype=np.float32)
    lama_onnx = _write_synthetic_lama_onnx(tmp_path / "lama_fp32.onnx", size=128)

    # Region strictly inside the exposed target chin (protruding below narrower pointed celeb chin)
    exposed = compute_exposed_jaw_mask(tgt_mask, celeb_mask, dilate_px=2)
    check_ring = (exposed > 0.5) & (celeb_mask < 0.05)
    assert int(check_ring.sum()) > 100

    # Without jaw inpainting, vivid orange ghost-jaw remains visible
    comp_off = VFXCompositor(
        VFXBlendConfig(
            blend_mode="feathered",
            color_transfer_mode="none",
            directional_relight_strength=0.0,
            grain_match_strength=0.0,
            use_bisenet_parsing=False,
            use_xseg_occluder=False,
            jaw_inpaint_enabled=False,
        )
    )
    out_off = comp_off.composite(
        frame, swapped_crop, target_crop, M, pred_mask=celeb_mask, target_mask=tgt_mask
    )
    off_ring_patch = out_off[oy : oy + crop_sz, ox : ox + crop_sz][check_ring]
    off_orange_dist = float(np.abs(off_ring_patch.astype(np.float32) - 140.0).mean())
    assert off_orange_dist > 55.0

    # With jaw inpainting enabled across all 3 blend modes, ghost-jaw ring is eliminated with zero NaN
    for mode in ("laplacian", "poisson", "feathered"):
        comp = VFXCompositor(
            VFXBlendConfig(
                blend_mode=mode,  # type: ignore[arg-type]
                color_transfer_mode="none",
                directional_relight_strength=0.0,
                grain_match_strength=0.0,
                use_bisenet_parsing=False,
                use_xseg_occluder=False,
                jaw_inpaint_enabled=True,
                jaw_inpaint_dilate_px=10,
            )
        )
        comp.load_models(["CPUExecutionProvider"], lama_path=lama_onnx)
        out_on = comp.composite(
            frame, swapped_crop, target_crop, M, pred_mask=celeb_mask, target_mask=tgt_mask
        )
        assert out_on.shape == frame.shape and out_on.dtype == np.uint8 and np.isfinite(out_on).all()
        on_ring_patch = out_on[oy : oy + crop_sz, ox : ox + crop_sz][check_ring]
        on_bg_dist = float(np.abs(on_ring_patch.astype(np.float32) - 140.0).mean())
        assert on_bg_dist < off_orange_dist * 0.35


# ---------------------------------------------------------------------------
# Subphase 14.3: OpticalFlowTemporalStabilizer & Stage2Runner Integration Tests
# ---------------------------------------------------------------------------


def test_optical_flow_stabilizer_reduces_flicker_prevents_ghosting_and_resets_scene_cut():
    stab = OpticalFlowTemporalStabilizer(deflicker_strength=0.55, color_stabilize_strength=0.60)
    h, w = 240, 240
    bbox = np.array([65.0, 55.0, 175.0, 185.0], dtype=np.float32)

    raw_lumas: list[float] = []
    stab_lumas: list[float] = []

    # 10-frame gently moving face with alternating +-22 brightness flicker
    for idx in range(10):
        dx = idx * 2
        orig = np.full((h, w, 3), (35, 45, 55), dtype=np.uint8)
        cv2.ellipse(orig, (115 + dx, 120), (42, 52), 0, 0, 360, (130, 140, 155), -1)
        # Put texture dots so optical flow has crisp features to track
        cv2.circle(orig, (100 + dx, 105), 5, (40, 40, 40), -1)
        cv2.circle(orig, (130 + dx, 105), 5, (40, 40, 40), -1)

        flicker = 22 if (idx % 2 == 0) else -22
        comp = orig.copy()
        face_val = tuple(int(np.clip(c + flicker, 0, 255)) for c in (135, 145, 160))
        cv2.ellipse(comp, (115 + dx, 120), (38, 48), 0, 0, 360, face_val, -1)

        cur_bbox = bbox + np.array([dx, 0.0, dx, 0.0], dtype=np.float32)
        out = stab.stabilize(1, idx, orig, comp, cur_bbox, is_scene_cut=False)

        # Background corners outside the face ROI must remain 100% untouched
        assert np.array_equal(out[:25, :25], comp[:25, :25])
        assert np.array_equal(out[-25:, -25:], comp[-25:, -25:])

        cx = 115 + dx
        raw_lumas.append(float(comp[110:130, cx - 10 : cx + 10].mean()))
        stab_lumas.append(float(out[110:130, cx - 10 : cx + 10].mean()))

    raw_jump = float(np.abs(np.diff(raw_lumas)).mean())
    stab_jump = float(np.abs(np.diff(stab_lumas)).mean())
    assert stab_jump < raw_jump * 0.65

    # Anti-ghosting check: sudden large mouth/eye jump (+110 intensity in mouth patch) must stay sharp
    orig_jump = np.full((h, w, 3), (35, 45, 55), dtype=np.uint8)
    cv2.ellipse(orig_jump, (135, 120), (42, 52), 0, 0, 360, (130, 140, 155), -1)
    cv2.rectangle(orig_jump, (122, 138), (148, 156), (250, 250, 250), -1)  # wide open mouth / teeth flash
    comp_jump = orig_jump.copy()
    cur_bbox_jump = bbox + np.array([20.0, 0.0, 20.0, 0.0], dtype=np.float32)
    out_jump = stab.stabilize(1, 10, orig_jump, comp_jump, cur_bbox_jump, is_scene_cut=False)
    mouth_mean = float(out_jump[140:154, 124:146].mean())
    # Confidence gate suppresses blending over large sudden change, keeping teeth bright (>220)
    assert mouth_mean > 220.0

    # Scene-cut reset: output must equal input frame identically (no bleed from previous shot)
    scene_orig = np.full((h, w, 3), (200, 100, 50), dtype=np.uint8)
    scene_comp = np.full((h, w, 3), (40, 210, 180), dtype=np.uint8)
    out_cut = stab.stabilize(1, 11, scene_orig, scene_comp, bbox, is_scene_cut=True)
    assert np.array_equal(out_cut, scene_comp)


def test_stage2_runner_end_to_end_dfm_lama_temporal_and_trimmed_audio(synthetic_video: Path, tmp_path: Path):
    ws, pid = _seed_stage1_project(synthetic_video, tmp_path, "V3Stage2E2E")
    _write_synthetic_dfm_onnx(
        ws.project_dir(pid) / "training" / "run_dfm" / "model.dfm",
        resolution=128,
        nchw=False,
    )
    _write_synthetic_lama_onnx(ws.models_dir / "lama_fp32.onnx", size=128)

    assigns = [
        TrackSwapAssignment(
            track_id=1,
            mode="trained_model",
            trained_backend="dfm",
            trained_model_path="training/run_dfm/model.dfm",
            enabled=True,
        )
    ]
    vfx_cfg = VFXBlendConfig(
        blend_mode="laplacian",
        color_transfer_mode="lct",
        directional_relight_strength=0.45,
        use_bisenet_parsing=False,
        use_xseg_occluder=False,
        jaw_inpaint_enabled=True,
        jaw_inpaint_dilate_px=8,
        temporal_deflicker_strength=0.40,
        temporal_color_stabilize=0.45,
    )

    runner = Stage2Runner(ws, device="cpu")
    out_mp4 = runner.run(
        pid,
        assignments=assigns,
        config=Stage2Config(chunk_frames=30, prefer_nvenc=False),
        vfx_config=vfx_cfg,
        trim_window=TrimWindow(start_sec=0.5, end_sec=2.0),
    )

    assert out_mp4.is_file()
    out_meta = probe_video(out_mp4, relative_path="stage2/output_swapped.mp4")
    # synthetic_video is 20 fps -> 1.5s trim = 30 frames
    assert out_meta.frame_count == 30
    assert out_meta.has_audio is True
    assert 1.2 <= out_meta.duration_sec <= 1.8
