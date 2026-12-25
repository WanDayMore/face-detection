"""Cinema VFX Compositor: Directional Relighting, 3D LCT/SOT Color Transfer, Grain Match, Laplacian/Poisson Blending."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from face_pipeline.dense.parser import FACE_CORE_CLASSES, BiSeNetFaceParser
from face_pipeline.stage2.blending import FaceCompositor, lab_color_transfer
from face_pipeline.stage2.inpainting import LaMaInpainter, compute_exposed_jaw_mask
from face_pipeline.storage.schemas import VFXBlendConfig

logger = logging.getLogger(__name__)


def lct_color_transfer(
    source_bgr: np.ndarray,
    target_bgr: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """3D Linear Color Transfer matching full 3x3 RGB mean and covariance of target scene lighting."""
    src_f = source_bgr.astype(np.float32) / 255.0
    tgt_f = target_bgr.astype(np.float32) / 255.0

    if mask is not None and np.any(mask > 0.2):
        valid = mask > 0.2
        s_pix = src_f[valid]
        t_pix = tgt_f[valid]
    else:
        s_pix = src_f.reshape(-1, 3)
        t_pix = tgt_f.reshape(-1, 3)

    if s_pix.shape[0] < 16 or t_pix.shape[0] < 16:
        return lab_color_transfer(source_bgr, target_bgr, mask=mask)

    s_mean = s_pix.mean(axis=0)
    t_mean = t_pix.mean(axis=0)
    s_centered = s_pix - s_mean
    t_centered = t_pix - t_mean

    # Regularized 3x3 covariance matrices prevent singular explosions on uniform patches
    reg = np.eye(3, dtype=np.float32) * 1e-3
    s_cov = (s_centered.T @ s_centered) / float(s_pix.shape[0]) + reg
    t_cov = (t_centered.T @ t_centered) / float(t_pix.shape[0]) + reg

    s_vals, s_vecs = np.linalg.eigh(s_cov)
    t_vals, t_vecs = np.linalg.eigh(t_cov)
    s_vals = np.clip(s_vals, 1e-4, None)
    t_vals = np.clip(t_vals, 1e-4, None)

    s_inv_sqrt = (s_vecs * (1.0 / np.sqrt(s_vals))) @ s_vecs.T
    t_sqrt = (t_vecs * np.sqrt(t_vals)) @ t_vecs.T
    transform = t_sqrt @ s_inv_sqrt

    flat = (src_f.reshape(-1, 3) - s_mean) @ transform.T + t_mean
    out = np.clip(flat.reshape(src_f.shape) * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def sot_color_transfer(
    source_bgr: np.ndarray,
    target_bgr: np.ndarray,
    mask: np.ndarray | None = None,
    iterations: int = 10,
    seed: int = 1234,
) -> np.ndarray:
    """Sliced Optimal Transport (SOT) matching full multi-modal 3D RGB distributions."""
    src_f = source_bgr.astype(np.float32) / 255.0
    tgt_f = target_bgr.astype(np.float32) / 255.0

    if mask is not None and np.any(mask > 0.2):
        valid = mask > 0.2
        s_ref = src_f[valid]
        t_ref = tgt_f[valid]
    else:
        s_ref = src_f.reshape(-1, 3)
        t_ref = tgt_f.reshape(-1, 3)

    if s_ref.shape[0] < 16 or t_ref.shape[0] < 16:
        return source_bgr.copy()

    rng = np.random.default_rng(seed)
    n_q = min(512, s_ref.shape[0], t_ref.shape[0])
    q_grid = np.linspace(0.0, 1.0, n_q, dtype=np.float32)
    out_flat = src_f.reshape(-1, 3).copy()
    valid_flat = (mask.reshape(-1) > 0.2) if (mask is not None and np.any(mask > 0.2)) else None

    for _ in range(iterations):
        # Random 3x3 orthogonal rotation matrix via QR decomposition
        q_mat, _ = np.linalg.qr(rng.standard_normal((3, 3)).astype(np.float32))
        cur_s = out_flat[valid_flat] if valid_flat is not None else out_flat
        proj_s = cur_s @ q_mat
        proj_t = t_ref @ q_mat
        proj_all = out_flat @ q_mat

        delta_all = np.zeros_like(proj_all)
        for ch in range(3):
            qs = np.quantile(proj_s[:, ch], q_grid)
            qt = np.quantile(proj_t[:, ch], q_grid)
            # Ensure strictly non-decreasing knots for np.interp
            mapped = np.interp(proj_all[:, ch], qs, qt)
            delta_all[:, ch] = mapped - proj_all[:, ch]

        out_flat = np.clip(out_flat + 0.65 * (delta_all @ q_mat.T), 0.0, 1.0)

    return np.clip(out_flat.reshape(src_f.shape) * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_directional_relighting(
    swapped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    mask: np.ndarray | None = None,
    strength: float = 0.65,
) -> np.ndarray:
    """Transfer low-frequency directional shadows & highlights from `target_bgr` onto `swapped_bgr`.

    Preserves high-frequency swapped details (pores, eyelashes, lips) while inheriting left/right/top
    scene illumination gradients from the target frame.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return swapped_bgr

    h, w = swapped_bgr.shape[:2]
    src_lab = cv2.cvtColor(swapped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Edge-preserving bilateral pre-pass + large-radius low-frequency illumination field (~25% of crop width)
    src_l_base = cv2.bilateralFilter(src_lab[:, :, 0], d=9, sigmaColor=25.0, sigmaSpace=15.0)
    tgt_l_base = cv2.bilateralFilter(tgt_lab[:, :, 0], d=9, sigmaColor=25.0, sigmaSpace=15.0)
    k = max(9, round(min(h, w) * 0.25) | 1)
    sigma = k * 0.35
    src_l_low = cv2.GaussianBlur(src_l_base, (k, k), sigma)
    tgt_l_low = cv2.GaussianBlur(tgt_l_base, (k, k), sigma)

    # Spatial ratio transfers directional shadows & key lights cleanly without washing out contrast
    ratio = np.clip((tgt_l_low + 12.0) / (src_l_low + 12.0), 0.50, 1.85)
    relit_l = src_lab[:, :, 0] * (1.0 + s * (ratio - 1.0))

    if mask is not None:
        m = np.clip(mask.astype(np.float32), 0.0, 1.0)
        src_lab[:, :, 0] = m * relit_l + (1.0 - m) * src_lab[:, :, 0]
    else:
        src_lab[:, :, 0] = relit_l

    src_lab[:, :, 0] = np.clip(src_lab[:, :, 0], 0.0, 255.0)
    return cv2.cvtColor(src_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def match_sensor_grain(
    swapped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    mask: np.ndarray | None = None,
    strength: float = 0.35,
    seed: int = 0,
) -> np.ndarray:
    """Measure target camera high-frequency luminance noise and add matching subtle grain to swapped face."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return swapped_bgr

    tgt_y = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    src_y = cv2.cvtColor(swapped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tgt_hf = tgt_y - cv2.GaussianBlur(tgt_y, (5, 5), 0)
    src_hf = src_y - cv2.GaussianBlur(src_y, (5, 5), 0)

    if mask is not None and np.any(mask > 0.3):
        valid = mask > 0.3
        tgt_std = float(np.std(tgt_hf[valid]))
        src_std = float(np.std(src_hf[valid]))
    else:
        tgt_std = float(np.std(tgt_hf))
        src_std = float(np.std(src_hf))

    deficit = max(0.0, tgt_std - src_std)
    sigma = min(14.0, deficit * s)
    if sigma < 0.25:
        return swapped_bgr

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=swapped_bgr.shape[:2]).astype(np.float32)
    if mask is not None:
        noise = noise * np.clip(mask.astype(np.float32), 0.0, 1.0)
    out = swapped_bgr.astype(np.float32) + noise[..., None]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def laplacian_pyramid_blend(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    mask_f32: np.ndarray,
    levels: int = 5,
) -> np.ndarray:
    """Multi-Band Laplacian Pyramid Blending: wide smooth illumination transition + crisp high-frequency pores."""
    h, w = bg_bgr.shape[:2]
    max_lv = max(1, min(levels, int(np.floor(np.log2(max(2, min(h, w))))) - 1))
    divisor = 1 << max_lv
    pad_h = (divisor - (h % divisor)) % divisor
    pad_w = (divisor - (w % divisor)) % divisor

    fg = cv2.copyMakeBorder(fg_bgr.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    bg = cv2.copyMakeBorder(bg_bgr.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    mk = cv2.copyMakeBorder(
        np.clip(mask_f32.astype(np.float32), 0.0, 1.0), 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0.0
    )

    gp_fg = [fg]
    gp_bg = [bg]
    gp_mk = [mk]
    for _ in range(max_lv):
        gp_fg.append(cv2.pyrDown(gp_fg[-1]))
        gp_bg.append(cv2.pyrDown(gp_bg[-1]))
        gp_mk.append(cv2.pyrDown(gp_mk[-1]))

    lp_fg = [gp_fg[-1]]
    lp_bg = [gp_bg[-1]]
    for i in range(max_lv, 0, -1):
        up_fg = cv2.pyrUp(gp_fg[i], dstsize=(gp_fg[i - 1].shape[1], gp_fg[i - 1].shape[0]))
        up_bg = cv2.pyrUp(gp_bg[i], dstsize=(gp_bg[i - 1].shape[1], gp_bg[i - 1].shape[0]))
        lp_fg.append(gp_fg[i - 1] - up_fg)
        lp_bg.append(gp_bg[i - 1] - up_bg)

    blended_pyr: list[np.ndarray] = []
    for idx, (lf, lb) in enumerate(zip(lp_fg, lp_bg)):
        gm = gp_mk[max_lv - idx][..., None]
        blended_pyr.append(gm * lf + (1.0 - gm) * lb)

    cur = blended_pyr[0]
    for i in range(1, len(blended_pyr)):
        cur = cv2.pyrUp(cur, dstsize=(blended_pyr[i].shape[1], blended_pyr[i].shape[0])) + blended_pyr[i]

    # Soft outer support envelope prevents coarse low-frequency pyramid bands from leaking onto ROI borders
    blended = cur[:h, :w]
    support = (mask_f32 > 0.01).astype(np.float32)
    dil_k = max(9, min(17, round(min(h, w) * 0.08) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
    outer = cv2.GaussianBlur(cv2.dilate(support, kernel, iterations=1), (dil_k, dil_k), 0)[..., None]
    final = outer * blended + (1.0 - outer) * bg_bgr.astype(np.float32)
    return np.clip(final, 0.0, 255.0).astype(np.uint8)


def poisson_seamless_blend(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    mask_f32: np.ndarray,
) -> np.ndarray:
    """Seamless Poisson Cloning with safe border clamping and automatic Laplacian fallback."""
    h, w = bg_bgr.shape[:2]
    binary = (mask_f32 > 0.35).astype(np.uint8) * 255
    # Keep 2px safe border so OpenCV seamlessClone never overflows ROI bounds
    binary[:2, :] = 0
    binary[-2:, :] = 0
    binary[:, :2] = 0
    binary[:, -2:] = 0

    ys, xs = np.nonzero(binary)
    if ys.size < 25:
        return laplacian_pyramid_blend(fg_bgr, bg_bgr, mask_f32, levels=4)

    cx = round(0.5 * (int(xs.min()) + int(xs.max())))
    cy = round(0.5 * (int(ys.min()) + int(ys.max())))
    cx = max(2, min(w - 3, cx))
    cy = max(2, min(h - 3, cy))
    try:
        return cv2.seamlessClone(fg_bgr, bg_bgr, binary, (cx, cy), cv2.NORMAL_CLONE)
    except cv2.error as exc:
        logger.debug("Poisson seamlessClone failed (%s); falling back to Laplacian blend.", exc)
        return laplacian_pyramid_blend(fg_bgr, bg_bgr, mask_f32, levels=4)


class TemporalMaskSmoother:
    """Per-track exponential smoothing of aligned masks to prevent frame-to-frame edge shimmer."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 0.9))
        self._prev: dict[int, tuple[int, np.ndarray]] = {}

    def smooth(self, track_id: int, frame_idx: int, mask: np.ndarray) -> np.ndarray:
        if self.alpha <= 1e-4:
            return mask
        prev = self._prev.get(track_id)
        if prev is None or (frame_idx - prev[0]) > 3 or prev[1].shape != mask.shape:
            self._prev[track_id] = (frame_idx, mask.copy())
            return mask
        smoothed = self.alpha * prev[1] + (1.0 - self.alpha) * mask
        self._prev[track_id] = (frame_idx, smoothed.copy())
        return smoothed.astype(np.float32)


def _shape_mask(mask: np.ndarray, erode_px: int, blur_px: int) -> np.ndarray:
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if erode_px != 0:
        k = abs(erode_px) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        if erode_px > 0:
            m = cv2.erode(m, kernel, iterations=1)
        else:
            m = cv2.dilate(m, kernel, iterations=1)
    if blur_px > 1:
        bk = blur_px | 1
        m = cv2.GaussianBlur(m, (bk, bk), 0)
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def _sharpen_occluder_gate(
    raw_keep: np.ndarray,
    *,
    threshold: float = 0.50,
    erode_px: int = 0,
    edge_blur_px: int = 2,
) -> np.ndarray:
    """Turn raw `[0, 1]` occlusion probabilities into a crisp anti-aliased keep mask (`1`=face, `0`=hand/prop)."""
    t = float(np.clip(threshold, 0.10, 0.90))
    half_band = 0.08
    lo = max(0.0, t - half_band)
    hi = min(1.0, t + half_band)
    m = np.clip((raw_keep.astype(np.float32) - lo) / max(1e-4, hi - lo), 0.0, 1.0)

    if erode_px != 0:
        k = abs(int(erode_px)) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        if erode_px > 0:
            # Positive erode_px shrinks swap area -> expands hand/object protection margin
            m = cv2.erode(m, kernel, iterations=1)
        else:
            m = cv2.dilate(m, kernel, iterations=1)

    blur = max(0, min(5, int(edge_blur_px)))
    if blur > 0:
        bk = blur * 2 + 1
        # Keep solid occluded core (<= 0.02) pinned strictly to 0.0 so zero blur leaks onto hands
        solid_occ = m <= 0.02
        softened = cv2.GaussianBlur(m, (bk, bk), 0)
        m = np.where(solid_occ, 0.0, softened).astype(np.float32)

    return np.clip(m, 0.0, 1.0).astype(np.float32)


def render_mask_debug_overlay(
    orig_bgr: np.ndarray,
    outer_mask_roi: np.ndarray,
    occ_keep_roi: np.ndarray,
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    *,
    max_width: int = 960,
) -> np.ndarray:
    """Render visual mask verification over `orig_bgr`: Green=Swapped Face, Red=Protected Hand/Occluder."""
    out = orig_bgr.copy()
    roi = out[ry1:ry2, rx1:rx2].astype(np.float32)
    outer = np.clip(outer_mask_roi.astype(np.float32), 0.0, 1.0)
    occ_keep = np.clip(occ_keep_roi.astype(np.float32), 0.0, 1.0)

    active_swap = outer * occ_keep
    protected_occ = outer * (1.0 - occ_keep)

    # Green tint on swappable face pixels; bright crimson tint on protected interior occlusions
    green = np.array([75.0, 225.0, 95.0], dtype=np.float32)
    red = np.array([75.0, 55.0, 245.0], dtype=np.float32)
    a_g = (active_swap * 0.34)[..., None]
    a_r = (protected_occ * 0.62)[..., None]
    tinted = roi * (1.0 - a_g) + green * a_g
    tinted = tinted * (1.0 - a_r) + red * a_r
    roi_u8 = np.clip(tinted, 0.0, 255.0).astype(np.uint8)

    # Draw crisp red contour around protected hand/hair cutout inside the face
    occ_bin = (protected_occ > 0.35).astype(np.uint8) * 255
    contours, _ = cv2.findContours(occ_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(roi_u8, contours, -1, (90, 80, 255), 2, lineType=cv2.LINE_AA)
    out[ry1:ry2, rx1:rx2] = roi_u8

    h, w = out.shape[:2]
    if w > max_width:
        scale = float(max_width) / float(w)
        out = cv2.resize(out, (max_width, max(2, round(h * scale))), interpolation=cv2.INTER_AREA)

    legend = "Mask Debug  |  Green: Swap Face  |  Red: Crisp Protected Occluder"
    (tw, th), _ = cv2.getTextSize(legend, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(out, (8, 8), (tw + 24, th + 20), (16, 18, 26), -1)
    cv2.putText(out, legend, (16, th + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 255), 1, cv2.LINE_AA)
    return out


def clamp_frame_with_occ_keep(
    frame_out: np.ndarray,
    orig_bgr: np.ndarray,
    prep: PreparedCompositeInput,
) -> np.ndarray:
    """Re-enforce hard occlusion clamp strictly after temporal deflicker so moving hands stay bit-exact."""
    if prep.warped_occ_keep_roi is None:
        return frame_out
    if float(prep.warped_occ_keep_roi.min()) >= 0.995:
        return frame_out
    out = frame_out.copy()
    k3 = np.clip(prep.warped_occ_keep_roi, 0.0, 1.0)[..., None]
    roi_sw = out[prep.ry1 : prep.ry2, prep.rx1 : prep.rx2].astype(np.float32)
    roi_or = orig_bgr[prep.ry1 : prep.ry2, prep.rx1 : prep.rx2].astype(np.float32)
    out[prep.ry1 : prep.ry2, prep.rx1 : prep.rx2] = np.clip(
        np.round(k3 * roi_sw + (1.0 - k3) * roi_or), 0.0, 255.0
    ).astype(np.uint8)
    return out


@dataclass
class PreparedCompositeInput:
    """Thread-safe payload handed from the GPU masking/inpainting stage to the parallel CPU VFX pool."""

    swapped_crop_bgr: np.ndarray
    target_crop_bgr: np.ndarray
    crop_mask: np.ndarray
    occ_keep_crop: np.ndarray
    stats_mask: np.ndarray
    bg_roi: np.ndarray
    orig_roi_bgr: np.ndarray
    roi_inv_M: np.ndarray
    rx1: int
    ry1: int
    rx2: int
    ry2: int
    track_id: int
    frame_idx: int
    warped_outer_roi: np.ndarray | None = None
    warped_occ_keep_roi: np.ndarray | None = None


class VFXCompositor:
    """Full V3 Cinema VFX Compositor uniting BiSeNet, XSeg, LaMa Jaw Inpainting, Relighting, LCT/SOT, Grain & Multi-Band Blend."""

    def __init__(
        self,
        config: VFXBlendConfig | None = None,
        *,
        bisenet_parser: BiSeNetFaceParser | None = None,
        xseg_compositor: FaceCompositor | None = None,
        inpainter: LaMaInpainter | None = None,
    ) -> None:
        self.cfg = config or VFXBlendConfig()
        self.bisenet = bisenet_parser or BiSeNetFaceParser()
        self.xseg = xseg_compositor or FaceCompositor(
            use_occlusion_mask=self.cfg.use_xseg_occluder,
            color_transfer=False,
        )
        self.inpainter = inpainter or LaMaInpainter()
        self.mask_smoother = TemporalMaskSmoother(alpha=self.cfg.temporal_mask_smoothing)

    def load_models(
        self,
        providers: list[str],
        *,
        bisenet_path: Path | None = None,
        xseg_path: Path | None = None,
        lama_path: Path | None = None,
    ) -> None:
        if self.cfg.use_bisenet_parsing and bisenet_path and bisenet_path.is_file():
            self.bisenet.load(providers, bisenet_path)
        if self.cfg.use_xseg_occluder and xseg_path and xseg_path.is_file():
            self.xseg.load_occluder(providers, xseg_path)
        if self.cfg.jaw_inpaint_enabled and lama_path and lama_path.is_file():
            self.inpainter.load(providers, lama_path)

    def build_dual_masks(
        self,
        target_crop_bgr: np.ndarray,
        *,
        pred_mask: np.ndarray | None = None,
        track_id: int = 0,
        frame_idx: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build decoupled `(outer_seam_mask, sharp_occ_keep_mask)` in crop space.

        - `outer_seam_mask`: soft feathered cheeks/jaw/forehead blend mask + temporal smoothing.
        - `sharp_occ_keep_mask`: crisp `1-5px` anti-aliased interior occlusion gate (`1`=face, `0`=hand/hair/prop)
          with ZERO 31px blur and ZERO temporal smear so moving fingers/skin contacts stay razor-sharp.
        """
        h, w = target_crop_bgr.shape[:2]

        # Single BiSeNet pass feeds BOTH outer facial core and sharp hair/glasses/cloth exclusion
        parsing = (
            self.bisenet.parse(target_crop_bgr)
            if (self.cfg.use_bisenet_parsing and self.bisenet.is_loaded)
            else None
        )
        if parsing is not None:
            outer_base = np.isin(parsing, list(FACE_CORE_CLASSES)).astype(np.float32)
        else:
            outer_base = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(outer_base, (w // 2, int(h * 0.51)), (int(w * 0.40), int(h * 0.44)), 0, 0, 360, 1.0, -1)

        if pred_mask is not None:
            pm = pred_mask.astype(np.float32)
            if pm.shape[:2] != (h, w):
                pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_LINEAR)
            outer_base = outer_base * np.clip(pm, 0.0, 1.0)

        outer_shaped = _shape_mask(
            outer_base, erode_px=self.cfg.mask_erode_px, blur_px=self.cfg.mask_blur_px
        )
        outer_mask = self.mask_smoother.smooth(track_id, frame_idx, outer_shaped)

        # Sharp Interior Occlusion Gate (XSeg raw unblurred BGR + BiSeNet hair/glasses/cloth)
        raw_occ_keep = np.ones((h, w), dtype=np.float32)
        has_occ_signal = False
        if self.cfg.use_xseg_occluder:
            xseg_raw = self.xseg.predict_raw_occluder(target_crop_bgr)
            if xseg_raw is not None:
                if xseg_raw.shape[:2] != (h, w):
                    xseg_raw = cv2.resize(xseg_raw, (w, h), interpolation=cv2.INTER_LINEAR)
                raw_occ_keep = raw_occ_keep * np.clip(xseg_raw, 0.0, 1.0)
                has_occ_signal = True

        if parsing is not None:
            # Hair(17), eyeglasses(6), clothing(16), hat(18) stay crisply in front
            bisenet_occ = np.isin(parsing, [6, 16, 17, 18])
            if np.any(bisenet_occ):
                raw_occ_keep[bisenet_occ] = 0.0
                has_occ_signal = True

        if has_occ_signal:
            occ_keep_mask = _sharpen_occluder_gate(
                raw_occ_keep,
                threshold=self.cfg.occluder_threshold,
                erode_px=self.cfg.occluder_erode_px,
                edge_blur_px=self.cfg.occluder_edge_blur_px,
            )
        else:
            occ_keep_mask = raw_occ_keep

        return outer_mask, occ_keep_mask

    def build_crop_mask(
        self,
        target_crop_bgr: np.ndarray,
        *,
        pred_mask: np.ndarray | None = None,
        track_id: int = 0,
        frame_idx: int = 0,
    ) -> np.ndarray:
        """Return effective combined crop mask (`outer_seam_mask * sharp_occ_keep_mask`)."""
        outer_mask, occ_keep_mask = self.build_dual_masks(
            target_crop_bgr,
            pred_mask=pred_mask,
            track_id=track_id,
            frame_idx=frame_idx,
        )
        return np.clip(outer_mask * occ_keep_mask, 0.0, 1.0).astype(np.float32)

    def prepare_gpu_stage(
        self,
        frame_bgr: np.ndarray,
        swapped_crop_bgr: np.ndarray,
        target_crop_bgr: np.ndarray,
        affine_matrix: np.ndarray,
        *,
        pred_mask: np.ndarray | None = None,
        target_mask: np.ndarray | None = None,
        track_id: int = 0,
        frame_idx: int = 0,
    ) -> PreparedCompositeInput | None:
        """Run GPU-bound dual-edge masking and LaMa jaw inpainting on the main GPU thread.

        Returns a self-contained `PreparedCompositeInput` safe for GIL-free parallel CPU VFX blending.
        """
        ch, cw = target_crop_bgr.shape[:2]
        if swapped_crop_bgr.shape[:2] != (ch, cw):
            swapped_crop_bgr = cv2.resize(swapped_crop_bgr, (cw, ch), interpolation=cv2.INTER_CUBIC)

        outer_mask, occ_keep_crop = self.build_dual_masks(
            target_crop_bgr,
            pred_mask=pred_mask,
            track_id=track_id,
            frame_idx=frame_idx,
        )

        # Exclude occluded hand/hair/prop pixels from LCT/SOT color transfer, relighting & grain stats
        stats_mask = np.clip(outer_mask * occ_keep_crop, 0.0, 1.0).astype(np.float32)
        if float((stats_mask > 0.2).sum()) < 32.0:
            stats_mask = outer_mask

        fh, fw = frame_bgr.shape[:2]
        inv_M = cv2.invertAffineTransform(np.asarray(affine_matrix, dtype=np.float32))
        corners = np.array([[0, 0, 1], [cw, 0, 1], [cw, ch, 1], [0, ch, 1]], dtype=np.float32)
        warped_corners = corners @ inv_M.T
        pad = 32
        rx1 = max(0, int(np.floor(warped_corners[:, 0].min())) - pad)
        ry1 = max(0, int(np.floor(warped_corners[:, 1].min())) - pad)
        rx2 = min(fw, int(np.ceil(warped_corners[:, 0].max())) + pad)
        ry2 = min(fh, int(np.ceil(warped_corners[:, 1].max())) + pad)
        if rx2 - rx1 < 8 or ry2 - ry1 < 8:
            return None

        roi_inv_M = inv_M.copy()
        roi_inv_M[0, 2] -= rx1
        roi_inv_M[1, 2] -= ry1
        rw, rh = rx2 - rx1, ry2 - ry1

        orig_roi_bgr = frame_bgr[ry1:ry2, rx1:rx2].copy()
        bg_roi = orig_roi_bgr.copy()

        warped_outer_roi = cv2.warpAffine(
            outer_mask,
            roi_inv_M,
            (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        # Warp sharp occlusion gate with borderValue=1.0 outside crop so non-crop background stays untouched
        warped_occ_keep_roi = cv2.warpAffine(
            occ_keep_crop,
            roi_inv_M,
            (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=1.0,
        )
        # Re-pin any hard occluded interior pixels cleanly to 0.0 after affine resampling
        warped_occ_keep_roi = np.where(warped_occ_keep_roi < 0.04, 0.0, warped_occ_keep_roi).astype(np.float32)

        # LaMa Neural Jaw/Neck Silhouette Inpainting runs on GPU stage before handing off to CPU VFX workers
        if self.cfg.jaw_inpaint_enabled and target_mask is not None and pred_mask is not None:
            exposed_crop = compute_exposed_jaw_mask(
                target_mask,
                pred_mask,
                dilate_px=self.cfg.jaw_inpaint_dilate_px,
            )
            if float((exposed_crop > 0.25).sum()) >= 16.0:
                if exposed_crop.shape[:2] != (ch, cw):
                    exposed_crop = cv2.resize(exposed_crop, (cw, ch), interpolation=cv2.INTER_LINEAR)
                warped_exposed = cv2.warpAffine(
                    exposed_crop,
                    roi_inv_M,
                    (rw, rh),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                # Never alter foreground hands/hair near the jawline during jaw inpainting
                warped_exposed = warped_exposed * warped_occ_keep_roi
                if float((warped_exposed > 0.25).sum()) >= 16.0:
                    bg_roi = self.inpainter.inpaint(bg_roi, warped_exposed)

        return PreparedCompositeInput(
            swapped_crop_bgr=swapped_crop_bgr,
            target_crop_bgr=target_crop_bgr,
            crop_mask=outer_mask,
            occ_keep_crop=occ_keep_crop,
            stats_mask=stats_mask,
            bg_roi=bg_roi,
            orig_roi_bgr=orig_roi_bgr,
            roi_inv_M=roi_inv_M,
            rx1=rx1,
            ry1=ry1,
            rx2=rx2,
            ry2=ry2,
            track_id=track_id,
            frame_idx=frame_idx,
            warped_outer_roi=warped_outer_roi,
            warped_occ_keep_roi=warped_occ_keep_roi,
        )

    def composite_cpu_stage(self, prep: PreparedCompositeInput) -> tuple[int, int, int, int, np.ndarray]:
        """Pure GIL-free CPU VFX stage: 3D LCT/SOT, directional relighting, grain match & multi-band blend."""
        styled = prep.swapped_crop_bgr
        if self.cfg.color_transfer_mode == "lct":
            styled = lct_color_transfer(styled, prep.target_crop_bgr, mask=prep.stats_mask)
        elif self.cfg.color_transfer_mode == "sot":
            styled = sot_color_transfer(styled, prep.target_crop_bgr, mask=prep.stats_mask)
        elif self.cfg.color_transfer_mode == "lab":
            styled = lab_color_transfer(styled, prep.target_crop_bgr, mask=prep.stats_mask)

        if self.cfg.directional_relight_strength > 1e-4:
            styled = apply_directional_relighting(
                styled,
                prep.target_crop_bgr,
                mask=prep.stats_mask,
                strength=self.cfg.directional_relight_strength,
            )

        if self.cfg.grain_match_strength > 1e-4:
            styled = match_sensor_grain(
                styled,
                prep.target_crop_bgr,
                mask=prep.stats_mask,
                strength=self.cfg.grain_match_strength,
                seed=(prep.frame_idx * 31 + prep.track_id),
            )

        rw, rh = prep.rx2 - prep.rx1, prep.ry2 - prep.ry1
        warped_face = cv2.warpAffine(
            styled, prep.roi_inv_M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        warped_outer = (
            prep.warped_outer_roi
            if prep.warped_outer_roi is not None
            else cv2.warpAffine(
                prep.crop_mask,
                prep.roi_inv_M,
                (rw, rh),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
        )
        warped_occ_keep = prep.warped_occ_keep_roi
        warped_mask = (
            np.clip(warped_outer * warped_occ_keep, 0.0, 1.0).astype(np.float32)
            if warped_occ_keep is not None
            else warped_outer
        )

        if self.cfg.blend_mode == "laplacian":
            blended_roi = laplacian_pyramid_blend(warped_face, prep.bg_roi, warped_mask, levels=5)
        elif self.cfg.blend_mode == "poisson":
            blended_roi = poisson_seamless_blend(warped_face, prep.bg_roi, warped_mask)
        else:
            alpha = np.clip(warped_mask, 0.0, 1.0)[..., None]
            blended_roi = np.clip(
                alpha * warped_face.astype(np.float32) + (1.0 - alpha) * prep.bg_roi.astype(np.float32),
                0.0,
                255.0,
            ).astype(np.uint8)

        # V4.3 Hard Occlusion Clamp: eliminate all 5-level Laplacian / 17px outer-envelope bleed onto hands/hair
        if warped_occ_keep is not None and float(warped_occ_keep.min()) < 0.995:
            k3 = np.clip(warped_occ_keep, 0.0, 1.0)[..., None]
            blended_roi = np.clip(
                np.round(k3 * blended_roi.astype(np.float32) + (1.0 - k3) * prep.orig_roi_bgr.astype(np.float32)),
                0.0,
                255.0,
            ).astype(np.uint8)

        return prep.rx1, prep.ry1, prep.rx2, prep.ry2, blended_roi

    def composite(
        self,
        frame_bgr: np.ndarray,
        swapped_crop_bgr: np.ndarray,
        target_crop_bgr: np.ndarray,
        affine_matrix: np.ndarray,
        *,
        pred_mask: np.ndarray | None = None,
        target_mask: np.ndarray | None = None,
        track_id: int = 0,
        frame_idx: int = 0,
    ) -> np.ndarray:
        """Apply VFX color/relighting/grain in crop space, warp onto tight ROI, blend, and hard-clamp occluders."""
        prep = self.prepare_gpu_stage(
            frame_bgr,
            swapped_crop_bgr,
            target_crop_bgr,
            affine_matrix,
            pred_mask=pred_mask,
            target_mask=target_mask,
            track_id=track_id,
            frame_idx=frame_idx,
        )
        if prep is None:
            return frame_bgr
        rx1, ry1, rx2, ry2, blended_roi = self.composite_cpu_stage(prep)
        out = frame_bgr.copy()
        out[ry1:ry2, rx1:rx2] = blended_roi
        return out
