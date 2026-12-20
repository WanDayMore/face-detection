"""Phase 7.3 tests: BiSeNet 19-class semantic parsing, hair/glasses exclusion & XSeg composition."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from face_pipeline.dense.parser import (
    BiSeNetFaceParser,
    mask_from_parsing_map,
)
from face_pipeline.stage2.blending import FaceCompositor


def test_mask_from_parsing_map_excludes_hair_and_glasses_keeps_face():
    # Build synthetic 128x128 19-class parsing map:
    # - top rows: hair (class 17)
    # - center face: skin (class 1), eyes (4,5), nose (10), lips (12,13)
    # - glasses frame band across eyes: class 6
    pmap = np.zeros((128, 128), dtype=np.uint8)
    pmap[20:110, 24:104] = 1   # skin
    pmap[0:38, :] = 17         # hair hanging over forehead
    pmap[46:54, 30:98] = 6     # eyeglasses frame across eyes
    pmap[82:94, 48:80] = 12    # lips

    mask = mask_from_parsing_map(pmap, exclude_hair=True, exclude_glasses=True, blur_px=1)
    assert mask.shape == (128, 128)
    assert float(mask[15, 64]) == 0.0   # hair excluded
    assert float(mask[50, 64]) == 0.0   # glasses excluded
    assert float(mask[70, 64]) == 1.0   # cheek/nose skin preserved
    assert float(mask[88, 64]) == 1.0   # lips preserved

    # Combining with an XSeg occlusion mask (e.g. hand covering right half) preserves hand too
    xseg = np.ones((128, 128), dtype=np.float32)
    xseg[:, 80:] = 0.0
    combined = mask_from_parsing_map(pmap, xseg_mask=xseg, blur_px=1)
    assert float(combined[70, 50]) == 1.0  # unoccluded left cheek
    assert float(combined[70, 90]) == 0.0  # hand-occluded right cheek excluded


def test_bisenet_parser_mocked_onnx_and_graceful_fallback():
    crop = np.full((128, 128, 3), 120, dtype=np.uint8)

    # Graceful fallback when ONNX weights are not loaded
    unloaded = BiSeNetFaceParser()
    assert unloaded.is_loaded is False
    fb_mask = unloaded.build_semantic_face_mask(crop)
    assert fb_mask.shape == (128, 128)
    assert float(fb_mask[64, 64]) > 0.9
    assert float(fb_mask[0, 0]) < 0.05

    # Mocked ONNX BiSeNet session returning logits predicting skin (1) in center & hair (17) at top
    parser = BiSeNetFaceParser()
    mock_sess = MagicMock()
    logits = np.zeros((1, 19, 64, 64), dtype=np.float32)
    logits[0, 0, :, :] = 1.0        # background default
    logits[0, 1, 16:56, 12:52] = 5.0  # skin
    logits[0, 17, 0:24, :] = 10.0     # hair bangs over upper forehead
    mock_sess.run.return_value = [logits]
    parser._session = mock_sess
    parser._input_name = "input"
    parser._input_size = 64

    comp = FaceCompositor(use_occlusion_mask=True, color_transfer=False)
    xseg_fb = comp.build_soft_mask(crop)
    sem_mask = parser.build_semantic_face_mask(crop, xseg_mask=xseg_fb, blur_px=3)
    assert sem_mask.shape == (128, 128)
    assert float(sem_mask[20, 64]) < 0.1  # hair region protected
    assert float(sem_mask[80, 64]) > 0.8  # clean lower face swapped
