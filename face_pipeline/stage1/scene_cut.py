"""Fast HSV histogram + downscaled luma shot-boundary (scene cut) detector."""

from __future__ import annotations

import cv2
import numpy as np


class SceneCutDetector:
    """Detects hard camera cuts so the tracker resets spatial priors and uses Re-ID."""

    def __init__(self, threshold: float = 0.42) -> None:
        self.threshold = threshold
        self._prev_hist: np.ndarray | None = None
        self._prev_small: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_hist = None
        self._prev_small = None

    def update(self, frame_bgr: np.ndarray) -> bool:
        """Return True if the current frame represents a scene cut from the previous frame."""
        small = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

        if self._prev_hist is None or self._prev_small is None:
            self._prev_hist = hist
            self._prev_small = small
            return False

        # Bhattacharyya distance in [0, 1]; higher = larger color distribution jump
        hist_dist = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        # Normalized mean absolute pixel difference in [0, 1]
        luma_diff = float(np.mean(np.abs(small.astype(np.float32) - self._prev_small.astype(np.float32))) / 255.0)
        score = 0.65 * hist_dist + 0.35 * luma_diff

        self._prev_hist = hist
        self._prev_small = small
        return score >= self.threshold
