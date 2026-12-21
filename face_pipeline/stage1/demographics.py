"""FairFace ONNX + InsightFace GenderAge demographic classifier and frontality-weighted per-track aggregator.

All outputs are strictly read-only observational classifications with zero downstream pipeline effect.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from face_pipeline.config import create_onnx_session, resolve_onnx_providers
from face_pipeline.models.registry import ModelRegistry
from face_pipeline.storage.schemas import FaceDemographics

from .detector import align_face_5pt, compute_frontality_score

logger = logging.getLogger(__name__)

FAIRFACE_RACE_LABELS: tuple[str, ...] = (
    "White",
    "Black",
    "Latino_Hispanic",
    "East Asian",
    "Southeast Asian",
    "Indian",
    "Middle Eastern",
)
FAIRFACE_GENDER_LABELS: tuple[Literal["male", "female"], ...] = ("male", "female")
FAIRFACE_AGE_BRACKETS: tuple[str, ...] = (
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70+",
)
FAIRFACE_BRACKET_MIDPOINTS: tuple[float, ...] = (
    1.0,
    6.0,
    14.5,
    24.5,
    34.5,
    44.5,
    54.5,
    64.5,
    75.0,
)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32)
    shifted = arr - np.max(arr)
    exps = np.exp(np.clip(shifted, -60.0, 60.0))
    denom = float(np.sum(exps))
    if denom <= 1e-12:
        return np.full(arr.shape, 1.0 / arr.size, dtype=np.float32)
    return (exps / denom).astype(np.float32)


def _smoothed_one_hot(idx: int, length: int, peak: float = 0.86) -> np.ndarray:
    clamped = max(0, min(length - 1, int(idx)))
    rest = (1.0 - peak) / max(1, length - 1)
    out = np.full((length,), rest, dtype=np.float32)
    out[clamped] = peak
    return out


def age_to_bracket(age: int) -> str:
    if age <= 2:
        return "0-2"
    if age <= 9:
        return "3-9"
    if age <= 19:
        return "10-19"
    if age <= 29:
        return "20-29"
    if age <= 39:
        return "30-39"
    if age <= 49:
        return "40-49"
    if age <= 59:
        return "50-59"
    if age <= 69:
        return "60-69"
    return "70+"


@dataclass
class FairFacePrediction:
    race_probs: np.ndarray  # shape (7,) float32
    gender_probs: np.ndarray  # shape (2,) float32 [male, female]
    age_probs: np.ndarray  # shape (9,) float32


class FairFaceClassifier:
    """ONNX wrapper for FairFace ResNet-34 (7 apparent race classes, 2 gender classes, 9 age brackets)."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        auto_download: bool = True,
        model_path: Path | None = None,
    ) -> None:
        self.registry = model_registry
        self.device = device
        self.auto_download = auto_download
        self._explicit_path = model_path
        self._session: Any = None
        self._unavailable = False
        self._input_name = ""

    def load(self) -> bool:
        if self._session is not None:
            return True
        if self._unavailable:
            return False
        try:
            path = self._explicit_path or self.registry.ensure_model(
                "fairface",
                auto_download=self.auto_download,
            )
            providers = resolve_onnx_providers(self.device)
            self._session = create_onnx_session(path, providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            return True
        except Exception as exc:  # noqa: BLE001 — optional observational model degrades gracefully
            logger.info("FairFace ONNX unavailable (%s); continuing without apparent race model.", exc)
            self._unavailable = True
            return False

    def predict(
        self,
        frame_bgr: np.ndarray,
        bbox: np.ndarray | list[float],
        kps: np.ndarray | None = None,
    ) -> FairFacePrediction | None:
        if not self.load() or self._session is None:
            return None

        crop_224 = self._prepare_crop(frame_bgr, bbox, kps)
        if crop_224 is None:
            return None

        rgb = cv2.cvtColor(crop_224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        inp = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

        outputs = self._session.run(None, {self._input_name: inp})
        return self._decode_outputs(outputs)

    @staticmethod
    def _prepare_crop(
        frame_bgr: np.ndarray,
        bbox: np.ndarray | list[float],
        kps: np.ndarray | None,
    ) -> np.ndarray | None:
        if kps is not None:
            pts = np.asarray(kps, dtype=np.float32)
            if pts.shape == (5, 2):
                aligned, _ = align_face_5pt(frame_bgr, pts, image_size=224)
                return aligned

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        pad = 0.25
        cx1 = max(0, round(x1 - bw * pad))
        cy1 = max(0, round(y1 - bh * pad))
        cx2 = min(w, round(x2 + bw * pad))
        cy2 = min(h, round(y2 + bh * pad))
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        return cv2.resize(frame_bgr[cy1:cy2, cx1:cx2], (224, 224), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _decode_outputs(outputs: list[Any]) -> FairFacePrediction | None:
        if not outputs:
            return None

        # Layout A: Combined [1, 18] logits (7 race + 2 gender + 9 age)
        first = np.asarray(outputs[0]).reshape(-1)
        if len(outputs) == 1 and first.size >= 18:
            return FairFacePrediction(
                race_probs=_softmax(first[:7]),
                gender_probs=_softmax(first[7:9]),
                age_probs=_softmax(first[9:18]),
            )

        # Layout B / C: 3 outputs -> (race, gender, age) either as logits or argmax scalar class IDs
        if len(outputs) >= 3:
            r_raw = np.asarray(outputs[0]).reshape(-1)
            g_raw = np.asarray(outputs[1]).reshape(-1)
            a_raw = np.asarray(outputs[2]).reshape(-1)
            race_p = _softmax(r_raw[:7]) if r_raw.size >= 7 else _smoothed_one_hot(int(r_raw[0]), 7)
            gender_p = _softmax(g_raw[:2]) if g_raw.size >= 2 else _smoothed_one_hot(int(g_raw[0]), 2)
            age_p = _softmax(a_raw[:9]) if a_raw.size >= 9 else _smoothed_one_hot(int(a_raw[0]), 9)
            return FairFacePrediction(race_probs=race_p, gender_probs=gender_p, age_probs=age_p)

        return None


class TrackDemographicsAggregator:
    """Confidence- and frontality-weighted demographic voting accumulator per Track ID."""

    def __init__(self, interval: int = 15, min_race_confidence: float = 0.25) -> None:
        self.interval = max(1, int(interval))
        self.min_race_confidence = float(min_race_confidence)
        self._records: dict[int, dict[str, Any]] = {}

    def should_sample(self, track_id: int, frame_idx: int) -> bool:
        rec = self._records.get(track_id)
        if rec is None:
            return True
        return (frame_idx - int(rec["last_frame"])) >= self.interval

    def update(
        self,
        track_id: int,
        frame_idx: int,
        det_score: float,
        kps: np.ndarray | list[list[float]] | None,
        fairface_pred: FairFacePrediction | None = None,
        genderage_pred: tuple[Literal["female", "male"], int] | None = None,
    ) -> FaceDemographics | None:
        if fairface_pred is None and genderage_pred is None:
            return self.get(track_id)

        frontality = (
            compute_frontality_score(np.asarray(kps, dtype=np.float32))
            if kps is not None
            else 0.6
        )
        # Square frontality so crisp frontal faces dominate over blurry extreme-profile frames
        weight = float(max(0.05, float(det_score) * (frontality**1.5)))

        rec = self._records.get(track_id)
        if rec is None:
            rec = {
                "gender_sums": [0.0, 0.0],  # [male, female]
                "race_sums": [0.0] * len(FAIRFACE_RACE_LABELS),
                "age_bracket_sums": [0.0] * len(FAIRFACE_AGE_BRACKETS),
                "age_num_sum": 0.0,
                "age_num_weight": 0.0,
                "sample_count": 0,
                "last_frame": frame_idx,
            }
            self._records[track_id] = rec

        rec["sample_count"] = int(rec["sample_count"]) + 1
        rec["last_frame"] = int(frame_idx)

        if fairface_pred is not None:
            for idx in range(2):
                rec["gender_sums"][idx] += weight * float(fairface_pred.gender_probs[idx])
            for idx in range(len(FAIRFACE_RACE_LABELS)):
                rec["race_sums"][idx] += weight * float(fairface_pred.race_probs[idx])
            for idx in range(len(FAIRFACE_AGE_BRACKETS)):
                rec["age_bracket_sums"][idx] += weight * float(fairface_pred.age_probs[idx])

            expected_age = float(
                np.sum(fairface_pred.age_probs * np.asarray(FAIRFACE_BRACKET_MIDPOINTS, dtype=np.float32))
            )
            rec["age_num_sum"] += (weight * 0.5) * expected_age
            rec["age_num_weight"] += weight * 0.5

        if genderage_pred is not None:
            ga_gender, ga_age = genderage_pred
            if ga_gender == "female":
                rec["gender_sums"][1] += weight * 0.90
                rec["gender_sums"][0] += weight * 0.10
            else:
                rec["gender_sums"][0] += weight * 0.90
                rec["gender_sums"][1] += weight * 0.10

            rec["age_num_sum"] += weight * float(ga_age)
            rec["age_num_weight"] += weight

            b_label = age_to_bracket(ga_age)
            b_idx = FAIRFACE_AGE_BRACKETS.index(b_label)
            one_hot = _smoothed_one_hot(b_idx, len(FAIRFACE_AGE_BRACKETS), peak=0.75)
            for idx in range(len(FAIRFACE_AGE_BRACKETS)):
                rec["age_bracket_sums"][idx] += (weight * 0.5) * float(one_hot[idx])

        return self.get(track_id)

    def get(self, track_id: int) -> FaceDemographics | None:
        rec = self._records.get(track_id)
        if rec is None or int(rec.get("sample_count", 0)) <= 0:
            return None

        g_arr = np.asarray(rec["gender_sums"], dtype=np.float64)
        g_tot = float(np.sum(g_arr))
        if g_tot > 1e-9:
            male_p = float(g_arr[0] / g_tot)
            female_p = float(g_arr[1] / g_tot)
            gender: Literal["female", "male", "unknown"] = "female" if female_p >= male_p else "male"
            gender_score = round(max(female_p, male_p), 4)
            gender_probs = {"female": round(female_p, 4), "male": round(male_p, 4)}
        else:
            gender = "unknown"
            gender_score = 0.0
            gender_probs = {}

        age_val: int | None = None
        if float(rec["age_num_weight"]) > 1e-9:
            age_val = max(0, min(110, round(float(rec["age_num_sum"]) / float(rec["age_num_weight"]))))

        ab_arr = np.asarray(rec["age_bracket_sums"], dtype=np.float64)
        ab_tot = float(np.sum(ab_arr))
        age_bracket: str | None = None
        age_bracket_probs: dict[str, float] = {}
        if ab_tot > 1e-9:
            norm_ab = ab_arr / ab_tot
            age_bracket = FAIRFACE_AGE_BRACKETS[int(np.argmax(norm_ab))]
            age_bracket_probs = {
                FAIRFACE_AGE_BRACKETS[i]: round(float(norm_ab[i]), 4)
                for i in range(len(FAIRFACE_AGE_BRACKETS))
                if float(norm_ab[i]) >= 0.005
            }
        elif age_val is not None:
            age_bracket = age_to_bracket(age_val)

        r_arr = np.asarray(rec["race_sums"], dtype=np.float64)
        r_tot = float(np.sum(r_arr))
        apparent_race: str | None = None
        race_score: float | None = None
        race_probs: dict[str, float] = {}
        if r_tot > 1e-9:
            norm_r = r_arr / r_tot
            best_r_idx = int(np.argmax(norm_r))
            top_p = float(norm_r[best_r_idx])
            race_probs = {
                FAIRFACE_RACE_LABELS[i]: round(float(norm_r[i]), 4)
                for i in np.argsort(-norm_r)
                if float(norm_r[i]) >= 0.005
            }
            if top_p >= self.min_race_confidence:
                apparent_race = FAIRFACE_RACE_LABELS[best_r_idx]
                race_score = round(top_p, 4)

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
            sample_count=int(rec["sample_count"]),
        )

    def export_state(self) -> dict[str, Any]:
        return {str(tid): dict(val) for tid, val in self._records.items()}

    def load_state(self, state: dict[str, Any] | None) -> None:
        self._records.clear()
        if not state:
            return
        for raw_tid, val in state.items():
            try:
                tid = int(raw_tid)
                if isinstance(val, dict):
                    self._records[tid] = {
                        "gender_sums": list(val.get("gender_sums", [0.0, 0.0])),
                        "race_sums": list(val.get("race_sums", [0.0] * len(FAIRFACE_RACE_LABELS))),
                        "age_bracket_sums": list(
                            val.get("age_bracket_sums", [0.0] * len(FAIRFACE_AGE_BRACKETS))
                        ),
                        "age_num_sum": float(val.get("age_num_sum", 0.0)),
                        "age_num_weight": float(val.get("age_num_weight", 0.0)),
                        "sample_count": int(val.get("sample_count", 0)),
                        "last_frame": int(val.get("last_frame", -999999)),
                    }
            except (TypeError, ValueError):
                continue
