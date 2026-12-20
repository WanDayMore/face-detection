"""Multi-reference photo face analysis, outlier rejection, and centroid ArcFace embedding fusion."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from face_pipeline.stage1.detector import DetectedFace, compute_frontality_score
from face_pipeline.storage.schemas import ReferencePhotoReport, ReferenceSetMeta

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class _DetectorLike(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]: ...
    def extract_embedding(self, frame_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray: ...


def compute_laplacian_sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def fuse_embeddings(
    embeddings: list[np.ndarray],
    weights: list[float] | None = None,
    outlier_sim_thresh: float = 0.40,
) -> tuple[np.ndarray | None, list[bool], list[float]]:
    """Fuse multiple L2-normalized ArcFace embeddings with outlier rejection.

    Returns:
        centroid: L2-normalized centroid embedding (or None if empty)
        accepted_mask: bool per input embedding indicating acceptance after outlier filter
        similarities: cosine similarity of each embedding to the final centroid
    """
    if not embeddings:
        return None, [], []

    vecs = []
    for e in embeddings:
        arr = np.asarray(e, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(arr))
        vecs.append(arr / n if n > 1e-6 else arr)
    mat = np.stack(vecs, axis=0)  # (N, D)
    w = np.asarray(weights if weights is not None else [1.0] * len(vecs), dtype=np.float32)
    w = np.clip(w, 1e-3, None)

    if len(vecs) <= 2:
        centroid = np.sum(mat * w[:, None], axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-6:
            centroid = centroid / norm
        sims = [float(np.dot(v, centroid)) for v in mat]
        return centroid.astype(np.float32), [True] * len(vecs), sims

    # Initial robust center via coordinate-wise median
    med = np.median(mat, axis=0)
    med_norm = float(np.linalg.norm(med))
    if med_norm > 1e-6:
        med = med / med_norm

    init_sims = [float(np.dot(v, med)) for v in mat]
    accepted = [s >= outlier_sim_thresh for s in init_sims]
    if not any(accepted):
        # Keep the single best-aligned vector if everything fell below threshold
        best_i = int(np.argmax(init_sims))
        accepted[best_i] = True

    kept_mat = mat[accepted]
    kept_w = w[accepted]
    centroid = np.sum(kept_mat * kept_w[:, None], axis=0)
    c_norm = float(np.linalg.norm(centroid))
    if c_norm > 1e-6:
        centroid = centroid / c_norm

    final_sims = [float(np.dot(v, centroid)) for v in mat]
    return centroid.astype(np.float32), accepted, final_sims


def analyze_reference_set(
    ref_set_dir: Path,
    ref_set_id: str,
    name: str,
    detector: _DetectorLike,
    project_root: Path | None = None,
    min_det_score: float = 0.50,
    outlier_sim_thresh: float = 0.40,
) -> ReferenceSetMeta:
    """Scan all reference images in `ref_set_dir`, score quality, reject outliers, and fuse centroid."""
    image_paths = sorted(
        p for p in ref_set_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    reports: list[ReferencePhotoReport] = []
    valid_indices: list[int] = []
    valid_embeddings: list[np.ndarray] = []
    valid_weights: list[float] = []

    for img_path in image_paths:
        rel = (
            img_path.relative_to(project_root).as_posix()
            if project_root is not None
            else img_path.name
        )
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            reports.append(
                ReferencePhotoReport(
                    filename=img_path.name,
                    relative_path=rel,
                    detected=False,
                    accepted=False,
                    reason="Unreadable image file",
                )
            )
            continue

        faces = detector.detect(bgr)
        if not faces:
            reports.append(
                ReferencePhotoReport(
                    filename=img_path.name,
                    relative_path=rel,
                    detected=False,
                    accepted=False,
                    reason="No face detected",
                )
            )
            continue

        # Pick largest high-confidence face in reference photo
        best_face = max(
            faces,
            key=lambda f: f.det_score * float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
        )
        bw = float(best_face.bbox[2] - best_face.bbox[0])
        bh = float(best_face.bbox[3] - best_face.bbox[1])
        face_size = min(bw, bh)
        x1, y1, x2, y2 = [round(float(v)) for v in best_face.bbox]
        crop = bgr[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
        sharpness = compute_laplacian_sharpness(crop) if crop.size > 0 else 0.0

        if best_face.det_score < min_det_score:
            reports.append(
                ReferencePhotoReport(
                    filename=img_path.name,
                    relative_path=rel,
                    detected=True,
                    det_score=round(best_face.det_score, 4),
                    face_size=round(face_size, 1),
                    sharpness=round(sharpness, 1),
                    accepted=False,
                    reason=f"Detection confidence below {min_det_score:.2f}",
                )
            )
            continue

        emb = detector.extract_embedding(bgr, best_face.kps)
        frontality = compute_frontality_score(best_face.kps)
        weight = best_face.det_score * frontality * min(2.0, np.sqrt(max(1.0, sharpness)) / 10.0)

        idx = len(reports)
        reports.append(
            ReferencePhotoReport(
                filename=img_path.name,
                relative_path=rel,
                detected=True,
                det_score=round(best_face.det_score, 4),
                face_size=round(face_size, 1),
                sharpness=round(sharpness, 1),
                accepted=True,
                reason="Accepted",
            )
        )
        valid_indices.append(idx)
        valid_embeddings.append(emb)
        valid_weights.append(float(weight))

    centroid, accepted_mask, sims = fuse_embeddings(
        valid_embeddings,
        weights=valid_weights,
        outlier_sim_thresh=outlier_sim_thresh,
    )

    for local_i, rep_idx in enumerate(valid_indices):
        rep = reports[rep_idx]
        rep.similarity_to_centroid = round(sims[local_i], 4)
        if not accepted_mask[local_i]:
            rep.accepted = False
            rep.reason = f"Outlier identity (similarity {sims[local_i]:.2f} < {outlier_sim_thresh:.2f})"

    accepted_count = sum(1 for r in reports if r.accepted)
    return ReferenceSetMeta(
        ref_set_id=ref_set_id,
        name=name,
        photo_count=len(reports),
        accepted_count=accepted_count,
        photos=reports,
        centroid_embedding=centroid.tolist() if centroid is not None else None,
    )
