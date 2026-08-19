"""Optional, local face-similarity verification for IdentitySeed candidates.

The verifier never uploads a reference or generated image. It is deliberately
optional: the generator works with its five references even when InsightFace is
not installed, but only a configured verifier may attach a similarity score.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from identity_core import reference_weights


class FaceVerifierUnavailable(RuntimeError):
    """Raised when an explicitly requested local verifier cannot start."""


@dataclass(frozen=True)
class ReferenceProfile:
    embedding: Any
    used_angles: tuple[str, ...]
    missing_angles: tuple[str, ...]


class DisabledFaceVerifier:
    enabled = False
    label = "off"
    reason = "Face verifier is disabled; candidates keep generation order."

    def build_reference_profile(self, _references: Mapping[str, Path], _requested_angle: str) -> ReferenceProfile | None:
        return None

    def score_image(self, _payload: bytes, _profile: ReferenceProfile | None) -> tuple[float | None, str]:
        return None, self.reason


class InsightFaceVerifier:
    """Small wrapper around InsightFace, loaded only when a job needs it."""

    enabled = True
    label = "insightface"

    def __init__(self, *, use_cuda: bool, model_name: str = "buffalo_l") -> None:
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
            from insightface.app import FaceAnalysis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise FaceVerifierUnavailable(
                "Install backend/requirements-face.txt or set IDENTITY_FACE_SCORER=off."
            ) from exc

        self._cv2 = cv2
        self._np = np
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        try:
            self._app = FaceAnalysis(name=model_name, providers=providers)
            self._app.prepare(ctx_id=0 if use_cuda else -1, det_size=(640, 640))
        except Exception as exc:  # pragma: no cover - depends on local CUDA/model setup
            raise FaceVerifierUnavailable(f"Could not start InsightFace: {exc}") from exc

    @staticmethod
    def _largest_face(faces: list[Any]) -> Any:
        return max(
            faces,
            key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])),
        )

    def _embedding(self, payload: bytes) -> tuple[Any | None, str | None]:
        image = self._cv2.imdecode(self._np.frombuffer(payload, dtype=self._np.uint8), self._cv2.IMREAD_COLOR)
        if image is None:
            return None, "Image could not be decoded for face verification."
        faces = self._app.get(image)
        if not faces:
            return None, "No face was detected for similarity verification."
        face = self._largest_face(faces)
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = self._np.asarray(face.embedding, dtype=self._np.float32)
            norm = float(self._np.linalg.norm(embedding))
            if norm <= 0:
                return None, "The detected face did not provide a usable embedding."
            embedding = embedding / norm
        return self._np.asarray(embedding, dtype=self._np.float32), None

    def build_reference_profile(
        self,
        references: Mapping[str, Path],
        requested_angle: str,
    ) -> ReferenceProfile | None:
        weights = reference_weights(requested_angle)
        vector = None
        used_angles: list[str] = []
        missing_angles: list[str] = []
        for angle, path in references.items():
            embedding, _reason = self._embedding(path.read_bytes())
            if embedding is None:
                missing_angles.append(angle)
                continue
            weighted = embedding * weights.get(angle, 0.0)
            vector = weighted if vector is None else vector + weighted
            used_angles.append(angle)
        if vector is None:
            return None
        norm = float(self._np.linalg.norm(vector))
        if norm <= 0:
            return None
        return ReferenceProfile(
            embedding=vector / norm,
            used_angles=tuple(used_angles),
            missing_angles=tuple(missing_angles),
        )

    def score_image(self, payload: bytes, profile: ReferenceProfile | None) -> tuple[float | None, str]:
        if profile is None:
            return None, "Reference faces could not be prepared for similarity verification."
        embedding, reason = self._embedding(payload)
        if embedding is None:
            return None, reason or "No candidate face was available for verification."
        cosine = float(self._np.dot(profile.embedding, embedding))
        # A 0..1 presentation scale is clearer in the app. It remains a local
        # ranking signal, not an assertion of identity or a biometric match.
        score = max(0.0, min(1.0, (cosine + 1.0) / 2.0))
        return round(score, 4), "Local InsightFace similarity score."


def create_face_verifier(mode: str, *, use_cuda: bool, model_name: str) -> DisabledFaceVerifier | InsightFaceVerifier:
    normalized = mode.strip().lower()
    if normalized in {"", "off", "none", "disabled"}:
        return DisabledFaceVerifier()
    if normalized != "insightface":
        raise FaceVerifierUnavailable("IDENTITY_FACE_SCORER must be 'off' or 'insightface'.")
    return InsightFaceVerifier(use_cuda=use_cuda, model_name=model_name)
