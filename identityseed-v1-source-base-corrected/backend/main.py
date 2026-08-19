from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote, urlencode

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from dataset_core import DatasetPromptVariation, build_dataset_variations
from face_verifier import DisabledFaceVerifier, FaceVerifierUnavailable, InsightFaceVerifier, create_face_verifier
from identity_core import (
    REFERENCE_ANGLES,
    Reference,
    candidate_seeds,
    patch_workflow,
    rank_candidate_indexes,
    validate_bindings,
    validate_reference_angles,
)
from universal_core import MAX_UNIVERSAL_REFERENCES, VisualReference, patch_universal_workflow, validate_universal_bindings


ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("IDENTITY_DATA_DIR", ROOT / "data"))
PROJECTS_DIR = DATA_DIR / "projects"
JOBS_DIR = DATA_DIR / "jobs"
DATASETS_DIR = DATA_DIR / "datasets"
REFERENCE_SETS_DIR = DATA_DIR / "reference_sets"
MAX_REFERENCE_BYTES = int(os.getenv("MAX_REFERENCE_BYTES", 16 * 1024 * 1024))
COMFYUI_URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
IDENTITY_WORKFLOW_PATH = os.getenv("IDENTITY_WORKFLOW_PATH", "")
IDENTITY_BINDINGS_PATH = os.getenv("IDENTITY_BINDINGS_PATH", "")
DATASET_WORKFLOW_PATH = os.getenv("IDENTITY_DATASET_WORKFLOW_PATH", "")
DATASET_BINDINGS_PATH = os.getenv("IDENTITY_DATASET_BINDINGS_PATH", "")
UNIVERSAL_WORKFLOW_PATH = os.getenv("IDENTITY_UNIVERSAL_WORKFLOW_PATH", "")
UNIVERSAL_BINDINGS_PATH = os.getenv("IDENTITY_UNIVERSAL_BINDINGS_PATH", "")
POLL_TIMEOUT_SECONDS = int(os.getenv("IDENTITY_POLL_TIMEOUT_SECONDS", "180"))
MAX_CANDIDATES = int(os.getenv("IDENTITY_MAX_CANDIDATES", "4"))
MAX_DATASET_IMAGES = int(os.getenv("IDENTITY_DATASET_MAX_IMAGES", "24"))
API_TOKEN = os.getenv("IDENTITY_API_TOKEN", "").strip()
FACE_SCORER_MODE = os.getenv("IDENTITY_FACE_SCORER", "off")
FACE_SCORER_USE_CUDA = os.getenv("IDENTITY_FACE_SCORER_CUDA", "true").strip().lower() not in {"0", "false", "no"}
FACE_SCORER_MODEL = os.getenv("IDENTITY_INSIGHTFACE_MODEL", "buffalo_l")

for directory in (PROJECTS_DIR, JOBS_DIR, DATASETS_DIR, REFERENCE_SETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

ReferenceAngle = Literal[
    "front",
    "three_quarter_left",
    "three_quarter_right",
    "left_profile",
    "right_profile",
]
JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
JobKind = Literal["generation", "dataset", "universal"]

GENERATION_LOCK = asyncio.Lock()
JOB_TASKS: dict[str, asyncio.Task[None]] = {}
CANCELLED_JOB_IDS: set[str] = set()
FACE_VERIFIER: DisabledFaceVerifier | InsightFaceVerifier | None = None
FACE_VERIFIER_ERROR: str | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # A ComfyUI queue cannot safely resume after a backend restart. Mark any
    # incomplete persisted tasks honestly instead of pretending they continue.
    for metadata_path in JOBS_DIR.glob("*.json"):
        try:
            job = GenerationJob.model_validate_json(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if job.status in {"queued", "running"}:
            job.status = "failed"
            job.error = "IdentitySeed backend was restarted before this generation completed."
            job.finished_at = time.time()
            _save_job(job)
    yield


app = FastAPI(title="IdentitySeed", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReferenceRecord(BaseModel):
    angle: ReferenceAngle
    filename: str
    content_type: str


class IdentityProject(BaseModel):
    id: str
    name: str
    created_at: float
    references: list[ReferenceRecord]


class VisualReferenceRecord(BaseModel):
    index: int = Field(ge=1, le=MAX_UNIVERSAL_REFERENCES)
    label: str = Field(min_length=1, max_length=160)
    filename: str
    content_type: str


class VisualReferenceSet(BaseModel):
    id: str
    name: str
    created_at: float
    references: list[VisualReferenceRecord]


class GenerateRequest(BaseModel):
    project_id: str
    prompt: str = Field(min_length=1, max_length=4000)
    requested_angle: ReferenceAngle = "front"
    identity_strength: float = Field(default=0.92, ge=0.1, le=1.5)
    width: int = Field(default=768, ge=512, le=1536, multiple_of=64)
    height: int = Field(default=1024, ge=512, le=1536, multiple_of=64)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    candidate_count: int = Field(default=4, ge=1, le=MAX_CANDIDATES)


class DatasetRequest(BaseModel):
    """Create a LoRA-ready batch from the same five reference photos."""

    project_id: str
    prompt: str = Field(
        default="natural realistic portrait, everyday styling",
        min_length=1,
        max_length=4000,
    )
    identity_strength: float = Field(default=0.98, ge=0.1, le=1.5)
    width: int = Field(default=768, ge=512, le=1536, multiple_of=64)
    height: int = Field(default=1024, ge=512, le=1536, multiple_of=64)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    image_count: int = Field(default=16, ge=1, le=MAX_DATASET_IMAGES)


class UniversalGenerateRequest(BaseModel):
    reference_set_id: str
    prompt: str = Field(min_length=1, max_length=4000)
    width: int = Field(default=768, ge=512, le=1536, multiple_of=64)
    height: int = Field(default=1024, ge=512, le=1536, multiple_of=64)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    candidate_count: int = Field(default=4, ge=1, le=MAX_CANDIDATES)


class DatasetVariationRecord(BaseModel):
    requested_angle: ReferenceAngle
    prompt: str
    caption: str


class GenerationCandidate(BaseModel):
    id: str
    prompt_id: str
    filename: str
    subfolder: str = ""
    image_type: str = "output"
    seed: int
    similarity_score: float | None = None
    score_reason: str | None = None
    rank: int | None = None
    dataset_filename: str | None = None
    caption: str | None = None


class GenerationCandidateView(GenerationCandidate):
    image_url: str


class GenerationJob(BaseModel):
    id: str
    project_id: str
    kind: JobKind = "generation"
    dataset_id: str | None = None
    reference_set_id: str | None = None
    prompt: str
    requested_angle: ReferenceAngle
    identity_strength: float
    width: int
    height: int
    base_seed: int
    seeds: list[int]
    candidate_count: int
    status: JobStatus = "queued"
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    completed_candidates: int = 0
    current_prompt_id: str | None = None
    cancel_requested: bool = False
    face_scorer: str = "off"
    face_scorer_detail: str | None = None
    dataset_variations: list[DatasetVariationRecord] = Field(default_factory=list)
    candidates: list[GenerationCandidate] = Field(default_factory=list)
    error: str | None = None


class GenerationJobView(BaseModel):
    id: str
    project_id: str
    kind: JobKind
    dataset_id: str | None
    reference_set_id: str | None
    prompt: str
    requested_angle: ReferenceAngle
    identity_strength: float
    width: int
    height: int
    base_seed: int
    seeds: list[int]
    candidate_count: int
    status: JobStatus
    created_at: float
    started_at: float | None
    finished_at: float | None
    completed_candidates: int
    current_prompt_id: str | None
    cancel_requested: bool
    face_scorer: str
    face_scorer_detail: str | None
    dataset_variations: list[DatasetVariationRecord]
    candidates: list[GenerationCandidateView]
    error: str | None


class GenerationCancelled(Exception):
    """Internal control flow for a user cancellation."""


async def require_api_token(
    x_identity_token: Annotated[str | None, Header()] = None,
) -> None:
    if API_TOKEN and not (x_identity_token and secrets.compare_digest(x_identity_token, API_TOKEN)):
        raise HTTPException(status_code=401, detail="IdentitySeed token is missing or invalid.")


def _safe_suffix(upload: UploadFile) -> str:
    content_type = (upload.content_type or "").lower()
    if content_type == "image/jpeg":
        return ".jpg"
    if content_type == "image/png":
        return ".png"
    if content_type == "image/webp":
        return ".webp"
    raise HTTPException(status_code=415, detail="Only JPEG, PNG, and WebP reference photos are allowed.")


async def _save_upload(upload: UploadFile, destination: Path) -> None:
    payload = await upload.read(MAX_REFERENCE_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="A selected reference is empty.")
    if len(payload) > MAX_REFERENCE_BYTES:
        raise HTTPException(status_code=413, detail="Each reference image must be 16 MB or smaller.")
    destination.write_bytes(payload)


def _project_path(project_id: str) -> Path:
    candidate = PROJECTS_DIR / project_id
    if candidate.parent != PROJECTS_DIR or not candidate.exists():
        raise HTTPException(status_code=404, detail="Identity project was not found.")
    return candidate


def _reference_set_path(reference_set_id: str) -> Path:
    candidate = REFERENCE_SETS_DIR / reference_set_id
    if candidate.parent != REFERENCE_SETS_DIR or not candidate.exists():
        raise HTTPException(status_code=404, detail="Reference set was not found.")
    return candidate


def _job_path(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Generation was not found.")
    return JOBS_DIR / f"{job_id}.json"


def _load_project(project_id: str) -> IdentityProject:
    project_path = _project_path(project_id)
    try:
        return IdentityProject.model_validate_json((project_path / "project.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="Identity project metadata is invalid.") from exc


def _load_reference_set(reference_set_id: str) -> VisualReferenceSet:
    reference_set_path = _reference_set_path(reference_set_id)
    try:
        return VisualReferenceSet.model_validate_json((reference_set_path / "reference_set.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="Reference set metadata is invalid.") from exc


def _load_job(job_id: str) -> GenerationJob:
    path = _job_path(job_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Generation was not found.")
    try:
        return GenerationJob.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="Generation metadata is invalid.") from exc


def _save_job(job: GenerationJob) -> None:
    path = _job_path(job.id)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(job.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_json_file(path_value: str, description: str) -> dict:
    if not path_value:
        raise HTTPException(status_code=503, detail=f"{description} is not configured.")
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"{description} was not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=503, detail=f"{description} is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=503, detail=f"{description} must be a JSON object.")
    return payload


def _validate_generation_runtime() -> tuple[dict, dict]:
    workflow = _load_json_file(IDENTITY_WORKFLOW_PATH, "Identity workflow")
    bindings = _load_json_file(IDENTITY_BINDINGS_PATH, "Identity bindings")
    missing = validate_bindings(bindings)
    if missing:
        raise HTTPException(
            status_code=503,
            detail="Identity workflow is incomplete: " + ", ".join(missing),
        )
    return workflow, bindings


def _validate_dataset_runtime() -> tuple[dict, dict]:
    workflow = _load_json_file(DATASET_WORKFLOW_PATH, "Dataset workflow")
    bindings = _load_json_file(DATASET_BINDINGS_PATH, "Dataset bindings")
    missing = validate_bindings(bindings)
    if missing:
        raise HTTPException(
            status_code=503,
            detail="Dataset workflow is incomplete: " + ", ".join(missing),
        )
    return workflow, bindings


def _validate_universal_runtime() -> tuple[dict, dict]:
    workflow = _load_json_file(UNIVERSAL_WORKFLOW_PATH, "Universal reference workflow")
    bindings = _load_json_file(UNIVERSAL_BINDINGS_PATH, "Universal reference bindings")
    missing = validate_universal_bindings(bindings)
    if missing:
        raise HTTPException(
            status_code=503,
            detail="Universal reference workflow is incomplete: " + ", ".join(missing),
        )
    return workflow, bindings


def _validate_job_runtime(job: GenerationJob) -> tuple[dict, dict]:
    if job.kind == "dataset":
        return _validate_dataset_runtime()
    if job.kind == "universal":
        return _validate_universal_runtime()
    return _validate_generation_runtime()


def _dataset_path(dataset_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", dataset_id):
        raise HTTPException(status_code=404, detail="Dataset was not found.")
    return DATASETS_DIR / dataset_id


def _atomic_write_json(destination: Path, payload: object) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)


def _prepare_dataset(job: GenerationJob, project: IdentityProject, project_dir: Path) -> Path:
    """Create a trainer-compatible directory without changing source photos."""

    if not job.dataset_id:
        raise HTTPException(status_code=500, detail="Dataset job is missing its dataset ID.")
    dataset_dir = _dataset_path(job.dataset_id)
    references_dir = dataset_dir / "references"
    targets_dir = dataset_dir / "targets"
    references_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)

    for record in project.references:
        source = project_dir / record.filename
        suffix = source.suffix.lower()
        destination = references_dir / f"{record.angle}{suffix}"
        if not destination.exists():
            shutil.copy2(source, destination)

    metadata_path = dataset_dir / "dataset.json"
    if not metadata_path.exists():
        _atomic_write_json(
            metadata_path,
            {
                "id": job.dataset_id,
                "project_id": project.id,
                "project_name": project.name,
                "created_at": job.created_at,
                "base_prompt": job.prompt,
                "generator": "IdentitySeed Flux.2 multi-reference dataset mode",
            },
        )
    return dataset_dir


def _target_suffix(source_name: str) -> str:
    suffix = Path(source_name).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".png"


def _next_target_path(dataset_dir: Path, source_name: str) -> Path:
    targets_dir = dataset_dir / "targets"
    existing = [path for path in targets_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    return targets_dir / f"{len(existing) + 1:04d}{_target_suffix(source_name)}"


def _write_dataset_caption(dataset_dir: Path, filename: str, caption: str) -> None:
    captions_path = dataset_dir / "captions.json"
    captions: dict[str, str] = {}
    if captions_path.is_file():
        try:
            loaded = json.loads(captions_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=500, detail="Existing dataset captions are invalid JSON.") from exc
        if isinstance(loaded, dict) and all(isinstance(key, str) and isinstance(value, str) for key, value in loaded.items()):
            captions = loaded
        else:
            raise HTTPException(status_code=500, detail="Existing dataset captions have an invalid format.")
    captions[filename] = caption
    _atomic_write_json(captions_path, captions)


async def _persist_dataset_candidate(
    client: httpx.AsyncClient,
    candidate: GenerationCandidate,
    dataset_dir: Path,
    caption: str,
) -> None:
    target_path = _next_target_path(dataset_dir, candidate.filename)
    payload = await _comfy_image_bytes(client, candidate)
    target_path.write_bytes(payload)
    _write_dataset_caption(dataset_dir, target_path.name, caption)
    candidate.dataset_filename = target_path.name
    candidate.caption = caption


async def _upload_to_comfy(client: httpx.AsyncClient, source: Path, upload_name: str) -> str:
    with source.open("rb") as image_file:
        response = await client.post(
            "/upload/image",
            data={"overwrite": "true"},
            files={"image": (upload_name, image_file, "application/octet-stream")},
        )
    response.raise_for_status()
    payload = response.json()
    name = payload.get("name")
    if not isinstance(name, str) or not name:
        raise HTTPException(status_code=502, detail="ComfyUI did not return an uploaded image name.")
    return name


def _history_images(history: dict, prompt_id: str) -> list[dict]:
    task = history.get(prompt_id, {})
    result: list[dict] = []
    for output in task.get("outputs", {}).values():
        for image in output.get("images", []):
            if image.get("filename"):
                result.append(image)
    return result


async def _wait_for_comfy_images(client: httpx.AsyncClient, prompt_id: str, job_id: str) -> list[dict]:
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if job_id in CANCELLED_JOB_IDS:
            raise GenerationCancelled()
        response = await client.get(f"/history/{prompt_id}")
        response.raise_for_status()
        images = _history_images(response.json(), prompt_id)
        if images:
            return images
        await asyncio.sleep(0.8)
    raise HTTPException(status_code=504, detail="ComfyUI did not finish the IdentitySeed generation in time.")


async def _comfy_image_bytes(client: httpx.AsyncClient, candidate: GenerationCandidate) -> bytes:
    response = await client.get(
        "/view",
        params={
            "filename": candidate.filename,
            "subfolder": candidate.subfolder,
            "type": candidate.image_type,
        },
    )
    response.raise_for_status()
    return response.content


def _get_face_verifier() -> DisabledFaceVerifier | InsightFaceVerifier:
    global FACE_VERIFIER, FACE_VERIFIER_ERROR
    if FACE_VERIFIER is not None:
        return FACE_VERIFIER
    try:
        FACE_VERIFIER = create_face_verifier(
            FACE_SCORER_MODE,
            use_cuda=FACE_SCORER_USE_CUDA,
            model_name=FACE_SCORER_MODEL,
        )
    except FaceVerifierUnavailable as exc:
        FACE_VERIFIER_ERROR = str(exc)
        FACE_VERIFIER = DisabledFaceVerifier()
    return FACE_VERIFIER


def _is_cancelled(job_id: str) -> bool:
    return job_id in CANCELLED_JOB_IDS


def _mark_cancelled(job: GenerationJob) -> None:
    job.status = "cancelled"
    job.finished_at = time.time()
    job.current_prompt_id = None
    _save_job(job)


def _rank_candidates(job: GenerationJob) -> None:
    order = rank_candidate_indexes([candidate.similarity_score for candidate in job.candidates])
    ranked = [job.candidates[index] for index in order]
    for rank, candidate in enumerate(ranked, start=1):
        candidate.rank = rank
    job.candidates = ranked


async def _run_generation(job_id: str) -> None:
    """Run candidates sequentially so a 16 GB GPU is not hit by parallel jobs."""

    try:
        async with GENERATION_LOCK:
            job = _load_job(job_id)
            if _is_cancelled(job_id) or job.cancel_requested:
                _mark_cancelled(job)
                return

            workflow, bindings = _validate_job_runtime(job)
            project: IdentityProject | None = None
            reference_set: VisualReferenceSet | None = None
            if job.kind == "universal":
                if not job.reference_set_id:
                    raise HTTPException(status_code=500, detail="Universal generation is missing its reference set ID.")
                reference_set = _load_reference_set(job.reference_set_id)
                source_dir = _reference_set_path(reference_set.id)
            else:
                project = _load_project(job.project_id)
                source_dir = _project_path(project.id)
            dataset_dir: Path | None = None
            if job.kind == "dataset":
                if len(job.dataset_variations) != len(job.seeds):
                    raise HTTPException(status_code=500, detail="Dataset job variations do not match its image count.")
                if project is None:  # pragma: no cover - guarded by job kind
                    raise HTTPException(status_code=500, detail="Dataset project was not loaded.")
                dataset_dir = _prepare_dataset(job, project, source_dir)
            job.status = "running"
            job.started_at = time.time()
            job.error = None
            _save_job(job)

            verifier: DisabledFaceVerifier | InsightFaceVerifier | None = None
            if job.kind == "generation":
                verifier = _get_face_verifier()
                job.face_scorer = verifier.label
                if FACE_VERIFIER_ERROR:
                    job.face_scorer_detail = FACE_VERIFIER_ERROR
                elif not verifier.enabled:
                    job.face_scorer_detail = verifier.reason
            elif job.kind == "dataset":
                # Keep every finished image in a dataset. Ranking can hide
                # useful pose/lighting examples and would bias every varied
                # camera view toward the frontal reference.
                job.face_scorer = "off"
                job.face_scorer_detail = "Dataset mode preserves every completed frame and its caption for manual review before LoRA training."
            else:
                job.face_scorer = "off"
                job.face_scorer_detail = "Universal reference mode uses all active references but does not apply face-score ranking."
            _save_job(job)

            async with httpx.AsyncClient(base_url=COMFYUI_URL, timeout=httpx.Timeout(120.0)) as client:
                references: list[Reference] = []
                universal_references: list[VisualReference] = []
                reference_paths: dict[str, Path] = {}
                if reference_set is not None:
                    for record in reference_set.references:
                        source = source_dir / record.filename
                        upload_name = f"identityseed_{job.id}_reference_{record.index}{source.suffix.lower()}"
                        comfy_name = await _upload_to_comfy(client, source, upload_name)
                        universal_references.append(
                            VisualReference(index=record.index, label=record.label, comfy_name=comfy_name)
                        )
                else:
                    if project is None:  # pragma: no cover - guarded by job kind
                        raise HTTPException(status_code=500, detail="Identity project was not loaded.")
                    for record in project.references:
                        source = source_dir / record.filename
                        # ComfyUI's upload folder is shared between projects. A
                        # project+job name prevents two identities overwriting one
                        # another while they are waiting in the local queue.
                        upload_name = f"identityseed_{job.id}_{record.angle}{source.suffix.lower()}"
                        comfy_name = await _upload_to_comfy(client, source, upload_name)
                        references.append(Reference(angle=record.angle, comfy_name=comfy_name))
                        reference_paths[record.angle] = source

                profile = None
                if verifier and verifier.enabled:
                    profile = await asyncio.to_thread(
                        verifier.build_reference_profile,
                        reference_paths,
                        job.requested_angle,
                    )
                    if profile is None:
                        job.face_scorer_detail = "Face scorer is installed, but the reference set did not yield a usable face profile."
                    elif profile.missing_angles:
                        job.face_scorer_detail = "No face was found in: " + ", ".join(profile.missing_angles)
                    else:
                        job.face_scorer_detail = "All five reference faces were used for local candidate ranking."
                    _save_job(job)

                for candidate_index, seed in enumerate(job.seeds, start=1):
                    if _is_cancelled(job_id):
                        _mark_cancelled(_load_job(job_id))
                        return
                    variation = job.dataset_variations[candidate_index - 1] if job.kind == "dataset" else None
                    if job.kind == "universal":
                        patched = patch_universal_workflow(
                            workflow,
                            bindings,
                            prompt=job.prompt,
                            width=job.width,
                            height=job.height,
                            seed=seed,
                            references=universal_references,
                        )
                    else:
                        patched = patch_workflow(
                            workflow,
                            bindings,
                            prompt=variation.prompt if variation else job.prompt,
                            width=job.width,
                            height=job.height,
                            seed=seed,
                            identity_strength=job.identity_strength,
                            references=references,
                            requested_angle=variation.requested_angle if variation else job.requested_angle,
                        )
                    queue = await client.post("/prompt", json={"prompt": patched, "client_id": str(uuid.uuid4())})
                    queue.raise_for_status()
                    prompt_id = queue.json().get("prompt_id")
                    if not isinstance(prompt_id, str) or not prompt_id:
                        raise HTTPException(status_code=502, detail="ComfyUI did not return a prompt ID.")
                    job.current_prompt_id = prompt_id
                    _save_job(job)
                    images = await _wait_for_comfy_images(client, prompt_id, job_id)
                    job.current_prompt_id = None
                    for image in images:
                        candidate = GenerationCandidate(
                            id=uuid.uuid4().hex,
                            prompt_id=prompt_id,
                            filename=str(image["filename"]),
                            subfolder=str(image.get("subfolder", "")),
                            image_type=str(image.get("type", "output")),
                            seed=seed,
                        )
                        if job.kind == "dataset":
                            if dataset_dir is None or variation is None:  # pragma: no cover - guarded above
                                raise HTTPException(status_code=500, detail="Dataset output directory was not prepared.")
                            await _persist_dataset_candidate(client, candidate, dataset_dir, variation.caption)
                            candidate.score_reason = "Saved as a LoRA dataset target; review this frame manually before training."
                        elif job.kind == "universal":
                            candidate.score_reason = "Generated from the active visual reference set; no face-score ranking was applied."
                        elif verifier and verifier.enabled:
                            try:
                                payload = await _comfy_image_bytes(client, candidate)
                                score, reason = await asyncio.to_thread(verifier.score_image, payload, profile)
                                candidate.similarity_score = score
                                candidate.score_reason = reason
                            except Exception as exc:  # pragma: no cover - connection/model specific
                                candidate.score_reason = f"Candidate could not be ranked locally: {exc}"
                        elif verifier:
                            candidate.score_reason = verifier.reason
                        job.candidates.append(candidate)
                    job.completed_candidates = candidate_index
                    _save_job(job)

            _rank_candidates(job)
            job.status = "completed"
            job.finished_at = time.time()
            job.current_prompt_id = None
            _save_job(job)
    except GenerationCancelled:
        _mark_cancelled(_load_job(job_id))
    except HTTPException as exc:
        job = _load_job(job_id)
        job.status = "failed"
        job.error = str(exc.detail)
        job.finished_at = time.time()
        job.current_prompt_id = None
        _save_job(job)
    except httpx.HTTPError as exc:
        job = _load_job(job_id)
        job.status = "failed"
        job.error = f"ComfyUI connection failed: {exc}"
        job.finished_at = time.time()
        job.current_prompt_id = None
        _save_job(job)
    except Exception as exc:  # pragma: no cover - guard the background task in production
        job = _load_job(job_id)
        job.status = "failed"
        job.error = f"Unexpected IdentitySeed error: {exc}"
        job.finished_at = time.time()
        job.current_prompt_id = None
        _save_job(job)
    finally:
        CANCELLED_JOB_IDS.discard(job_id)


async def _delete_comfy_prompt(prompt_id: str) -> None:
    try:
        async with httpx.AsyncClient(base_url=COMFYUI_URL, timeout=httpx.Timeout(5.0)) as client:
            await client.post("/queue", json={"delete": [prompt_id]})
    except httpx.HTTPError:
        # The worker will still stop before it queues the next candidate.
        pass


def _candidate_url(request: Request, job: GenerationJob, candidate: GenerationCandidate) -> str:
    if job.dataset_id and candidate.dataset_filename:
        return (
            f"{str(request.base_url).rstrip('/')}/identity/datasets/"
            f"{job.dataset_id}/output/{quote(candidate.dataset_filename)}"
        )
    query = urlencode(
        {
            "filename": candidate.filename,
            "subfolder": candidate.subfolder,
            "type": candidate.image_type,
        }
    )
    return f"{str(request.base_url).rstrip('/')}/identity/output?{query}"


def _job_view(job: GenerationJob, request: Request) -> GenerationJobView:
    return GenerationJobView(
        **job.model_dump(exclude={"candidates"}),
        candidates=[
            GenerationCandidateView(**candidate.model_dump(), image_url=_candidate_url(request, job, candidate))
            for candidate in job.candidates
        ],
    )


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "identityseed"}


@app.get("/identity/status", dependencies=[Depends(require_api_token)])
async def identity_status() -> dict:
    response: dict[str, object] = {
        "ready": False,
        "dataset_ready": False,
        "universal_ready": False,
        "required_reference_slots": list(REFERENCE_ANGLES),
        "max_candidates": MAX_CANDIDATES,
        "max_dataset_images": MAX_DATASET_IMAGES,
        "max_universal_references": MAX_UNIVERSAL_REFERENCES,
        "face_scorer": FACE_SCORER_MODE,
        "api_token_required": bool(API_TOKEN),
    }

    identity_error: str | None = None
    try:
        _validate_generation_runtime()
    except HTTPException as exc:
        identity_error = str(exc.detail)

    dataset_error: str | None = None
    try:
        _validate_dataset_runtime()
    except HTTPException as exc:
        dataset_error = str(exc.detail)

    universal_error: str | None = None
    try:
        _validate_universal_runtime()
    except HTTPException as exc:
        universal_error = str(exc.detail)

    if identity_error:
        response["reason"] = identity_error
    if dataset_error:
        response["dataset_reason"] = dataset_error
    if universal_error:
        response["universal_reason"] = universal_error
    if identity_error and dataset_error and universal_error:
        return response

    try:
        async with httpx.AsyncClient(base_url=COMFYUI_URL, timeout=httpx.Timeout(3.0)) as client:
            system = await client.get("/system_stats")
            system.raise_for_status()
    except httpx.HTTPError as exc:
        detail = f"Workflow is configured, but ComfyUI is unreachable: {exc}"
        if not identity_error:
            response["reason"] = detail
        if not dataset_error:
            response["dataset_reason"] = detail
        if not universal_error:
            response["universal_reason"] = detail
        return response

    response["ready"] = identity_error is None
    response["dataset_ready"] = dataset_error is None
    response["universal_ready"] = universal_error is None
    response["face_scorer"] = "off" if FACE_SCORER_MODE.strip().lower() in {"", "off", "none", "disabled"} else FACE_SCORER_MODE
    if FACE_VERIFIER_ERROR:
        response["face_scorer_warning"] = FACE_VERIFIER_ERROR
    return response


@app.get("/identity/projects", response_model=list[IdentityProject], dependencies=[Depends(require_api_token)])
def list_projects() -> list[IdentityProject]:
    projects: list[IdentityProject] = []
    for metadata in PROJECTS_DIR.glob("*/project.json"):
        try:
            projects.append(IdentityProject.model_validate_json(metadata.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(projects, key=lambda project: project.created_at, reverse=True)


@app.get("/identity/reference-sets", response_model=list[VisualReferenceSet], dependencies=[Depends(require_api_token)])
def list_reference_sets() -> list[VisualReferenceSet]:
    sets: list[VisualReferenceSet] = []
    for metadata in REFERENCE_SETS_DIR.glob("*/reference_set.json"):
        try:
            sets.append(VisualReferenceSet.model_validate_json(metadata.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(sets, key=lambda item: item.created_at, reverse=True)


@app.post(
    "/identity/reference-sets",
    response_model=VisualReferenceSet,
    status_code=201,
    dependencies=[Depends(require_api_token)],
)
async def create_reference_set(
    name: str = Form(default="Reference project"),
    labels: str = Form(...),
    references: list[UploadFile] = File(...),
) -> VisualReferenceSet:
    if not 1 <= len(references) <= MAX_UNIVERSAL_REFERENCES:
        raise HTTPException(status_code=400, detail=f"Select from 1 to {MAX_UNIVERSAL_REFERENCES} reference images.")
    try:
        parsed_labels = json.loads(labels)
        if not isinstance(parsed_labels, list) or len(parsed_labels) != len(references) or not all(isinstance(value, str) for value in parsed_labels):
            raise ValueError
        cleaned_labels = [" ".join(value.split()) for value in parsed_labels]
        if any(not value for value in cleaned_labels):
            raise ValueError
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Every reference needs a non-empty role or short description.") from exc

    reference_set_id = uuid.uuid4().hex
    target_dir = REFERENCE_SETS_DIR / reference_set_id
    target_dir.mkdir(parents=True, exist_ok=False)
    records: list[VisualReferenceRecord] = []
    try:
        for index, (label, uploaded) in enumerate(zip(cleaned_labels, references, strict=True), start=1):
            suffix = _safe_suffix(uploaded)
            filename = f"reference_{index}{suffix}"
            await _save_upload(uploaded, target_dir / filename)
            records.append(
                VisualReferenceRecord(
                    index=index,
                    label=label,
                    filename=filename,
                    content_type=uploaded.content_type or "image/jpeg",
                )
            )
    except Exception:
        for item in target_dir.glob("*"):
            item.unlink(missing_ok=True)
        target_dir.rmdir()
        raise

    reference_set = VisualReferenceSet(
        id=reference_set_id,
        name=name.strip() or "Reference project",
        created_at=time.time(),
        references=records,
    )
    (target_dir / "reference_set.json").write_text(reference_set.model_dump_json(indent=2), encoding="utf-8")
    return reference_set


@app.post("/identity/projects", response_model=IdentityProject, status_code=201, dependencies=[Depends(require_api_token)])
async def create_project(
    name: str = Form(default="Character"),
    angles: str = Form(...),
    references: list[UploadFile] = File(...),
) -> IdentityProject:
    if len(references) != len(REFERENCE_ANGLES):
        raise HTTPException(status_code=400, detail="Select exactly five reference photos.")
    try:
        parsed_angles = json.loads(angles)
        if not isinstance(parsed_angles, list) or not all(isinstance(value, str) for value in parsed_angles):
            raise ValueError
        validate_reference_angles(parsed_angles)
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="References must cover the five required angles exactly once.") from exc

    project_id = uuid.uuid4().hex
    target_dir = PROJECTS_DIR / project_id
    target_dir.mkdir(parents=True, exist_ok=False)
    records: list[ReferenceRecord] = []
    try:
        for angle, uploaded in zip(parsed_angles, references, strict=True):
            suffix = _safe_suffix(uploaded)
            filename = f"{angle}{suffix}"
            await _save_upload(uploaded, target_dir / filename)
            records.append(
                ReferenceRecord(
                    angle=angle,
                    filename=filename,
                    content_type=uploaded.content_type or "image/jpeg",
                )
            )
    except Exception:
        for item in target_dir.glob("*"):
            item.unlink(missing_ok=True)
        target_dir.rmdir()
        raise

    project = IdentityProject(
        id=project_id,
        name=name.strip() or "Character",
        created_at=time.time(),
        references=records,
    )
    (target_dir / "project.json").write_text(project.model_dump_json(indent=2), encoding="utf-8")
    return project


@app.post(
    "/identity/generations",
    response_model=GenerationJobView,
    status_code=202,
    dependencies=[Depends(require_api_token)],
)
async def start_generation(payload: GenerateRequest, request: Request) -> GenerationJobView:
    _load_project(payload.project_id)
    _validate_generation_runtime()
    seeds = candidate_seeds(payload.seed, payload.candidate_count)
    job = GenerationJob(
        id=uuid.uuid4().hex,
        project_id=payload.project_id,
        prompt=payload.prompt,
        requested_angle=payload.requested_angle,
        identity_strength=payload.identity_strength,
        width=payload.width,
        height=payload.height,
        base_seed=seeds[0],
        seeds=seeds,
        candidate_count=payload.candidate_count,
        created_at=time.time(),
    )
    _save_job(job)
    task = asyncio.create_task(_run_generation(job.id), name=f"identityseed-{job.id}")
    JOB_TASKS[job.id] = task
    task.add_done_callback(lambda _task, saved_job_id=job.id: JOB_TASKS.pop(saved_job_id, None))
    return _job_view(job, request)


@app.post(
    "/identity/reference-generations",
    response_model=GenerationJobView,
    status_code=202,
    dependencies=[Depends(require_api_token)],
)
async def start_universal_generation(payload: UniversalGenerateRequest, request: Request) -> GenerationJobView:
    """Generate from one to ten arbitrary, labelled visual references."""

    _load_reference_set(payload.reference_set_id)
    _validate_universal_runtime()
    seeds = candidate_seeds(payload.seed, payload.candidate_count)
    job = GenerationJob(
        id=uuid.uuid4().hex,
        project_id=payload.reference_set_id,
        kind="universal",
        reference_set_id=payload.reference_set_id,
        prompt=payload.prompt,
        requested_angle="front",
        identity_strength=1.0,
        width=payload.width,
        height=payload.height,
        base_seed=seeds[0],
        seeds=seeds,
        candidate_count=payload.candidate_count,
        created_at=time.time(),
    )
    _save_job(job)
    task = asyncio.create_task(_run_generation(job.id), name=f"identityseed-reference-{job.id}")
    JOB_TASKS[job.id] = task
    task.add_done_callback(lambda _task, saved_job_id=job.id: JOB_TASKS.pop(saved_job_id, None))
    return _job_view(job, request)


@app.post(
    "/identity/datasets",
    response_model=GenerationJobView,
    status_code=202,
    dependencies=[Depends(require_api_token)],
)
async def start_dataset(payload: DatasetRequest, request: Request) -> GenerationJobView:
    """Queue a varied, captioned target set ready for face-LoRA review."""

    _load_project(payload.project_id)
    _validate_dataset_runtime()
    planned: list[DatasetPromptVariation] = build_dataset_variations(payload.prompt, payload.image_count)
    variations = [
        DatasetVariationRecord(
            requested_angle=item.requested_angle,
            prompt=item.prompt,
            caption=item.caption,
        )
        for item in planned
    ]
    seeds = candidate_seeds(payload.seed, payload.image_count)
    job = GenerationJob(
        id=uuid.uuid4().hex,
        project_id=payload.project_id,
        kind="dataset",
        dataset_id=uuid.uuid4().hex,
        prompt=payload.prompt,
        requested_angle="front",
        identity_strength=payload.identity_strength,
        width=payload.width,
        height=payload.height,
        base_seed=seeds[0],
        seeds=seeds,
        candidate_count=payload.image_count,
        dataset_variations=variations,
        created_at=time.time(),
    )
    _save_job(job)
    task = asyncio.create_task(_run_generation(job.id), name=f"identityseed-dataset-{job.id}")
    JOB_TASKS[job.id] = task
    task.add_done_callback(lambda _task, saved_job_id=job.id: JOB_TASKS.pop(saved_job_id, None))
    return _job_view(job, request)


@app.get(
    "/identity/generations/{job_id}",
    response_model=GenerationJobView,
    dependencies=[Depends(require_api_token)],
)
def get_generation(job_id: str, request: Request) -> GenerationJobView:
    return _job_view(_load_job(job_id), request)


@app.post(
    "/identity/generations/{job_id}/cancel",
    response_model=GenerationJobView,
    dependencies=[Depends(require_api_token)],
)
async def cancel_generation(job_id: str, request: Request) -> GenerationJobView:
    job = _load_job(job_id)
    if job.status in {"completed", "failed", "cancelled"}:
        return _job_view(job, request)
    job.cancel_requested = True
    CANCELLED_JOB_IDS.add(job_id)
    if job.status == "queued":
        _mark_cancelled(job)
    else:
        _save_job(job)
        if job.current_prompt_id:
            asyncio.create_task(_delete_comfy_prompt(job.current_prompt_id))
    return _job_view(job, request)


@app.get("/identity/datasets/{dataset_id}/output/{filename}", dependencies=[Depends(require_api_token)])
def dataset_output(dataset_id: str, filename: str) -> FileResponse:
    dataset_dir = _dataset_path(dataset_id)
    if Path(filename).name != filename or filename in {"", ".", ".."}:
        raise HTTPException(status_code=404, detail="Dataset image was not found.")
    target = dataset_dir / "targets" / filename
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Dataset image was not found.")
    return FileResponse(target)


@app.get("/identity/output", dependencies=[Depends(require_api_token)])
async def proxy_identity_output(filename: str, subfolder: str = "", type: str = "output") -> Response:
    try:
        async with httpx.AsyncClient(base_url=COMFYUI_URL, timeout=httpx.Timeout(90.0)) as client:
            response = await client.get("/view", params={"filename": filename, "subfolder": subfolder, "type": type})
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not read ComfyUI output: {exc}") from exc
    return Response(content=response.content, media_type=response.headers.get("content-type", "image/png"))
