"""
SkyReels-V3 inference API server.

A thin FastAPI wrapper around the SkyReels-V3 multimodal pipelines
(Reference-to-Video, Video Extension, Shot-Switching Extension, and Talking
Avatar) that exposes the SAME asynchronous REST contract as the SkyReels-V2
API server, so a single web front-end can drive either model family.

The front-end is capability-driven: `/api/models` returns, for each mode, the
media inputs it needs and the parameters it accepts, and the UI renders itself
from that. This file is the V3 half of that contract.

Run it (GPU host):

    pip install -r requirements.txt          # heavy model deps (torch 2.8, ...)
    pip install -r requirements-api.txt      # API deps (fastapi, uvicorn, ...)
    python api_server.py                     # serves on 0.0.0.0:8000

Run it without a GPU (to develop/deploy the front-end):

    pip install -r requirements-api.txt
    SKYREELS_MOCK=1 python api_server.py      # synthesises placeholder videos

Environment variables mirror the V2 server: SKYREELS_MOCK, SKYREELS_API_KEY,
SKYREELS_CORS_ORIGINS, SKYREELS_OUTPUT_DIR, SKYREELS_HOST, SKYREELS_PORT,
SKYREELS_DEFAULT_OFFLOAD.
"""

from __future__ import annotations

import base64
import gc
import io
import os
import queue
import random
import threading
import time
import traceback
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

MOCK = os.environ.get("SKYREELS_MOCK", "").lower() in ("1", "true", "yes")
API_KEY = os.environ.get("SKYREELS_API_KEY", "").strip()
CORS_ORIGINS = [
    o.strip() for o in os.environ.get("SKYREELS_CORS_ORIGINS", "*").split(",") if o.strip()
]
OUTPUT_DIR = os.environ.get("SKYREELS_OUTPUT_DIR", os.path.join("result", "api"))
WORK_DIR = os.environ.get("SKYREELS_WORK_DIR", os.path.join("result", "inputs"))
DEFAULT_OFFLOAD = os.environ.get("SKYREELS_DEFAULT_OFFLOAD", "").lower() in ("1", "true", "yes")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(WORK_DIR, exist_ok=True)

FAMILY = "v3"
FAMILY_LABEL = "SkyReels V3"

RESOLUTIONS = ["480P", "540P", "720P"]

MODEL_ID_CONFIG = {
    "single_shot_extension": "Skywork/SkyReels-V3-Video-Extension",
    "shot_switching_extension": "Skywork/SkyReels-V3-Video-Extension",
    "reference_to_video": "Skywork/SkyReels-V3-Reference2Video",
    "talking_avatar": "Skywork/SkyReels-V3-TalkingAvatar",
}

COMMON_ADVANCED = [
    {"key": "offload", "label": "CPU offload", "kind": "bool", "default": False,
     "advanced": True, "hint": "Lower VRAM, slower generation"},
    {"key": "low_vram", "label": "Low-VRAM (FP8)", "kind": "bool", "default": False,
     "advanced": True, "hint": "FP8 quantization + block offload for <24GB GPUs"},
]

# Capability specs: what each mode needs (inputs) and accepts (params).
# The front-end renders its controls entirely from this.
MODE_SPECS: list[dict[str, Any]] = [
    {
        "id": "reference_to_video",
        "label": "Reference → Video",
        "family": FAMILY,
        "badge": "R2V",
        "blurb": "Generate a video from 1–4 reference images and a text prompt. Keeps strong identity fidelity for characters, objects, and backgrounds.",
        "models": [{"id": "Skywork/SkyReels-V3-Reference2Video", "params": "14B", "resolution": "720P"}],
        "resolutions": RESOLUTIONS,
        "prompt_required": True,
        "inputs": [
            {"kind": "ref_images", "field": "ref_imgs", "label": "Reference images",
             "min": 1, "max": 4, "required": True, "allow_url": True, "accept": "image/*"},
        ],
        "params": [
            {"key": "duration", "label": "Duration", "kind": "seconds", "min": 3, "max": 10,
             "step": 1, "default": 5},
        ],
    },
    {
        "id": "single_shot_extension",
        "label": "Video Extension",
        "family": FAMILY,
        "badge": "V2V",
        "blurb": "Extend an existing clip into a longer, continuous single shot (5–30s).",
        "models": [{"id": "Skywork/SkyReels-V3-Video-Extension", "params": "14B", "resolution": "720P"}],
        "resolutions": RESOLUTIONS,
        "prompt_required": False,
        "inputs": [
            {"kind": "video", "field": "input_video", "label": "Input video",
             "required": True, "allow_url": True, "accept": "video/*"},
        ],
        "params": [
            {"key": "duration", "label": "Target duration", "kind": "seconds", "min": 5, "max": 30,
             "step": 1, "default": 10},
        ],
    },
    {
        "id": "shot_switching_extension",
        "label": "Shot Switching",
        "family": FAMILY,
        "badge": "CUT",
        "blurb": "Extend a clip with a cinematic shot transition. Prefix the prompt with a cut tag.",
        "models": [{"id": "Skywork/SkyReels-V3-Video-Extension", "params": "14B", "resolution": "720P"}],
        "resolutions": RESOLUTIONS,
        "prompt_required": False,
        "inputs": [
            {"kind": "video", "field": "input_video", "label": "Input video",
             "required": True, "allow_url": True, "accept": "video/*"},
        ],
        "params": [
            {"key": "duration", "label": "Duration", "kind": "seconds", "min": 1, "max": 5,
             "step": 1, "default": 5},
        ],
        "prompt_tags": [
            "[ZOOM_IN_CUT]", "[ZOOM_OUT_CUT]", "[PUSH_IN_CUT]",
            "[PULL_OUT_CUT]", "[PAN_LEFT_CUT]", "[PAN_RIGHT_CUT]",
        ],
    },
    {
        "id": "talking_avatar",
        "label": "Talking Avatar",
        "family": FAMILY,
        "badge": "A2V",
        "blurb": "Animate a portrait image with a driving audio track (up to 200s). Works with real people, anime, and stylized characters.",
        "models": [{"id": "Skywork/SkyReels-V3-TalkingAvatar", "params": "19B", "resolution": "720P"}],
        "resolutions": RESOLUTIONS,
        "prompt_required": False,
        "inputs": [
            {"kind": "image", "field": "input_image", "label": "Portrait image",
             "required": True, "allow_url": True, "accept": "image/*"},
            {"kind": "audio", "field": "input_audio", "label": "Voice audio",
             "required": True, "allow_url": True, "accept": "audio/*"},
        ],
        "params": [],
    },
]

# Append the common advanced params to every mode.
for _m in MODE_SPECS:
    _m["params"] = list(_m["params"]) + COMMON_ADVANCED


# --------------------------------------------------------------------------- #
# Request schema
# --------------------------------------------------------------------------- #


class GenerateRequest(BaseModel):
    prompt: str = Field("", max_length=4000)
    mode: str = Field(..., description="reference_to_video | single_shot_extension | shot_switching_extension | talking_avatar")
    model_id: Optional[str] = None
    resolution: str = Field("720P")
    duration: int = Field(5, ge=1, le=200)
    seed: Optional[int] = Field(None, ge=0, le=4294967294)
    offload: Optional[bool] = None
    low_vram: bool = False

    # Media inputs (base64 data URLs, raw base64, or http(s) URLs)
    ref_imgs: Optional[list[str]] = None
    input_video: Optional[str] = None
    input_audio: Optional[str] = None
    input_image: Optional[str] = None


# --------------------------------------------------------------------------- #
# Job model + store  (identical contract to the V2 server)
# --------------------------------------------------------------------------- #


def _now() -> float:
    return time.time()


_MEDIA_FIELDS = ("ref_imgs", "input_video", "input_audio", "input_image")


@dataclass
class Job:
    id: str
    params: dict[str, Any]
    status: str = "queued"
    progress: float = 0.0
    stage: str = "Queued"
    error: Optional[str] = None
    video_path: Optional[str] = None
    resolved_prompt: Optional[str] = None
    seed: Optional[int] = None
    created_at: float = field(default_factory=_now)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    cancel_requested: bool = False

    def public(self) -> dict[str, Any]:
        elapsed = None
        if self.started_at:
            end = self.finished_at or _now()
            elapsed = round(end - self.started_at, 1)
        safe = {k: v for k, v in self.params.items() if k not in _MEDIA_FIELDS}
        safe["has_video_input"] = bool(self.params.get("input_video"))
        safe["ref_image_count"] = len(self.params.get("ref_imgs") or [])
        safe["has_audio"] = bool(self.params.get("input_audio"))
        return {
            "id": self.id,
            "family": FAMILY,
            "status": self.status,
            "progress": round(self.progress, 3),
            "stage": self.stage,
            "error": self.error,
            "seed": self.seed,
            "resolved_prompt": self.resolved_prompt,
            "has_video": bool(self.video_path and os.path.exists(self.video_path)),
            "video_url": f"/api/jobs/{self.id}/video" if self.video_path else None,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_seconds": elapsed,
            "params": safe,
        }


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()

    def add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            if len(self._order) > 200:
                self._jobs.pop(self._order.pop(0), None)

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, limit: int = 50) -> list[Job]:
        with self._lock:
            return [self._jobs[i] for i in self._order[-limit:][::-1] if i in self._jobs]


STORE = JobStore()
JOB_QUEUE: "queue.Queue[str]" = queue.Queue()

_PIPELINE_CACHE: dict[tuple, Any] = {}
_PIPELINE_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Media helpers
# --------------------------------------------------------------------------- #


def _decode_b64(data: str) -> bytes:
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    return base64.b64decode(data)


def _to_pil(data: str):
    """base64 / data-URL / URL / local path -> PIL RGB image."""
    from PIL import Image

    if data.startswith("http://") or data.startswith("https://"):
        from diffusers.utils import load_image

        return load_image(data).convert("RGB")
    if os.path.exists(data):
        return Image.open(data).convert("RGB")
    return Image.open(io.BytesIO(_decode_b64(data))).convert("RGB")


def _to_local_file(data: str, suffix: str) -> str:
    """base64 / data-URL / URL / local path -> local file path."""
    if os.path.exists(data):
        return data
    dest = os.path.join(WORK_DIR, f"{uuid.uuid4().hex[:10]}{suffix}")
    if data.startswith("http://") or data.startswith("https://"):
        urllib.request.urlretrieve(data, dest)
    else:
        with open(dest, "wb") as f:
            f.write(_decode_b64(data))
    return dest


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


def _estimate_seconds(params: dict[str, Any]) -> float:
    dur = params.get("duration", 5)
    is_avatar = params.get("mode") == "talking_avatar"
    base = 1.2 if MOCK else 9.0
    return max(3.0, base * (dur / 5.0) * (1.6 if is_avatar else 1.0) / (6.0 if MOCK else 1.0))


def _progress_ticker(job: Job, expected: float, stop: threading.Event) -> None:
    start = _now()
    while not stop.is_set():
        frac = min(0.95, (_now() - start) / max(expected, 1.0) * 0.95)
        if frac > job.progress:
            job.progress = frac
        time.sleep(0.5)


def _run_mock(job: Job, stop: threading.Event) -> str:
    """Synthesise a short animated placeholder mp4 (no torch / GPU)."""
    import imageio
    import numpy as np

    job.status = "generating"
    job.stage = "Synthesizing preview (mock mode)"
    params = job.params
    fps = 25 if params.get("mode") == "talking_avatar" else 24
    h, w = 136, 240  # small, fast
    n = min(60, max(16, int(params.get("duration", 5)) * 6))
    rng = np.random.default_rng(job.seed or 0)
    a, b = rng.random(3), rng.random(3)
    yy, xx = np.mgrid[0:h, 0:w]
    frames = []
    for i in range(n):
        if stop.is_set() or job.cancel_requested:
            break
        t = i / max(n - 1, 1)
        wave = 0.5 + 0.5 * np.sin(2 * np.pi * (xx / w * 2 + t) + yy / h * 3)
        col = (1 - wave)[..., None] * a + wave[..., None] * b
        col = col * 0.6 + 0.2 + 0.2 * np.sin(2 * np.pi * t)
        frames.append(np.clip(col * 255, 0, 255).astype(np.uint8))
        job.progress = min(0.95, 0.1 + 0.85 * (i / n))
        time.sleep(0.03)

    job.status = "encoding"
    job.stage = "Encoding"
    out = os.path.join(OUTPUT_DIR, f"{job.id}.mp4")
    imageio.mimwrite(out, frames, fps=fps, quality=7, output_params=["-loglevel", "error"])
    return out


def _load_pipeline(mode: str, model_id: str, offload: bool, low_vram: bool):
    key = (mode, model_id, offload, low_vram)
    with _PIPELINE_LOCK:
        if key in _PIPELINE_CACHE:
            return _PIPELINE_CACHE[key]
        from skyreels_v3.modules import download_model

        resolved = download_model(model_id)
        if mode == "reference_to_video":
            from skyreels_v3.pipelines import ReferenceToVideoPipeline

            pipe = ReferenceToVideoPipeline(model_path=resolved, use_usp=False, offload=offload, low_vram=low_vram)
        elif mode == "single_shot_extension":
            from skyreels_v3.pipelines import SingleShotExtensionPipeline

            pipe = SingleShotExtensionPipeline(model_path=resolved, use_usp=False, offload=offload, low_vram=low_vram)
        elif mode == "shot_switching_extension":
            from skyreels_v3.pipelines import ShotSwitchingExtensionPipeline

            pipe = ShotSwitchingExtensionPipeline(model_path=resolved, use_usp=False, offload=offload, low_vram=low_vram)
        elif mode == "talking_avatar":
            from skyreels_v3.configs import WAN_CONFIGS
            from skyreels_v3.pipelines import TalkingAvatarPipeline

            config = WAN_CONFIGS["talking-avatar-19B"]
            pipe = TalkingAvatarPipeline(
                config=config, model_path=resolved, device_id=0, rank=0,
                use_usp=False, offload=offload, low_vram=low_vram,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")
        _PIPELINE_CACHE.clear()
        _PIPELINE_CACHE[key] = (resolved, pipe)
        return resolved, pipe


def _run_real(job: Job, stop: threading.Event) -> str:
    """Run actual SkyReels-V3 inference. Requires torch + a CUDA GPU."""
    import imageio
    import torch

    params = job.params
    mode = params["mode"]
    model_id = params["model_id"]
    offload = bool(params.get("offload"))
    low_vram = bool(params.get("low_vram"))
    resolution = params["resolution"]
    duration = int(params.get("duration", 5))
    seed = job.seed
    prompt = params.get("prompt") or ""
    fps = 25 if mode == "talking_avatar" else 24

    job.status = "loading"
    job.stage = f"Loading {model_id}"
    resolved_model, pipe = _load_pipeline(mode, model_id, offload, low_vram)

    job.status = "generating"
    job.stage = "Generating frames"
    stop_ticker = threading.Event()
    threading.Thread(target=_progress_ticker, args=(job, _estimate_seconds(params), stop_ticker), daemon=True).start()

    try:
        if mode == "reference_to_video":
            ref_imgs = [_to_pil(x) for x in (params.get("ref_imgs") or [])]
            assert ref_imgs, "reference_to_video requires at least one reference image"
            video_out = pipe.generate_video(ref_imgs, prompt, duration, seed, resolution=resolution)
        elif mode in ("single_shot_extension", "shot_switching_extension"):
            video_path = _to_local_file(params["input_video"], ".mp4")
            video_out = pipe.extend_video(video_path, prompt, duration, seed, resolution=resolution)
        elif mode == "talking_avatar":
            from skyreels_v3.utils.avatar_preprocess import preprocess_audio

            cond_image = _to_local_file(params["input_image"], ".png")
            cond_audio = _to_local_file(params["input_audio"], ".wav")
            input_data = {"prompt": prompt, "cond_image": cond_image, "cond_audio": {"person1": cond_audio}}
            input_data, _ = preprocess_audio(resolved_model, input_data, os.path.join(WORK_DIR, "processed_audio"))
            video_out = pipe.generate(
                input_data=input_data, size_buckget=resolution, motion_frame=5, frame_num=81,
                drop_frame=12, shift=11, text_guide_scale=1.0, audio_guide_scale=1.0,
                seed=seed, sampling_steps=4, max_frames_num=5000,
            )
            job.params["_avatar_audio"] = input_data.get("video_audio")
        else:
            raise ValueError(f"Unknown mode: {mode}")
    finally:
        stop_ticker.set()

    job.status = "encoding"
    job.stage = "Encoding video"
    out = os.path.join(OUTPUT_DIR, f"{job.id}.mp4")
    imageio.mimwrite(out, video_out, fps=fps, quality=8, output_params=["-loglevel", "error"])

    # Mux the driving audio back in for talking-avatar output.
    if mode == "talking_avatar" and job.params.get("_avatar_audio"):
        import subprocess

        muxed = os.path.join(OUTPUT_DIR, f"{job.id}_audio.mp4")
        cmd = ["ffmpeg", "-y", "-i", out, "-i", job.params["_avatar_audio"],
               "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-shortest", muxed]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = muxed
        except Exception:  # noqa: BLE001 - fall back to silent video
            traceback.print_exc()

    del video_out
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _worker() -> None:
    while True:
        job_id = JOB_QUEUE.get()
        job = STORE.get(job_id)
        if job is None:
            JOB_QUEUE.task_done()
            continue
        if job.cancel_requested:
            job.status, job.stage, job.finished_at = "canceled", "Canceled", _now()
            JOB_QUEUE.task_done()
            continue
        job.started_at = _now()
        job.progress = 0.02
        stop = threading.Event()
        try:
            path = _run_mock(job, stop) if MOCK else _run_real(job, stop)
            if job.cancel_requested:
                job.status, job.stage = "canceled", "Canceled"
            else:
                job.video_path, job.status, job.stage, job.progress = path, "completed", "Completed", 1.0
        except Exception as exc:  # noqa: BLE001
            job.status, job.stage = "failed", "Failed"
            job.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            job.finished_at = _now()
            JOB_QUEUE.task_done()


threading.Thread(target=_worker, daemon=True).start()


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #

app = FastAPI(title="SkyReels-V3 API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ORIGINS or ["*"],
    allow_credentials=False, allow_methods=["*"], allow_headers=["*"],
)


async def require_api_key(
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
    authorization: Optional[str] = Header(None),
) -> None:
    if not API_KEY:
        return
    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _mode_spec(mode_id: str) -> Optional[dict[str, Any]]:
    return next((m for m in MODE_SPECS if m["id"] == mode_id), None)


@app.get("/health")
async def health() -> dict[str, Any]:
    gpu = False
    if not MOCK:
        try:
            import torch

            gpu = torch.cuda.is_available()
        except Exception:  # noqa: BLE001
            gpu = False
    return {
        "status": "ok", "family": FAMILY, "mock": MOCK, "gpu_available": gpu,
        "queue_depth": JOB_QUEUE.qsize(), "auth_required": bool(API_KEY),
    }


@app.get("/api/models", dependencies=[Depends(require_api_key)])
async def models() -> dict[str, Any]:
    return {
        "family": FAMILY,
        "label": FAMILY_LABEL,
        "modes": MODE_SPECS,
        "resolutions": RESOLUTIONS,
    }


@app.post("/api/generate", dependencies=[Depends(require_api_key)])
async def generate(req: GenerateRequest) -> JSONResponse:
    spec = _mode_spec(req.mode)
    if spec is None:
        raise HTTPException(status_code=422, detail=f"Invalid mode: {req.mode}")
    if req.resolution not in RESOLUTIONS:
        raise HTTPException(status_code=422, detail=f"Invalid resolution: {req.resolution}")

    # Validate required media inputs (skipped in mock mode so the UI is testable).
    if not MOCK:
        for inp in spec["inputs"]:
            if not inp.get("required"):
                continue
            val = getattr(req, inp["field"], None)
            if inp["kind"] == "ref_images":
                if not val:
                    raise HTTPException(status_code=422, detail=f"{spec['label']} requires at least one reference image")
            elif not val:
                raise HTTPException(status_code=422, detail=f"{spec['label']} requires {inp['label']}")

    params = req.model_dump()
    if not params.get("model_id"):
        params["model_id"] = MODEL_ID_CONFIG[req.mode]
    if params.get("offload") is None:
        params["offload"] = DEFAULT_OFFLOAD

    seed = req.seed
    if seed is None:
        random.seed(time.time())
        seed = int(random.randrange(4294967294))

    job = Job(id=uuid.uuid4().hex[:12], params=params, seed=seed)
    job.resolved_prompt = req.prompt
    STORE.add(job)
    JOB_QUEUE.put(job.id)
    return JSONResponse(status_code=202, content=job.public())


@app.get("/api/jobs", dependencies=[Depends(require_api_key)])
async def list_jobs(limit: int = 50) -> dict[str, Any]:
    return {"jobs": [j.public() for j in STORE.list(limit=limit)]}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_api_key)])
async def get_job(job_id: str) -> dict[str, Any]:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.public()


@app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(require_api_key)])
async def cancel_job(job_id: str) -> dict[str, Any]:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in ("completed", "failed", "canceled"):
        job.cancel_requested = True
    return job.public()


@app.get("/api/jobs/{job_id}/video", dependencies=[Depends(require_api_key)])
async def get_video(job_id: str) -> FileResponse:
    job = STORE.get(job_id)
    if job is None or not job.video_path or not os.path.exists(job.video_path):
        raise HTTPException(status_code=404, detail="Video not available")
    return FileResponse(job.video_path, media_type="video/mp4", filename=f"skyreels_v3_{job_id}.mp4")


@app.get("/")
async def root() -> dict[str, Any]:
    return {"name": "SkyReels-V3 API", "family": FAMILY, "mock": MOCK, "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("SKYREELS_HOST", "0.0.0.0")
    port = int(os.environ.get("SKYREELS_PORT", "8000"))
    print(f"Starting SkyReels-V3 API ({'MOCK' if MOCK else 'GPU'} mode) on {host}:{port}")
    uvicorn.run(app, host=host, port=port)
