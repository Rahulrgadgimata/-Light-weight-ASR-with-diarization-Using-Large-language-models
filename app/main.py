import asyncio
import functools
import gc
import json
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import base64
import urllib.request
import numpy as np
import torch
import whisperx
from whisperx.diarize import DiarizationPipeline, assign_word_speakers
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import dotenv
from groq import Groq

import scipy.io.wavfile

dotenv.load_dotenv("../.env")

HF_TOKEN = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN is missing! Please make sure it's set in the .env file.")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing! Please make sure it's set in the .env file.")

groq_client = Groq(api_key=GROQ_API_KEY)

DEVICE = "cpu"
COMPUTE_TYPE = "int8"

_omp_threads = int(os.environ.get("OMP_NUM_THREADS", 0))
if _omp_threads:
    torch.set_num_threads(_omp_threads)

MAX_WORKERS = int(os.environ.get("MAX_WORKERS", 1))
ARCHIVE_PATH = os.environ.get("ARCHIVE_PATH")
LOCAL_TRANSCRIPT_PATH = Path(os.environ.get("LOCAL_TRANSCRIPT_PATH", "/app/transcripts"))
RETENTION_DAYS = int(os.environ.get("RETENTION_DAYS", 2))
ENROLLMENT_THRESHOLD = float(os.environ.get("ENROLLMENT_THRESHOLD", "0.75"))
WEBHOOK_URL = os.environ.get("WEBHOOK_URL")
WEBHOOK_ENABLED = os.environ.get("WEBHOOK_ENABLED", "true").lower() == "true"
_webhook_user = os.environ.get("WEBHOOK_USERNAME", "")
_webhook_pass = os.environ.get("WEBHOOK_PASSWORD", "")
WEBHOOK_AUTH_TOKEN = (
    base64.b64encode(f"{_webhook_user}:{_webhook_pass}".encode()).decode()
    if _webhook_user and _webhook_pass else None
)
WHISPER_SAMPLE_RATE = 16000

LOCAL_TRANSCRIPT_PATH.mkdir(parents=True, exist_ok=True)

executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
jobs: dict[str, dict] = {}
job_queue: asyncio.Queue = None

_embedding_inference = None
_whisper_model = None


def get_embedding_inference():
    global _embedding_inference
    if _embedding_inference is None:
        from pyannote.audio import Model, Inference
        model = Model.from_pretrained(
            "pyannote/wespeaker-voxceleb-resnet34-LM", use_auth_token=HF_TOKEN
        )
        _embedding_inference = Inference(model, window="whole")
    return _embedding_inference


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisperx.load_model("large-v3", device=DEVICE, compute_type=COMPUTE_TYPE)
    return _whisper_model


# FunASR has been replaced by Groq + WhisperX for Live Streaming


def speakers_file_path() -> Path:
    base = Path(ARCHIVE_PATH) if ARCHIVE_PATH else LOCAL_TRANSCRIPT_PATH
    return base / "speakers.json"


def load_speakers() -> dict:
    p = speakers_file_path()
    if p.exists():
        return json.loads(p.read_text())
    return {}


def save_speakers(speakers: dict):
    p = speakers_file_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(speakers, indent=2))


def cosine_similarity(a: list, b: list) -> float:
    va = np.array(a)
    vb = np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def extract_embedding_from_audio(audio: np.ndarray) -> list:
    inference = get_embedding_inference()
    waveform = torch.FloatTensor(audio).unsqueeze(0)
    embedding = inference({"waveform": waveform, "sample_rate": WHISPER_SAMPLE_RATE})
    return embedding.flatten().tolist()


def identify_speakers(segments: list, audio: np.ndarray) -> tuple[list, dict]:
    speakers_db = load_speakers()
    if not speakers_db:
        return segments, {}

    unique_speakers = {seg.get("speaker") for seg in segments if seg.get("speaker")}
    speaker_mapping = {}

    for speaker_id in unique_speakers:
        speaker_segs = [s for s in segments if s.get("speaker") == speaker_id]
        embeddings = []
        for seg in speaker_segs:
            start = int(seg["start"] * WHISPER_SAMPLE_RATE)
            end = int(seg["end"] * WHISPER_SAMPLE_RATE)
            clip = audio[start:end]
            if len(clip) < WHISPER_SAMPLE_RATE:
                continue
            try:
                embeddings.append(extract_embedding_from_audio(clip))
            except Exception:
                continue

        if not embeddings:
            continue

        centroid = np.mean(embeddings, axis=0).tolist()
        best_name, best_score = None, 0.0
        for name, data in speakers_db.items():
            score = cosine_similarity(centroid, data["embedding"])
            if score > best_score:
                best_score = score
                best_name = name

        if best_name and best_score >= ENROLLMENT_THRESHOLD:
            speaker_mapping[speaker_id] = best_name

    if speaker_mapping:
        for seg in segments:
            if seg.get("speaker") in speaker_mapping:
                seg["speaker"] = speaker_mapping[seg["speaker"]]
            if "words" in seg:
                for word in seg["words"]:
                    if word.get("speaker") in speaker_mapping:
                        word["speaker"] = speaker_mapping[word["speaker"]]

    return segments, speaker_mapping


def build_transcript_text(segments: list, identified: set = None) -> str:
    identified = identified or set()
    unmapped = sorted({
        seg.get("speaker", "UNKNOWN")
        for seg in segments
        if seg.get("speaker") and seg.get("speaker") not in identified
    })

    lines = []
    if unmapped:
        lines.append("UNMAPPED SPEAKERS")
        for sp in unmapped:
            lines.append(f"  {sp}: ")
        lines.append("")

    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg["text"].strip()
        start = seg["start"]
        lines.append(f"[{speaker} {start:.1f}s] {text}")

    return "\n".join(lines)


def write_job_files(job_id: str, stem: str, transcript_text: str, segments: list, log_data: dict) -> Path:
    job_dir = LOCAL_TRANSCRIPT_PATH / job_id
    job_dir.mkdir(exist_ok=True)

    txt_file = job_dir / f"{stem}.txt"
    seg_file = job_dir / f"{stem}_segments.json"
    log_file = job_dir / f"{stem}.log"

    txt_file.write_text(transcript_text, encoding="utf-8")
    seg_file.write_text(json.dumps(segments, indent=2), encoding="utf-8")
    log_file.write_text("\n".join(f"{k}: {v}" for k, v in log_data.items()), encoding="utf-8")

    zip_path = job_dir / f"{stem}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(txt_file, txt_file.name)
        zf.write(seg_file, seg_file.name)
        zf.write(log_file, log_file.name)

    if ARCHIVE_PATH:
        archive_dir = Path(ARCHIVE_PATH)
        archive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zip_path, archive_dir / zip_path.name)

    return job_dir


def extract_voice_features(audio_slice: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract voice frequency fingerprint (MFCC features) from an audio slice."""
    import librosa
    if len(audio_slice) < sr * 0.3:  # Skip slices shorter than 0.3s
        return None
    # Extract 13 MFCC coefficients - these capture the unique frequency
    # characteristics of a person's voice (pitch, tone, timbre)
    mfccs = librosa.feature.mfcc(y=audio_slice.astype(float), sr=sr, n_mfcc=13)
    # Average over time to get a single voice fingerprint vector
    return np.mean(mfccs, axis=1)


def cluster_speakers_by_voice(segments: list, audio: np.ndarray, sr: int = 16000,
                               min_speakers: Optional[int] = None, 
                               max_speakers: Optional[int] = None) -> list:
    """Cluster audio segments by voice frequency similarity."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.preprocessing import StandardScaler
    
    features = []
    valid_indices = []
    
    for i, seg in enumerate(segments):
        start_sample = int(seg["start"] * sr)
        end_sample = int(seg["end"] * sr)
        audio_slice = audio[start_sample:end_sample]
        
        feat = extract_voice_features(audio_slice, sr)
        if feat is not None:
            features.append(feat)
            valid_indices.append(i)
    
    if not features or len(features) < 2:
        # Not enough segments to cluster, mark everything as one speaker
        for seg in segments:
            seg["speaker"] = "SPEAKER_00"
        return segments
    
    # Normalize features for better clustering
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Determine number of clusters
    n_clusters = min_speakers or 2
    if max_speakers:
        n_clusters = max(n_clusters, min(max_speakers, len(features)))
    n_clusters = min(n_clusters, len(features))
    
    # Agglomerative clustering groups similar voice frequencies together
    clustering = AgglomerativeClustering(n_clusters=n_clusters)
    labels = clustering.fit_predict(features_scaled)
    
    # Assign speaker labels
    label_map = {}
    for idx, label in enumerate(labels):
        seg_idx = valid_indices[idx]
        if label not in label_map:
            label_map[label] = f"SPEAKER_{len(label_map):02d}"
        segments[seg_idx]["speaker"] = label_map[label]
    
    # Fill any segments that were too short to analyze
    last_speaker = "SPEAKER_00"
    for seg in segments:
        if "speaker" not in seg:
            seg["speaker"] = last_speaker
        else:
            last_speaker = seg["speaker"]
    
    return segments


def run_whisperx(audio_path: str, min_speakers: Optional[int], max_speakers: Optional[int], job_id: str, jobs_dict: dict) -> dict:
    start_time = time.time()

    # STEP 1: Local Whisper transcribes the audio
    jobs_dict[job_id]["status"] = "transcribing with local whisper (1/2)"
    
    model = get_whisper_model()
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=8)
    
    # STEP 2: Pyannote diarization for accurate speaker identification
    jobs_dict[job_id]["status"] = "identifying speakers with pyannote (2/2)"
    
    audio = whisperx.load_audio(audio_path)
    
    diarize_kwargs = {}
    if min_speakers is not None:
        diarize_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diarize_kwargs["max_speakers"] = max_speakers

    diarize_model = DiarizationPipeline(token=HF_TOKEN, device=DEVICE)
    diarize_segments = diarize_model(audio, **diarize_kwargs)
    result = assign_word_speakers(diarize_segments, result)

    segments = result["segments"]
    
    # Build final transcript text
    all_speakers = sorted({seg.get("speaker", "UNKNOWN") for seg in segments if seg.get("speaker")})
    transcript_lines = []
    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        transcript_lines.append(f"[{speaker} {seg['start']:.1f}s] {seg['text'].strip()}")
    transcript_text = "\n".join(transcript_lines)
    
    speaker_map = {sp: sp for sp in all_speakers}
    
    result_out = {
        "segments": segments,
        "_speaker_mapping": {},
        "_processing_seconds": time.time() - start_time,
        "_transcript_text": transcript_text,
        "_speakers_detected": len(all_speakers),
        "_speaker_map": speaker_map,
    }
    return result_out


def cleanup_old_transcripts():
    cutoff = datetime.utcnow() - timedelta(days=RETENTION_DAYS)
    for job_dir in LOCAL_TRANSCRIPT_PATH.iterdir():
        if not job_dir.is_dir():
            continue
        mtime = datetime.utcfromtimestamp(job_dir.stat().st_mtime)
        if mtime < cutoff:
            shutil.rmtree(job_dir, ignore_errors=True)


def fire_webhook(url: str, payload: dict, auth_token: Optional[str] = None):
    data = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Basic {auth_token}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception:
        pass


async def cleanup_loop():
    while True:
        await asyncio.sleep(6 * 60 * 60)
        await asyncio.get_event_loop().run_in_executor(None, cleanup_old_transcripts)


async def job_worker():
    loop = asyncio.get_event_loop()
    while True:
        job_id, audio_path, original_filename, min_speakers, max_speakers, webhook_url, webhook_auth = await job_queue.get()
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["started_at"] = time.time()
        started_at = datetime.utcnow().isoformat()
        try:
            fn = functools.partial(run_whisperx, audio_path, min_speakers, max_speakers, job_id, jobs)
            result = await loop.run_in_executor(executor, fn)

            elapsed = result.pop("_processing_seconds", 0)
            speaker_mapping = result.pop("_speaker_mapping", {})
            transcript_text = result.pop("_transcript_text", "")
            speakers_detected = result.pop("_speakers_detected", 0)
            speaker_map = result.pop("_speaker_map", {})
            stem = Path(original_filename).stem if original_filename else job_id

            log_data = {
                "job_id": job_id,
                "filename": original_filename,
                "started_at": started_at,
                "completed_at": datetime.utcnow().isoformat(),
                "processing_time": f"{elapsed:.1f}s",
                "device": "local",
                "compute_type": "whisper-large-v3 + pyannote",
                "speakers_detected": speakers_detected,
                "speakers_identified": json.dumps(speaker_mapping) if speaker_mapping else "none",
                "segments": len(result["segments"]),
            }

            job_dir = await loop.run_in_executor(
                None, write_job_files, job_id, stem, transcript_text, result["segments"], log_data
            )

            jobs[job_id]["status"] = "done"
            jobs[job_id]["result"] = {
                "text": transcript_text,
                "processing_time": f"{elapsed:.1f}s",
                "speakers_detected": speakers_detected,
                "speaker_map": speaker_map,
                "files": str(job_dir),
            }
            if webhook_url:
                payload = {
                    "job_id": job_id,
                    "status": "done",
                    "filename": original_filename,
                    "processing_time": f"{elapsed:.1f}s",
                    "text": transcript_text,
                    "speaker_map": speaker_map,
                }
                await loop.run_in_executor(None, fire_webhook, webhook_url, payload, webhook_auth)
        except Exception as e:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(e)
            if webhook_url:
                payload = {
                    "job_id": job_id,
                    "status": "error",
                    "filename": original_filename,
                    "error": str(e),
                }
                await loop.run_in_executor(None, fire_webhook, webhook_url, payload, webhook_auth)
        finally:
            if os.path.exists(audio_path):
                os.unlink(audio_path)
            job_queue.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global job_queue
    job_queue = asyncio.Queue()
    cleanup_old_transcripts()
    worker_task = asyncio.create_task(job_worker())
    cleanup_task = asyncio.create_task(cleanup_loop())
    yield
    worker_task.cancel()
    cleanup_task.cancel()


app = FastAPI(title="STT Server", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    return RedirectResponse(url="/static/index.html")


VERSION = "1.5.0"


@app.get("/version")
def version():
    return {"version": VERSION}


@app.get("/health")
def health():
    return {"status": "ok", "queued": job_queue.qsize() if job_queue else 0}


@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    # 5 seconds of audio at 16000Hz
    chunk_stride = 16000 * 5  
    audio_buffer = np.array([], dtype=np.int16)
    
    try:
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue
            
            # Append raw PCM16 bytes
            incoming_array = np.frombuffer(data, dtype=np.int16)
            audio_buffer = np.concatenate((audio_buffer, incoming_array))
            
            while len(audio_buffer) >= chunk_stride:
                chunk = audio_buffer[:chunk_stride]
                audio_buffer = audio_buffer[chunk_stride:]
                
                # Write to temp WAV file
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                scipy.io.wavfile.write(tmp.name, 16000, chunk)
                tmp.close()
                
                def do_transcribe(audio_path=tmp.name):
                    """Local transcription for live mode (no diarization)."""
                    try:
                        model = get_whisper_model()
                        audio = whisperx.load_audio(audio_path)
                        result = model.transcribe(audio, batch_size=8)
                        return " ".join([s["text"] for s in result["segments"]])
                    finally:
                        if os.path.exists(audio_path):
                            os.unlink(audio_path)
                
                loop = asyncio.get_event_loop()
                transcript_text = await loop.run_in_executor(None, do_transcribe)
                
                if transcript_text and transcript_text.strip():
                    print("Live chunk:", transcript_text.strip())
                    await websocket.send_text(transcript_text.strip())
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"Error during live transcription: {e}")


class SummaryRequest(BaseModel):
    text: str


@app.post("/api/summary")
async def generate_summary(body: SummaryRequest):
    """Generate an AI summary of a transcript using Groq Qwen model."""
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="No transcript text provided")
    
    prompt = f"""You are an expert conversation analyst. Analyze the following transcript and provide a structured summary.

Transcript:
---
{body.text.strip()}
---

Provide your analysis in this exact format:

**Topic:** [Main topic/subject of the conversation in 1-2 sentences]

**Summary:** [A concise 3-5 sentence summary of what was discussed]

**Key Points:**
- [Key point 1]
- [Key point 2]
- [Key point 3]

**Speaker Interests:** [What the speaker(s) seem interested in or focused on]

**Sentiment:** [Overall tone - positive, neutral, negative, mixed]

**Action Items:** [Any tasks, follow-ups, or next steps mentioned, or "None identified"]"""

    def call_qwen():
        response = groq_client.chat.completions.create(
            model="qwen/qwen3-32b",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that analyzes transcripts and provides structured summaries. Be concise and insightful. Do not include any thinking or reasoning process in your response - just provide the analysis directly."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1500
        )
        return response.choices[0].message.content
    
    loop = asyncio.get_event_loop()
    summary = await loop.run_in_executor(None, call_qwen)
    
    return {"summary": summary}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    min_speakers: Optional[int] = Form(None),
    max_speakers: Optional[int] = Form(None),
    webhook_url: Optional[str] = Form(None),
    webhook_auth_token: Optional[str] = Form(None),
):
    job_id = str(uuid.uuid4())
    suffix = os.path.splitext(file.filename or "")[1] or ".audio"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        content = await file.read()
        tmp.write(content)
        tmp.close()
    except Exception:
        tmp.close()
        os.unlink(tmp.name)
        raise HTTPException(status_code=500, detail="Failed to write uploaded file")

    if webhook_url:
        effective_webhook = webhook_url
        effective_auth = webhook_auth_token
    else:
        effective_webhook = WEBHOOK_URL if WEBHOOK_ENABLED else None
        effective_auth = WEBHOOK_AUTH_TOKEN

    jobs[job_id] = {"status": "queued", "filename": file.filename}
    await job_queue.put((job_id, tmp.name, file.filename, min_speakers, max_speakers, effective_webhook, effective_auth))

    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = dict(jobs[job_id])
    if job["status"] == "processing" and "started_at" in job:
        elapsed = int(time.time() - job["started_at"])
        job["elapsed"] = f"{elapsed // 60}m {elapsed % 60}s"
    job.pop("started_at", None)
    return job


@app.get("/jobs")
def list_jobs():
    return {jid: {"status": j["status"], "filename": j.get("filename")} for jid, j in jobs.items()}


class SpeakerMapping(BaseModel):
    mapping: dict[str, str]


@app.post("/jobs/{job_id}/apply-mapping")
def apply_mapping(job_id: str, body: SpeakerMapping):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    if jobs[job_id]["status"] != "done":
        raise HTTPException(status_code=400, detail="Job is not complete")

    job_dir = LOCAL_TRANSCRIPT_PATH / job_id
    txt_files = list(job_dir.glob("*.txt"))
    if not txt_files:
        raise HTTPException(status_code=404, detail="Transcript file not found")

    txt_path = txt_files[0]
    stem = txt_path.stem
    text = txt_path.read_text(encoding="utf-8")

    for speaker_id, name in body.mapping.items():
        text = text.replace(speaker_id, name)

    txt_path.write_text(text, encoding="utf-8")

    seg_file = job_dir / f"{stem}_segments.json"
    log_file = job_dir / f"{stem}.log"
    zip_path = job_dir / f"{stem}.zip"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(txt_path, txt_path.name)
        if seg_file.exists():
            zf.write(seg_file, seg_file.name)
        if log_file.exists():
            zf.write(log_file, log_file.name)

    if ARCHIVE_PATH:
        shutil.copy2(zip_path, Path(ARCHIVE_PATH) / zip_path.name)

    return {"status": "ok", "applied": body.mapping}


@app.post("/enroll")
async def enroll(file: UploadFile = File(...), name: str = Form(...)):
    suffix = os.path.splitext(file.filename or "")[1] or ".audio"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        content = await file.read()
        tmp.write(content)
        tmp.close()

        loop = asyncio.get_event_loop()
        audio = await loop.run_in_executor(None, whisperx.load_audio, tmp.name)
        embedding = await loop.run_in_executor(None, extract_embedding_from_audio, audio)
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)

    speakers = load_speakers()
    speakers[name] = {
        "embedding": embedding,
        "enrolled_at": datetime.utcnow().isoformat(),
    }
    save_speakers(speakers)

    return {"status": "enrolled", "name": name}


@app.delete("/speakers/{name}")
def delete_speaker(name: str):
    speakers = load_speakers()
    if name not in speakers:
        raise HTTPException(status_code=404, detail="Speaker not found")
    del speakers[name]
    save_speakers(speakers)
    return {"status": "removed", "name": name}


@app.get("/speakers")
def list_speakers():
    speakers = load_speakers()
    return {
        name: {"enrolled_at": data.get("enrolled_at")}
        for name, data in speakers.items()
    }
