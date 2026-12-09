#!/usr/bin/env python3
"""CineBook VoiceBox — RunPod Serverless handler (LAION Chatterbox VC).

One job = one source performance re-voiced into one target voice. This is
the serverless twin of the pod batch pipeline in ~/workspace/voicebox-gpu
(convert.py): same reference handling (8 s excerpt from the first speech
onset, 24 kHz), same working rates (source 16 kHz mono), same output
contract (two-pass loudnorm to -19 LUFS, 44.1 kHz / 192 kbps mono MP3).

Job input (all fields optional except one audio source and, for a voice the
worker has not seen, one reference source):

    {
      "audio_base64": "...",        # source performance (mp3/wav/m4a bytes)
      "audio_url":    "https://…",  # …or a URL to fetch it from
      "filename":     "line-01.mp3",
      "voice":        "ron",        # label used for the reference cache
      "ref_audio_base64": "...",    # target-voice sample (any ffmpeg format)
      "ref_url":      "https://…"   # …or a URL to fetch it from
    }

The reference is sent with the job on purpose: the worker image contains
code and public model weights only, never a person's voiceprint. The
worker caches the cut reference per voice label (keyed by the SHA-256 of
the bytes sent), so a warm worker re-uses it; a cold worker simply needs
the reference included again, which the client wrapper always does.

Job output:

    {"audio_base64": "…", "format": "mp3", "sample_rate": 44100,
     "voice": "ron", "input_duration_s": …, "output_duration_s": …,
     "elapsed_s": …}
"""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

TARGET_LUFS = -19.0
LOUDNORM_TP = -1.5
LOUDNORM_LRA = 11
CHATTERBOX_RATE = 16000          # S3Tokenizer working rate (as convert.py)
CHATTERBOX_REF_RATE = 24000
CHATTERBOX_REF_SECONDS = 8.0
OUTPUT_RATE = 44100
OUTPUT_BITRATE = "192k"

WORK_ROOT = Path(os.environ.get("VOICEBOX_WORK", "/tmp/voicebox"))
VOICES_DIR = WORK_ROOT / "voices"

_VC = None  # VoiceConverter singleton (loaded once per worker)


# ---------------------------------------------------------------------------
# Small ffmpeg helpers (same algorithms as convert.py)
# ---------------------------------------------------------------------------

def run(cmd, timeout=None):
    proc = subprocess.run(cmd, timeout=timeout, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def ffprobe_duration(path):
    rc, out, _ = run(["ffprobe", "-v", "error", "-show_entries",
                      "format=duration", "-of",
                      "default=noprint_wrappers=1:nokey=1", str(path)])
    if rc != 0:
        return None
    try:
        return float(out.strip())
    except ValueError:
        return None


def speech_onset(path):
    """Seconds where speech starts (end of leading silence); 0.0 if the
    file starts with speech or detection fails."""
    _, _, err = run(["ffmpeg", "-i", str(path),
                     "-af", "silencedetect=noise=-45dB:d=0.25",
                     "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", err)]
    if starts and ends and starts[0] < 0.05:
        return ends[0]
    return 0.0


def cut_reference(ref_src, dst):
    """Cut the Chatterbox reference excerpt: 8 s from the first speech
    onset at 24 kHz mono (convert.py's cut_reference, Chatterbox branch)."""
    duration = ffprobe_duration(ref_src)
    if duration is None:
        raise RuntimeError("ffprobe could not read reference %s" % ref_src)
    onset = speech_onset(ref_src)
    length = min(CHATTERBOX_REF_SECONDS, max(0.0, duration - onset))
    if length < 1.0:
        onset, length = 0.0, min(CHATTERBOX_REF_SECONDS, duration)
    rc, _, err = run(["ffmpeg", "-y", "-ss", "%.3f" % onset, "-i", str(ref_src),
                      "-t", "%.3f" % length, "-ac", "1",
                      "-ar", str(CHATTERBOX_REF_RATE),
                      "-c:a", "pcm_s16le", str(dst)])
    if rc != 0:
        raise RuntimeError("ffmpeg reference cut failed: %s" % err[-400:])


def transcode_to_wav(src, dst, rate):
    rc, _, err = run(["ffmpeg", "-y", "-i", str(src), "-ac", "1",
                      "-ar", str(rate), "-c:a", "pcm_s16le", str(dst)])
    if rc != 0:
        raise RuntimeError("ffmpeg transcode failed: %s" % err[-400:])


def loudnorm_to_mp3(src_wav, dst_mp3):
    """Two-pass loudnorm to TARGET_LUFS, MP3 out (as convert.py)."""
    base = "loudnorm=I=%.1f:TP=%.1f:LRA=%d" % (TARGET_LUFS, LOUDNORM_TP,
                                               LOUDNORM_LRA)
    _, _, err = run(["ffmpeg", "-i", str(src_wav), "-vn", "-af",
                     base + ":print_format=json", "-f", "null", "-"])
    filt = base
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.DOTALL)
    if match:
        try:
            m = json.loads(match.group(0))
            filt = (base + ":measured_I=%s:measured_TP=%s:measured_LRA=%s"
                    ":measured_thresh=%s:offset=%s:linear=true"
                    % (m["input_i"], m["input_tp"], m["input_lra"],
                       m["input_thresh"], m["target_offset"]))
        except (KeyError, ValueError):
            filt = base
    rc, _, err2 = run(["ffmpeg", "-y", "-i", str(src_wav), "-vn", "-af", filt,
                       "-ar", str(OUTPUT_RATE), "-ac", "1",
                       "-c:a", "libmp3lame", "-b:a", OUTPUT_BITRATE,
                       str(dst_mp3)])
    if rc != 0:
        raise RuntimeError("loudnorm encode failed: %s" % err2[-400:])


# ---------------------------------------------------------------------------
# VoiceConverter singleton + reference cache
# ---------------------------------------------------------------------------

def get_converter():
    global _VC
    if _VC is None:
        from chatterbox_vc import VoiceConverter
        _VC = VoiceConverter(device="cuda:0")
    return _VC


def fetch_bytes(job_input, b64_key, url_key):
    if job_input.get(b64_key):
        return base64.b64decode(job_input[b64_key])
    if job_input.get(url_key):
        with urllib.request.urlopen(job_input[url_key], timeout=300) as resp:
            return resp.read()
    return None


def resolve_reference(job_input, voice, job_dir):
    """Return the path of the cut 24 kHz reference excerpt for `voice`,
    cutting and caching it if this worker has not seen these exact bytes."""
    ref_bytes = fetch_bytes(job_input, "ref_audio_base64", "ref_url")
    cache_dir = VOICES_DIR / voice
    cache_dir.mkdir(parents=True, exist_ok=True)
    excerpt = cache_dir / "ref_chatterbox.wav"
    hash_file = cache_dir / "ref.sha256"

    if ref_bytes is None:
        if excerpt.is_file():
            return excerpt  # warm worker, voice already cached
        raise RuntimeError(
            "no reference audio supplied and voice %r is not cached on "
            "this worker; include ref_audio_base64 or ref_url" % voice)

    digest = hashlib.sha256(ref_bytes).hexdigest()
    if excerpt.is_file() and hash_file.is_file() \
            and hash_file.read_text().strip() == digest:
        return excerpt

    suffix = Path(job_input.get("ref_filename", "ref.m4a")).suffix or ".m4a"
    raw = job_dir / ("ref_source" + suffix)
    raw.write_bytes(ref_bytes)
    cut_reference(raw, excerpt)
    hash_file.write_text(digest)
    return excerpt


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

def convert_job(job_input):
    started = time.time()
    voice = (job_input.get("voice") or "ron").strip().lower()

    audio_bytes = fetch_bytes(job_input, "audio_base64", "audio_url")
    if audio_bytes is None:
        raise RuntimeError("no source audio: include audio_base64 or audio_url")

    with tempfile.TemporaryDirectory(dir=str(WORK_ROOT)) as tmp:
        job_dir = Path(tmp)
        ref_wav = resolve_reference(job_input, voice, job_dir)

        suffix = Path(job_input.get("filename", "line.mp3")).suffix or ".mp3"
        src_raw = job_dir / ("source" + suffix)
        src_raw.write_bytes(audio_bytes)
        in_duration = ffprobe_duration(src_raw)

        src_wav = job_dir / "source_16k.wav"
        transcode_to_wav(src_raw, src_wav, CHATTERBOX_RATE)

        raw_wav = job_dir / "converted_raw.wav"
        vc = get_converter()
        vc.set_target_voice(str(ref_wav))
        vc.convert(str(src_wav), str(ref_wav), str(raw_wav))

        out_mp3 = job_dir / "converted.mp3"
        loudnorm_to_mp3(raw_wav, out_mp3)
        out_bytes = out_mp3.read_bytes()

    return {
        "audio_base64": base64.b64encode(out_bytes).decode("ascii"),
        "format": "mp3",
        "sample_rate": OUTPUT_RATE,
        "voice": voice,
        "input_duration_s": in_duration,
        "output_duration_s": ffprobe_duration_bytes(out_bytes),
        "elapsed_s": round(time.time() - started, 3),
    }


def ffprobe_duration_bytes(data):
    """Duration of an in-memory audio file, via a temp file."""
    fd, name = tempfile.mkstemp(suffix=".mp3", dir=str(WORK_ROOT))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return ffprobe_duration(name)
    finally:
        os.unlink(name)


def handler(job):
    try:
        return convert_job(job.get("input") or {})
    except Exception as exc:  # surface as a job error, keep the worker alive
        return {"error": "%s: %s" % (type(exc).__name__, exc)}


if __name__ == "__main__":
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    if "--selftest" in sys.argv:
        # Import-level smoke test (no GPU work): verifies the module and
        # ffmpeg/ffprobe are wired up. Used by the image build.
        assert ffprobe_duration(__file__) is None  # not audio: must not crash
        print("handler selftest OK")
        sys.exit(0)
    import runpod
    runpod.serverless.start({"handler": handler})
