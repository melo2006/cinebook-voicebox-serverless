# CineBook VoiceBox — Serverless Voice Conversion

The "no more begging" lane: LAION Chatterbox voice conversion running as a
**RunPod Serverless** endpoint instead of a rented pod. No pod to start, no
host whose GPUs can be full — a job arrives, a flex worker wakes wherever
RunPod has a free card, converts, and scales back to zero. Idle cost: **$0**
(`workersMin: 0`).

It is the serverless twin of the pod batch pipeline (`convert.py` in
`~/workspace/voicebox-gpu`) and honours the same contract:

| | |
|---|---|
| Engine | LAION Chatterbox VC (S3Gen), torch 2.6.0 / cu124 |
| Reference | 8 s excerpt cut from the first speech onset, 24 kHz |
| Source working rate | 16 kHz mono |
| Output | MP3, 44.1 kHz / 192 kbps mono, two-pass loudnorm to **−19 LUFS** |
| Model weights | `ResembleAI/chatterbox` (~1.5 GB), baked into the image |

## Image

`ghcr.io/melo2006/cinebook-voicebox-serverless:latest`, built and pushed by
the GitHub Actions workflow in this repo (`.github/workflows/build.yml`).
The repo — and therefore the package — is **public on purpose**: RunPod can
pull a public image with no registry credentials, and the image contains
only code and public model weights. **No person's voice reference is baked
into the image.** The target-voice sample travels with each job and is
cached per-worker (see `handler.py`).

## Endpoint

- Created via the RunPod GraphQL API (`saveTemplate` + `saveEndpoint`).
- GPU class: `AMPERE_24` (24 GB flex, ≈ $0.75/hr *while a worker runs*).
- `workersMin: 0` — scale to zero; nothing bills while idle.
- Endpoint id: recorded in `~/workspace/your_files/serverless-voice-lane/REPORT.md`
  and in the AiBookAlive worker notes; the client also accepts
  `$VOICEBOX_ENDPOINT_ID`.

## Calling it — the book pipeline way

```bash
export RUNPOD_API_KEY=…            # from the secure store, never committed
export VOICEBOX_ENDPOINT_ID=…

python3 client/voicebox_client.py \
    --ref voices/ron/ref.m4a \
    --voice ron \
    --lines-dir ./performances \
    --out-dir ./converted
```

`client/voicebox_client.py` is stdlib-only Python 3, mirroring
`convert.py`'s usage: one reference + a set of performance MP3s in, one
converted MP3 per line out, plus a `report.json` with per-job ids and
RunPod's own delay/execution timings.

## Calling it — raw API

```bash
curl -X POST https://api.runpod.ai/v2/<ENDPOINT_ID>/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input": {
        "audio_base64": "<base64 of the performance mp3>",
        "filename": "line-01.mp3",
        "voice": "ron",
        "ref_audio_base64": "<base64 of the target-voice sample>",
        "ref_filename": "ref.m4a"
      }}'
# → {"id": "<job>", "status": "IN_QUEUE"}
curl https://api.runpod.ai/v2/<ENDPOINT_ID>/status/<job> \
  -H "Authorization: Bearer $RUNPOD_API_KEY"
# → {"status": "COMPLETED", "output": {"audio_base64": "…", …}}
```

`audio_url` / `ref_url` may replace the base64 fields. The output's
`audio_base64` is the finished MP3 (−19 LUFS).

## Adding a future voice

1. Put the person's clean reference recording (30 s – 3 min of single
   speaker speech is plenty) at `voices/<name>/ref.<ext>` next to the
   client (client-side layout only — nothing is uploaded to this repo).
2. Call the client with `--voice <name> --ref voices/<name>/ref.<ext>`.
3. Done. The worker cuts the 8 s excerpt itself and caches it under that
   label; no image rebuild, no endpoint change.

## Files

- `handler.py` — the serverless worker (job in → converted MP3 out).
- `Dockerfile` — Chatterbox-only venv + baked weights + handler.
- `client/voicebox_client.py` — the pipeline client described above.
- `.github/workflows/build.yml` — image build & publish.
