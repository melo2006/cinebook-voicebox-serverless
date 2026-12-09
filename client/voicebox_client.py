#!/usr/bin/env python3
"""CineBook VoiceBox — RunPod Serverless client (stdlib only).

The command-line twin of the pod's convert.py, pointed at the serverless
endpoint instead of a rented pod. Same job shape: one reference sample +
a set of Google-voice performance MP3s in, one converted MP3 per line out
(-19 LUFS, 44.1 kHz / 192 kbps — the loudnorm happens inside the worker,
exactly as convert.py did it on the pod).

Usage:

    export RUNPOD_API_KEY=…          # never hard-code the key
    export VOICEBOX_ENDPOINT_ID=…    # or pass --endpoint

    python3 voicebox_client.py \
        --ref voices/ron/ref.m4a \
        --voice ron \
        --lines path/to/line-01.mp3 path/to/line-02.mp3 \
        --out-dir ./out

    # a whole folder of lines:
    python3 voicebox_client.py --ref voices/ron/ref.m4a \
        --lines-dir ./performances --out-dir ./out

Each line is submitted as one asynchronous job (POST /v2/<id>/run) and
polled on /v2/<id>/status/<job> until it completes. The reference bytes
are sent with every job: the worker caches the cut excerpt per voice, and
a cold worker needs them — sending them every time keeps every job
self-contained and independent of any particular worker (or pod).

Writes <out-dir>/<line-stem>.mp3 per line plus <out-dir>/report.json.
Exit code 0 only if every line converted.
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_BASE = "https://api.runpod.ai/v2"


def api(method, url, key, payload=None, timeout=120):
    data = None
    headers = {"Authorization": "Bearer %s" % key,
               "Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def submit(endpoint_id, key, job_input):
    return api("POST", "%s/%s/run" % (API_BASE, endpoint_id), key,
               {"input": job_input})


def poll(endpoint_id, key, job_id, deadline_s):
    url = "%s/%s/status/%s" % (API_BASE, endpoint_id, job_id)
    started = time.time()
    while True:
        body = api("GET", url, key, timeout=60)
        status = body.get("status")
        if status == "COMPLETED":
            return body
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError("job %s %s: %s"
                               % (job_id, status, body.get("error")))
        if time.time() - started > deadline_s:
            raise TimeoutError("job %s still %s after %.0fs"
                               % (job_id, status, deadline_s))
        time.sleep(5)


def convert_one(endpoint_id, key, line_path, ref_b64, voice, out_dir,
                deadline_s):
    audio_b64 = base64.b64encode(line_path.read_bytes()).decode("ascii")
    job_input = {
        "audio_base64": audio_b64,
        "filename": line_path.name,
        "voice": voice,
        "ref_audio_base64": ref_b64,
        "ref_filename": "ref.m4a",
    }
    submitted = submit(endpoint_id, key, job_input)
    job_id = submitted["id"]
    done = poll(endpoint_id, key, job_id, deadline_s)
    output = done.get("output") or {}
    if output.get("error"):
        raise RuntimeError(output["error"])
    audio = base64.b64decode(output["audio_base64"])
    dst = out_dir / (line_path.stem + ".mp3")
    dst.write_bytes(audio)
    return {
        "file": line_path.name,
        "job_id": job_id,
        "output": str(dst),
        "delay_ms": done.get("delayTime"),
        "execution_ms": done.get("executionTime"),
        "worker_id": done.get("workerId"),
        "elapsed_s": output.get("elapsed_s"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint",
                        default=os.environ.get("VOICEBOX_ENDPOINT_ID"),
                        help="RunPod endpoint id (or $VOICEBOX_ENDPOINT_ID)")
    parser.add_argument("--ref", required=True,
                        help="target-voice sample (wav/mp3/flac/m4a)")
    parser.add_argument("--voice", default="ron",
                        help="voice label used for the worker ref cache")
    parser.add_argument("--lines", nargs="*", default=[],
                        help="performance MP3s to convert")
    parser.add_argument("--lines-dir", default=None,
                        help="…or a directory whose *.mp3 are the lines")
    parser.add_argument("--out-dir", default="./voicebox-out")
    parser.add_argument("--timeout", type=float, default=1800,
                        help="per-job poll deadline, seconds (cold starts "
                             "include the model load; default 1800)")
    args = parser.parse_args(argv)

    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        print("ERROR: RUNPOD_API_KEY is not set", file=sys.stderr)
        return 2
    if not args.endpoint:
        print("ERROR: no endpoint id (--endpoint or $VOICEBOX_ENDPOINT_ID)",
              file=sys.stderr)
        return 2

    lines = [Path(p) for p in args.lines]
    if args.lines_dir:
        lines += sorted(Path(args.lines_dir).glob("*.mp3"))
    if not lines:
        print("ERROR: no lines given (--lines or --lines-dir)", file=sys.stderr)
        return 2

    ref_path = Path(args.ref)
    ref_b64 = base64.b64encode(ref_path.read_bytes()).decode("ascii")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for line in lines:
        started = time.time()
        record = {"file": line.name, "status": "failed", "error": None}
        try:
            info = convert_one(args.endpoint, key, line, ref_b64,
                               args.voice, out_dir, args.timeout)
            record.update(status="ok", **info)
            print("[voicebox] OK %s (job %s, exec %s ms)"
                  % (line.name, info["job_id"], info["execution_ms"]),
                  flush=True)
        except Exception as exc:
            record["error"] = str(exc)
            print("[voicebox] FAILED %s: %s" % (line.name, exc), flush=True)
        record["wall_s"] = round(time.time() - started, 1)
        results.append(record)

    ok = sum(1 for r in results if r["status"] == "ok")
    report = {"endpoint": args.endpoint, "voice": args.voice,
              "ref": str(ref_path), "results": results,
              "summary": {"total": len(results), "ok": ok,
                          "failed": len(results) - ok}}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2),
                                         encoding="utf-8")
    print("[voicebox] done: %d ok, %d failed -> %s"
          % (ok, len(results) - ok, out_dir / "report.json"))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
