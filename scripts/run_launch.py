"""Run the committed launch commands exactly as the host will.

Every other test drives the engine in-process.  This one spawns
``python -m museengine.server`` as its own process, waits on ``/health``, then
replays the development smoke fixture through the pinned grader's client --
so the thing being checked is the command in SUBMISSION.md, not a harness.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FIXTURE = Path("/root/fixtures/development-smoke.json")
GRADER = "/root/muse_grader"


def run(checkpoint: str, drafter: str, extra: list[str] | None = None) -> dict:
    sys.path.insert(0, GRADER)
    return asyncio.run(_run(checkpoint, drafter, extra or []))


async def _wait_healthy(port: int, process, timeout: float):
    import aiohttp

    deadline = time.time() + timeout
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        while time.time() < deadline:
            if process.poll() is not None:
                return False, f"server exited with code {process.returncode}"
            try:
                async with session.get(f"http://127.0.0.1:{port}/health") as response:
                    if response.status == 200:
                        return True, await response.json()
            except Exception:
                pass
            await asyncio.sleep(1.0)
    return False, "timed out waiting for /health"


async def _one(name: str, argv: list[str], port: int) -> dict:
    import aiohttp
    from grader import Workload, replay

    log_path = Path(f"/tmp/{name}.log")
    started = time.time()
    with log_path.open("wb") as sink:
        process = subprocess.Popen(
            [sys.executable, "-m", "museengine.server", *argv, "--port", str(port)],
            cwd="/root", stdout=sink, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"})
        try:
            healthy, detail = await _wait_healthy(port, process, timeout=900)
            ready_seconds = round(time.time() - started, 1)
            result = {"configuration": name, "argv": argv, "healthy": bool(healthy),
                      "health": detail, "ready_seconds": ready_seconds}
            if not healthy:
                result["server_log_tail"] = log_path.read_text(errors="replace")[-3000:]
                return result
            workload = Workload.load(FIXTURE)
            rows = await replay(workload, f"http://127.0.0.1:{port}/v1/completions")
            expected = json.loads(FIXTURE.read_text())["requests"][0]["expected_completion"]
            row = rows[0]
            async with aiohttp.ClientSession() as session:
                async with session.get(f"http://127.0.0.1:{port}/metrics") as response:
                    result["metrics"] = await response.json()
            result.update({
                "token_ids_match": row.get("token_ids") == expected["token_ids"],
                "text_match": row.get("text") == expected["text"],
                "finish_match": row.get("finish_reason") == expected["finish_reason"],
                "usage_match": row.get("usage") == expected["usage"],
                "error": row.get("error"),
                "served_text": row.get("text"),
            })
        finally:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=60)
    text = log_path.read_text(errors="replace")
    result["startup_log"] = [line for line in text.splitlines()
                             if "] " in line or "WARNING" in line][:40]
    result["exit_code"] = process.returncode
    return result


async def _run(checkpoint: str, drafter: str, extra: list[str]):
    off = ["--model", checkpoint, "--speculation", "off", "--prefix-cache", "off", *extra]
    on = ["--model", checkpoint, "--speculation", "on", "--drafter", drafter,
          "--num-speculative-tokens", "15", "--prefix-cache", "off", *extra]
    report = {"speculation_off": await _one("launch-off", off, 8011),
              "speculation_on": await _one("launch-on", on, 8012)}
    # --prefix-cache on must refuse rather than quietly serve something else.
    refusal = subprocess.run(
        [sys.executable, "-m", "museengine.server", "--model", checkpoint,
         "--prefix-cache", "on", "--port", "8013"],
        cwd="/root", capture_output=True, text=True, timeout=300)
    report["prefix_cache_on_refused"] = {
        "exit_code": refusal.returncode,
        "message": (refusal.stderr or refusal.stdout).strip()[-400:],
    }
    # Configuration B must not merely start: it must actually verify drafted
    # blocks, so the check reads the server's own speculation counters.
    spec = (report["speculation_on"].get("metrics") or {}).get("speculation") or {}
    report["speculation_on_used_drafter"] = spec.get("blocks", 0) > 0
    report["speculation_on_counters"] = spec
    report["speculation_off_has_no_counters"] = (
        "speculation" not in (report["speculation_off"].get("metrics") or {}))
    report["all_passed"] = all(
        report[key].get("healthy") and report[key].get("token_ids_match")
        and report[key].get("text_match") and report[key].get("usage_match")
        and report[key].get("finish_match")
        for key in ("speculation_off", "speculation_on")
    ) and report["prefix_cache_on_refused"]["exit_code"] != 0 \
        and report["speculation_on_used_drafter"] \
        and report["speculation_off_has_no_counters"]
    return report
