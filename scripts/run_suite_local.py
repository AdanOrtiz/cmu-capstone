"""Run the whole test suite against the local model server, in batches, with a resumable checkpoint.

    python scripts/run_suite_local.py                # all tests, 25 per batch; resumes from the checkpoint if one exists
    python scripts/run_suite_local.py --fresh        # ignore the checkpoint and start over
    python scripts/run_suite_local.py --retry-failed # re-run only the tests that failed or errored in the checkpoint
    python scripts/run_suite_local.py tests/unit     # a subset (any pytest paths or node ids)
    python scripts/run_suite_local.py --status       # print the checkpoint summary and exit

Each batch is a separate pytest process (`--llm=local`), so a crash or a hung model only loses that batch. After every batch the
checkpoint (reports/local_suite/checkpoint.json) is rewritten atomically; re-running the script continues at the first unfinished batch.
Results are slow by design: every test that reaches an agent makes real model calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "local_suite"
CHECKPOINT = OUT / "checkpoint.json"
PY = sys.executable


def collect(paths: list[str]) -> list[str]:
    proc = subprocess.run([PY, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *paths],
                          cwd=ROOT, capture_output=True, text=True)
    ids = [ln.strip() for ln in proc.stdout.splitlines() if "::" in ln and not ln.startswith(" ")]
    if proc.returncode not in (0, 5) or not ids:
        sys.exit(f"could not collect tests:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return ids


def load() -> dict | None:
    return json.loads(CHECKPOINT.read_text()) if CHECKPOINT.exists() else None


def save(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, CHECKPOINT)


def summarize(state: dict) -> str:
    counts: dict[str, int] = {}
    for r in state["results"].values():
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    done = sum(1 for b in state["batches"] if b["status"] == "done")
    seconds = sum(r.get("seconds", 0) for r in state["results"].values())
    return (f"{done}/{len(state['batches'])} batches done, {len(state['results'])}/{state['total']} tests recorded "
            f"{counts} ({seconds / 60:.1f} min of test time)")


def run_batch(index: int, ids: list[str], timeout: int) -> dict:
    results_file = OUT / f"batch_{index:03d}.jsonl"
    results_file.unlink(missing_ok=True)
    env = {**os.environ, "MAILASSISTANT_RESULTS_JSONL": str(results_file), "MAILASSISTANT_TEST_LLM": "local"}
    env.pop("MAILASSISTANT_LLM", None)
    started = time.time()
    status, code = "done", None
    try:
        proc = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--llm=local", *ids], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=timeout)
        code = proc.returncode
        (OUT / f"batch_{index:03d}.log").write_text(proc.stdout + "\n" + proc.stderr)
        if code == 3:  # the local server is not reachable: nothing was tested, so do not record the batch as done
            status = "server-unavailable"
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        (OUT / f"batch_{index:03d}.log").write_text(str(exc.stdout or "") + f"\nTIMEOUT after {timeout}s")
    got: dict[str, dict] = {}
    if results_file.exists():
        for line in results_file.read_text().splitlines():
            r = json.loads(line)
            # a failing teardown or setup should not hide an earlier failure, and any failure outranks a pass
            if r["id"] not in got or r["outcome"] == "failed":
                got[r["id"]] = r
    for tid in ids:
        got.setdefault(tid, {"id": tid, "outcome": "no-result", "seconds": 0, "error": f"batch {status}, exit code {code}"})
    return {"status": status, "exit_code": code, "wall_seconds": round(time.time() - started, 1), "results": got}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="pytest paths or node ids (default: the whole suite)")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--batch-timeout", type=int, default=7200, help="seconds before a batch is abandoned (default 2 h)")
    ap.add_argument("--fresh", action="store_true", help="ignore any checkpoint")
    ap.add_argument("--retry-failed", action="store_true", help="re-run only tests that did not pass in the checkpoint")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    state = load()
    if args.status:
        if not state:
            print("no checkpoint")
            return 1
        print(summarize(state))
        for r in state["results"].values():
            if r["outcome"] not in ("passed", "skipped"):
                print(f"  {r['outcome']:9} {r['id']}")
        return 0

    if args.retry_failed:
        if not state:
            sys.exit("no checkpoint to retry from")
        ids = [t for t, r in state["results"].items() if r["outcome"] not in ("passed", "skipped")]
        if not ids:
            print("nothing to retry")
            return 0
        previous = state["results"]
        state = None
    else:
        ids = collect(args.paths)
        previous = {}

    signature = hashlib.sha1("\n".join(ids).encode()).hexdigest()
    if args.fresh or not state or state["signature"] != signature or state["batch_size"] != args.batch_size:
        if state and not args.fresh:
            print("checkpoint does not match this selection or batch size; starting over")
        state = {"signature": signature, "batch_size": args.batch_size, "total": len(ids), "results": {},
                 "batches": [{"index": i, "ids": ids[s:s + args.batch_size], "status": "pending"}
                             for i, s in enumerate(range(0, len(ids), args.batch_size))]}
        save(state)
    print(f"{len(ids)} tests in {len(state['batches'])} batches of {args.batch_size}; checkpoint: {CHECKPOINT.relative_to(ROOT)}")

    for batch in state["batches"]:
        if batch["status"] == "done":
            continue
        print(f"batch {batch['index'] + 1}/{len(state['batches'])} ({len(batch['ids'])} tests) ...", flush=True)
        outcome = run_batch(batch["index"], batch["ids"], args.batch_timeout)
        batch.update(status=outcome["status"], exit_code=outcome["exit_code"], wall_seconds=outcome["wall_seconds"])
        if outcome["status"] == "server-unavailable":
            save(state)
            print("the local model server is not reachable; fix it and re-run to resume")
            return 3
        state["results"].update(outcome["results"])
        save(state)
        bad = [r["id"] for r in outcome["results"].values() if r["outcome"] not in ("passed", "skipped")]
        print(f"  {outcome['status']} in {outcome['wall_seconds']}s, {len(bad)} not passing", flush=True)
        for t in bad:
            print(f"    {outcome['results'][t]['outcome']:9} {t}")

    print(summarize(state))
    if previous:
        fixed = [t for t in ids if previous.get(t, {}).get("outcome") not in ("passed", "skipped")
                 and state["results"][t]["outcome"] == "passed"]
        print(f"{len(fixed)} of {len(ids)} retried tests now pass")
    return 0 if all(r["outcome"] in ("passed", "skipped") for r in state["results"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
