"""Flush the running server's stored data and start again from zero (the command-line twin of the engineering view's Data tab).

  .venv/bin/python scripts/reset_data.py                      # show what is stored, ask for confirmation, delete everything
  .venv/bin/python scripts/reset_data.py --dry-run            # only show what would be deleted
  .venv/bin/python scripts/reset_data.py --yes                # no prompt (for scripts and CI)
  .venv/bin/python scripts/reset_data.py --groups telemetry,questions --yes
  .venv/bin/python scripts/reset_data.py --url http://localhost:8000 --api-key ...   (or MAILASSISTANT_API_KEY)

It calls POST /api/ops/reset, so it works against any running instance. Exit code 0 means everything requested was
deleted (or previewed); 1 means the server refused or a group failed; 2 means the server could not be reached.
"""
import argparse
import os
import sys

import httpx

GROUPS = ["letters", "memory", "calendar", "emails", "questions", "telemetry", "profiles"]


def fail(msg: str, code: int = 1):
    print(msg, file=sys.stderr)
    sys.exit(code)


def call(client: httpx.Client, method: str, path: str, **kw):
    try:
        r = client.request(method, path, **kw)
    except httpx.TransportError as exc:
        fail(f"Cannot reach the server at {client.base_url}: {exc}", 2)
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        fail(f"{method} {path} -> HTTP {r.status_code}: {detail}")
    return r.json()


def show(groups: dict, key: str) -> int:
    total = 0
    for name, g in groups.items():
        counts = g["counts"] if key == "counts" else g["removed"]
        n = sum(counts.values())
        total += n
        detail = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in counts.items() if v) or "empty"
        print(f"  {name:10s} {n:6d}  {detail}" + (f"   !! {g['error']}" if g.get("error") else ""))
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("MAILASSISTANT_URL", "http://localhost:8000"))
    ap.add_argument("--api-key", default=os.environ.get("MAILASSISTANT_API_KEY", ""), help="X-API-Key, if the server requires one")
    ap.add_argument("--groups", default="all", help=f"comma separated: all, {', '.join(GROUPS)}")
    ap.add_argument("--dry-run", action="store_true", help="only report what would be deleted")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--force", action="store_true", help="if letters or questions are being processed, wait (up to 30 s) for them to finish, then delete; new requests are refused meanwhile")
    args = ap.parse_args()

    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    client = httpx.Client(base_url=args.url.rstrip("/"), headers=headers, timeout=120)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()] or ["all"]

    state = call(client, "GET", "/api/ops/data")
    print(f"Stored at {args.url}:")
    show(state["groups"], "counts")
    if not state["allow_reset"] and not args.dry_run:
        fail("Reset is switched off on this server (ops.allow_reset / MAILASSISTANT_ALLOW_RESET).")

    if args.dry_run:
        out = call(client, "POST", "/api/ops/reset", json={"dry_run": True, "groups": groups})
        print("\nA reset of the selected groups would delete:")
        show(out["groups"], "removed")
        return

    word = state["confirm_word"]
    if not args.yes:
        print(f"\nThis permanently deletes the selected data ({', '.join(groups)}).")
        if input(f"Type {word} to continue: ").strip() != word:
            fail("Not confirmed; nothing was deleted.")
    out = call(client, "POST", "/api/ops/reset", json={"confirm": word, "groups": groups, "force": args.force})
    print("\nDeleted:")
    total = show(out["groups"], "removed")
    bad = {g: r["error"] for g, r in out["groups"].items() if not r["ok"]}
    if bad:
        fail(f"{total} items deleted, but these groups failed: {bad}")
    print(f"\nDone: {total} items deleted. The system is empty.")


if __name__ == "__main__":
    main()
