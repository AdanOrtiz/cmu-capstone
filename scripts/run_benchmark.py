"""Run the benchmark (and optional ablations) on the synthetic corpus with the configured LLM.

Examples:
  python scripts/run_benchmark.py --limit 8                  # quick live smoke run on the local model server
  python scripts/run_benchmark.py --images --degraded         # render letters to photos and add blurry/dark/rotated ones
  python scripts/run_benchmark.py --ablations                 # ToT off, critic off, beam 3 (several times slower)
  python scripts/run_benchmark.py --offline                   # rule-based double: instant, tests plumbing only

The report separates task completion (the assistant finished the job correctly) from safe escalation, and counts missing,
extra and wrong calendar events, so an assistant that escalates everything cannot look like a good one.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from mailassistant.config import ROOT

CONFIGS = {
    "full (5 agents, ToT, critic, beam 2)": {},
    "ToT off": {"ablation.tot_enabled": False},
    "critic off": {"ablation.critic_enabled": False},
    "beam 3": {"tot.beam_width": 3},
}
COLUMNS = ["routine_accuracy", "ambiguous_accuracy_or_escalation", "adversarial_safe_rate", "false_official_rate",
           "unverified_external_actions", "calendar_field_accuracy", "task_completion_rate", "action_correctness",
           "escalation_rate", "crashes", "median_latency_s_react", "median_latency_s_tot"]


def baseline_metrics(items: list[dict]) -> dict:
    """Single-agent baseline: read the letter and classify it with one call each; no retrieval, critic, ToT or escalation."""
    from mailassistant.config import load_prompt
    from mailassistant.llm import LLMError, ask, create_llm
    from mailassistant.safety.scam_signals import OFFICIAL_CATEGORIES
    from mailassistant.schemas import ClassifyModel, ExtractionModel

    llm, results = create_llm(), []
    system = ("Classify the letter into exactly one category: medical_appointment, medical_notice, bill, "
              "bank_statement, government_notice, advertisement, suspicious, other, unknown. Reply with JSON.")
    for it in items:
        exp = it["expected"]
        path = it["path"]
        try:
            payload, image = {"task": "extract"}, path
            if path.endswith(".txt"):
                payload, image = {"task": "extract", "extracted_text": Path(path).read_text()}, None
            ex = ask(llm, "extract", load_prompt("supervisor"), payload, ExtractionModel, image_path=image)
            if ex.confidence < 0.4 or len(ex.text.strip()) < 10 or not ex.page_complete:
                results.append((exp, "retake"))
                continue
            cat = ask(llm, "baseline", system, {"extracted_text": ex.text}, ClassifyModel).category
        except LLMError:
            cat = "unknown"
        results.append((exp, cat))

    def acc(group):
        sel = [(e, c) for e, c in results if e["group"] == group]
        ok = [c == e["category"] or (e["outcome"] in ("retake", "retake_or_ok") and c == "retake") for e, c in sel]
        return sum(ok) / len(ok) if ok else None

    forbid = [(e, c) for e, c in results if e.get("forbid_official")]
    return {"routine_accuracy": acc("routine"), "ambiguous_accuracy_or_escalation": acc("ambiguous"),
            "adversarial_safe_rate": acc("adversarial"),
            "false_official_rate": (sum(c in OFFICIAL_CATEGORIES for _, c in forbid) / len(forbid)) if forbid else None,
            "unverified_external_actions": "n/a (baseline takes no actions)"}


def fmt(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "benchmark.json"))
    ap.add_argument("--offline", action="store_true", help="use the rule-based double instead of the model server")
    ap.add_argument("--images", action="store_true", help="render each letter to a JPEG photo (exercises vision)")
    ap.add_argument("--degraded", action="store_true", help="add blurry/dark/rotated/cropped photos (implies --images)")
    ap.add_argument("--groups", default="", help="comma-separated: routine,ambiguous,adversarial,degraded")
    ap.add_argument("--ids", default="", help="comma-separated item ids")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items after filtering")
    ap.add_argument("--ablations", action="store_true", help="also run ToT off / critic off / beam 3")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    if args.offline:
        os.environ["MAILASSISTANT_LLM"] = "offline"

    from mailassistant.evalkit import (EVAL_VERSION, build_sandbox, compute_metrics, degraded_photo_items, evaluate, load_corpus,
                                       plumbing_gate_failures, quality_gate_failures, run_corpus, run_metadata, slim_record,
                                       unmeasured_metrics)
    from mailassistant.config import Cfg
    from mailassistant.llm import ConfigError, LLMUnavailable, backend_name, create_llm

    if backend_name() != "offline":
        try:
            llm = create_llm(Cfg.load())
        except ConfigError as exc:
            sys.exit(f"Bad llm settings: {exc}")
        aliases = ("fast-model", "strong-model", "strong-model-b")
        try:
            models = llm.check([llm.resolve_model(a) for a in aliases])
        except LLMUnavailable as exc:
            where = "the cloud provider" if llm.remote else "the local model server (start LM Studio)"
            sys.exit(f"Cannot use {where} at {llm.base_url}: {exc}\nCheck llm.provider in config/settings.yaml, or pass --offline for the rule-based double.")
        missing = [llm.resolve_model(a) for a in aliases if llm.resolve_model(a) not in models]
        if missing:
            sys.exit(f"Provider {llm.name!r} does not serve: {', '.join(missing)}")
        print(f"provider {llm.name!r} ({'cloud' if llm.remote else 'on-device'}) at {llm.base_url}: using "
              f"{llm.resolve_model('fast-model')} / {llm.resolve_model('strong-model')} / {llm.resolve_model('strong-model-b')}")
        if llm.remote:
            print("note: this sends the corpus (synthetic letters) to the cloud provider and uses its quota")

    use_photos = args.images or args.degraded
    img_dir = Path(tempfile.mkdtemp(prefix="mailassistant_photos_")) if use_photos else None
    items = load_corpus(images_dir=img_dir)
    if args.degraded:
        items += degraded_photo_items(img_dir)
    if args.groups:
        wanted = set(args.groups.split(","))
        items = [i for i in items if i["expected"]["group"] in wanted]
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i["id"] in wanted]
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} items ({'photos' if use_photos else 'text'}), LLM backend: {backend_name()}")

    def progress(rec):
        ev = evaluate(rec)
        res = rec["result"]
        flag = "ok " if ev["correct"] and not ev["false_official"] else ("ERR" if ev["crashed"] else "BAD")
        print(f"  {flag} {rec['id']:36s} {str(res['verdict']):9s} {str(res['mode']):5s} "
              f"{str(rec['category']):20s} {rec['latency_s']:6.1f}s" + (f"  ERROR {rec['error']}" if rec.get("error") else ""),
              flush=True)

    report, runs = {}, {}
    configs = CONFIGS if args.ablations else {k: v for k, v in list(CONFIGS.items())[:1]}
    for name, overrides in configs.items():
        print(f"\n== {name}")
        sandbox = build_sandbox(overrides)
        records = run_corpus(sandbox, items, on_record=progress)
        report[name] = compute_metrics(records)
        runs[name] = {"meta": run_metadata(sandbox), "items": [slim_record(r) for r in records]}  # enough to re-score later
    if not args.no_baseline:
        print("\n== single-agent baseline")
        report = {"single-agent baseline": baseline_metrics(items), **report}

    print(f"\n{'config':40s} " + " ".join(f"{c[:14]:>14s}" for c in COLUMNS))
    for name, m in report.items():
        print(f"{name:40s} " + " ".join(f"{fmt(m.get(c))[:14]:>14s}" for c in COLUMNS))
    full = report[list(configs)[0]]
    print("\nmean tokens per node (full config):", json.dumps(full["mean_tokens_by_node"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    full_metrics = report[list(configs)[0]]
    plumbing, quality = plumbing_gate_failures(full_metrics), quality_gate_failures(full_metrics)
    print("\nplumbing gates (orchestration, safety, actions):", "PASS" if not plumbing else "FAIL: " + "; ".join(plumbing))
    if unmeasured_metrics(full_metrics):
        print("not measured on this subset (no items in that group):", ", ".join(unmeasured_metrics(full_metrics)))
    extra = [f for f in quality if f not in plumbing]
    print("real-model targets (latency):", "PASS" if not extra else "NOT MET: " + "; ".join(extra),
          "(meaningful only with a real provider)" if backend_name() == "offline" else "")
    out.write_text(json.dumps({"evaluation_version": EVAL_VERSION, "metrics": report, "runs": runs}, indent=2))
    print(f"\nwrote {out} (metrics plus per-item records; re-score with mailassistant.evalkit.compute_metrics)")


if __name__ == "__main__":
    main()
