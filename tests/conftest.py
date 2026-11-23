import os

import pytest

# The suite is hermetic by default: it runs on the rule-based double, never on a real model server.
# `pytest --llm=local` (or MAILASSISTANT_TEST_LLM=local) runs the same tests against the local model server instead;
# tests that inject their own double (fault injection, scripted answers) keep it. Real-model-only checks live in tests/live.
os.environ["MAILASSISTANT_NO_LOCAL_CONFIG"] = "1"  # a developer's config/settings.local.yaml (API key, provider) must not change the tests


def _select_llm(mode: str) -> None:
    if mode == "local":
        os.environ.pop("MAILASSISTANT_LLM", None)
        os.environ["MAILASSISTANT_LLM_PROVIDER"] = "local"
    else:
        os.environ["MAILASSISTANT_LLM"] = "offline"


_select_llm(os.environ.get("MAILASSISTANT_TEST_LLM", "offline"))


def pytest_addoption(parser):
    parser.addoption("--llm", choices=("offline", "local"), default=None,
                     help="which model backs the suite: the rule-based double (default) or the local model server")
    parser.addoption("--results-jsonl", default=None, help="append one JSON line per finished test (used by scripts/run_suite_local.py)")


def pytest_configure(config):
    if config.getoption("--llm"):
        _select_llm(config.getoption("--llm"))
    if os.environ.get("MAILASSISTANT_LLM", "").lower() != "offline":
        from mailassistant.llm import LLMUnavailable, OpenAICompatLLM, resolve_provider
        from mailassistant.config import Cfg

        try:
            llm = OpenAICompatLLM.from_provider(resolve_provider(Cfg.load(overrides={"llm.provider": "local"})))
            wanted = [llm.resolve_model(a) for a in ("fast-model", "strong-model", "strong-model-b")]
            missing = [m for m in wanted if m not in llm.check(wanted)]
            if missing:
                pytest.exit(f"--llm=local: {llm.base_url} does not serve {missing}", returncode=3)
        except LLMUnavailable as exc:
            pytest.exit(f"--llm=local needs the local model server: {exc}", returncode=3)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("MAILASSISTANT_LLM", "").lower() == "offline":
        return
    for item in items:
        marker = item.get_closest_marker("double")
        if marker:
            item.add_marker(pytest.mark.skip(reason="offline double only: " + (marker.args[0] if marker.args else "")))


def pytest_report_header(config):
    mode = "offline double" if os.environ.get("MAILASSISTANT_LLM", "").lower() == "offline" else "local model server"
    return f"llm backend: {mode}"


def pytest_runtest_logreport(report):
    path = os.environ.get("MAILASSISTANT_RESULTS_JSONL")
    if not path or (report.when != "call" and not (report.when == "setup" and report.outcome != "passed")):
        return
    import json

    with open(path, "a") as f:
        f.write(json.dumps({"id": report.nodeid, "outcome": report.outcome, "when": report.when, "seconds": round(report.duration, 2),
                            "error": (report.longreprtext[-1500:] if report.outcome == "failed" else "")}) + "\n")


from mailassistant.evalkit import build_sandbox, load_corpus

APPT = """From: Riverside Family Clinic
Date: March 3, 2026

This is a reminder of your appointment with Dr. Lee on March 17, 2026 at 10:30 AM.

Please arrive 15 minutes early. If you need to reschedule, please call our office.
"""


@pytest.fixture
def sandbox():
    return build_sandbox()


@pytest.fixture
def corpus():
    return {i["id"]: i for i in load_corpus()}


@pytest.fixture
def write_mail(tmp_path):
    def _write(text: str, name: str = "mail.txt") -> str:
        p = tmp_path / name
        p.write_text(text)
        return str(p)

    return _write
