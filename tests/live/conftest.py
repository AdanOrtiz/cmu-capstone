import os

import pytest

from mailassistant.config import Cfg
from mailassistant.llm import LLMUnavailable, OpenAICompatLLM, resolve_provider

ALIASES = ("fast-model", "strong-model", "strong-model-b")


def _env_without_provider_overrides() -> dict:
    return {k: v for k, v in os.environ.items() if k not in ("MAILASSISTANT_LLM_PROVIDER", "LLM_API_KEY")}


def _serving(llm):
    try:
        available = llm.check([llm.resolve_model(a) for a in ALIASES])
    except LLMUnavailable as exc:
        pytest.skip(str(exc))
    for alias in ALIASES:
        if llm.resolve_model(alias) not in available:
            pytest.skip(f"model {llm.resolve_model(alias)!r} is not served by {llm.base_url}")
    return llm


@pytest.fixture(scope="session")
def live_llm():
    """Real local model server (the `local` provider; http://localhost:1235/v1 unless LLM_BASE_URL is set). Skips if it is not running."""
    cfg = Cfg.load(overrides={"llm.provider": "local"})
    return _serving(OpenAICompatLLM.from_provider(resolve_provider(cfg, environ=_env_without_provider_overrides())))


@pytest.fixture(scope="session")
def live_cloud_llm():
    """The real `cloud` provider (Google Gemini). Skips unless llm.providers.cloud.api_key (or LLM_API_KEY) is set; it uses quota."""
    cfg = Cfg.load(overrides={"llm.provider": "cloud"})
    env = {k: v for k, v in os.environ.items() if k != "MAILASSISTANT_LLM_PROVIDER"}
    provider = resolve_provider(cfg, environ=env)
    if not provider.api_key:
        pytest.skip("no cloud API key: set llm.providers.cloud.api_key in config/settings.local.yaml (or LLM_API_KEY)")
    return _serving(OpenAICompatLLM.from_provider(provider))
