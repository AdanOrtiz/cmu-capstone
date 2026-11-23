"""Typed configuration loaded from config/settings.yaml."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Optional

import yaml

from . import settings_schema

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.environ.get("MAILASSISTANT_CONFIG_DIR", ROOT / "config"))


class ConfigError(ValueError):
    """settings.yaml (or an override) asks for something that cannot work; the message lists every problem as `path: problem`."""


SECRET_WORDS = ("api_key", "apikey", "secret", "token", "password")
LOCAL_OVERLAY = "settings.local.yaml"


def deep_merge(base: dict, extra: dict) -> dict:
    """`extra` wins; nested dicts are merged key by key (so an overlay can set just `llm.providers.cloud.api_key`)."""
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def redact(node: Any) -> Any:
    """Copy of a settings tree with every secret value masked (used wherever the configuration is shown or logged)."""
    if isinstance(node, dict):
        return {k: (("(set)" if v else "(not set)") if any(w in k.lower() for w in SECRET_WORDS) and not isinstance(v, (dict, list))
                    else redact(v)) for k, v in node.items()}
    if isinstance(node, list):
        return [redact(v) for v in node]
    return node


class Cfg:
    """Read-only attribute view over nested dicts (``cfg.tot.beam_width``)."""

    def __init__(self, data: dict):
        object.__setattr__(self, "_d", data)

    def __getattr__(self, key: str) -> Any:
        try:
            value = self._d[key]
        except KeyError:
            raise AttributeError(key) from None
        return Cfg(value) if isinstance(value, dict) else value

    def __setattr__(self, key, value):
        raise AttributeError("Cfg is read-only; use Cfg.load(overrides=...)")

    def to_dict(self) -> dict:
        return copy.deepcopy(self._d)

    def redacted(self) -> dict:
        """`to_dict()` with API keys and other secrets masked; the only form that may be sent to a browser or a log."""
        return redact(self._d)

    @classmethod
    def load(cls, path: Optional[Path] = None, overrides: Optional[dict] = None) -> "Cfg":
        path = Path(path) if path else CONFIG_DIR / "settings.yaml"
        data = yaml.safe_load(path.read_text())
        overlay = path.with_name(LOCAL_OVERLAY)  # optional, git-ignored: put machine-specific values such as the API key here
        if overlay.is_file() and not os.environ.get("MAILASSISTANT_NO_LOCAL_CONFIG"):
            data = deep_merge(data, yaml.safe_load(overlay.read_text()) or {})
        for dotted, value in (overrides or {}).items():
            node = data
            *parents, leaf = dotted.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = value
        if not isinstance(data, dict):
            raise ConfigError(f"{path}: the settings file must contain a mapping of sections")
        problems = settings_schema.check(data)
        if problems:
            raise ConfigError(f"invalid settings in {path}" + (f" (merged with {overlay.name})" if overlay.is_file() and not os.environ.get("MAILASSISTANT_NO_LOCAL_CONFIG") else "")
                              + ":\n  - " + "\n  - ".join(problems))
        return cls(data)


def _server(cfg: "Cfg") -> dict:
    return cfg.to_dict().get("server") or {}


def api_key(cfg: "Cfg", environ: Optional[dict] = None) -> str:
    """The key the API and pages require (empty = open). MAILASSISTANT_API_KEY wins over `server.api_key` in settings.yaml."""
    env = os.environ if environ is None else environ
    return (env.get("MAILASSISTANT_API_KEY") or _server(cfg).get("api_key") or "").strip()


def public_url(cfg: "Cfg", environ: Optional[dict] = None) -> str:
    """Base URL used for links in care-team emails: MAILASSISTANT_PUBLIC_URL, else `server.public_url`, else empty."""
    env = os.environ if environ is None else environ
    return (env.get("MAILASSISTANT_PUBLIC_URL") or _server(cfg).get("public_url") or "").strip().rstrip("/")


def load_prompt(name: str) -> str:
    return (CONFIG_DIR / "prompts" / f"{name}.md").read_text()


def data_dir() -> Path:
    d = Path(os.environ.get("MAILASSISTANT_DATA_DIR", ROOT / "data"))
    d.mkdir(parents=True, exist_ok=True)
    return d
