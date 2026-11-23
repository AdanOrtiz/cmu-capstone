"""Dependency container passed to every agent (no globals)."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Optional

from .config import Cfg, data_dir, load_prompt
from .llm import LLM, create_llm
from .mcp.calendar_tools import InMemoryCalendar, PersistentCalendar
from .mcp.case_history import CaseHistoryBackend
from .mcp.client import MCPClient
from .mcp.email_tools import InMemoryEmail, PersistentEmail
from .memory.chroma_store import ChromaStore, create_embedder
from .memory.db import AppDB
from .memory.profile import ProfileStore
from .coordination import Coordinator
from .memory.session import SessionMemory
from .telemetry import Telemetry
from .voice.io import VoiceIO, create_voice


@dataclass
class Deps:
    cfg: Cfg
    llm: LLM
    db: AppDB
    chroma: ChromaStore
    mcp: MCPClient
    voice: VoiceIO
    profiles: ProfileStore
    session: SessionMemory
    telemetry: Telemetry
    images_dir: Path
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.perf_counter  # monotonic seconds; injectable so tests can fake elapsed time
    today: Callable[[], date] = date.today
    wall_clock: Callable[[], float] = time.time  # seconds since the epoch, for schedules that survive a restart (retry times)
    care_team_fallback: list = field(default_factory=list)
    coordinator: Coordinator = field(default_factory=Coordinator)
    prompts: Callable[[str], str] = load_prompt

    def clock_time(self) -> float:
        return self.wall_clock()


def build_deps(cfg: Optional[Cfg] = None, *, persistent: bool = False, **overrides) -> Deps:
    """Wire production-ish defaults; tests override llm/mcp/chroma/etc. via keyword arguments."""
    cfg = cfg or Cfg.load()
    root = data_dir() if persistent else None
    llm = overrides.pop("llm", None) or create_llm(cfg)
    db = overrides.pop("db", None) or AppDB(root / "app.sqlite" if root else ":memory:")
    chroma = overrides.pop("chroma", None) or ChromaStore(str(root / "chroma") if root else None, create_embedder(cfg))
    calendar, email = (PersistentCalendar(db), PersistentEmail(db)) if persistent else (InMemoryCalendar(), InMemoryEmail())
    mcp = overrides.pop("mcp", None) or MCPClient(
        {"calendar": calendar, "email": email, "case_history": CaseHistoryBackend(db)})
    images_dir = Path(overrides.pop("images_dir", None) or (root / "images" if root else Path("/tmp/mailassistant_images")))
    images_dir.mkdir(parents=True, exist_ok=True)
    prompts = overrides.pop("prompts", None) or load_prompt
    capture = os.environ.get("MAILASSISTANT_OPS_CAPTURE", "").lower() in {"1", "true", "yes"} or bool(cfg.ops.capture_payloads)
    deps = Deps(
        cfg=cfg, llm=llm, db=db, chroma=chroma, mcp=mcp,
        voice=overrides.pop("voice", None) or create_voice(),
        profiles=ProfileStore(db),
        session=SessionMemory(db, llm, prompts("supervisor"), cfg.session.summarize_after_turns,
                              cfg.llm.supervisor.model),
        telemetry=Telemetry(db, capture_payloads=capture, retention_days=cfg.ops.retention_days),
        images_dir=images_dir,
        care_team_fallback=[e.strip() for e in os.environ.get("CARE_TEAM_EMAILS", "").split(",") if e.strip()],
        prompts=prompts,
    )
    for k, v in overrides.items():
        setattr(deps, k, v)
    return deps
