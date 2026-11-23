"""Beam-search controller for Tree-of-Thought mode.

Level 1: `branching_factor` candidates. Critic prunes (score < 70 / hard reject) and keeps top `beam_width`.
Level 2: each kept candidate gets up to `branching_factor` refinements, so with the default tot.max_depth of 2 at most
branching_factor + beam_width * branching_factor = 9 candidates are ever generated. A larger tot.max_depth repeats the
refine step (levels 3, 4, ...), each adding up to beam_width * branching_factor more.
"""
from __future__ import annotations

import re

from ..deps import Deps
from ..llm import LLMError, ask
from ..schemas import CandidateDraft, CandidateList
from ..state import Candidate


def to_candidate(draft: CandidateDraft, branch_id: str, parent_id, level: int, generation: int) -> Candidate:
    return {
        "branch_id": branch_id, "parent_id": parent_id, "level": level, "generation": generation,
        "interpretation": draft.interpretation, "category": draft.category,
        "proposed_actions": [a.model_dump(exclude_none=True) for a in draft.proposed_actions],
        "evidence": list(draft.evidence), "score": None, "subscores": None,
        "hard_reject": False, "reject_reason": None,
    }


def branch_prefix(generation: int) -> str:
    return f"R{generation}-" if generation else ""


class BeamSearch:
    def __init__(self, deps: Deps):
        self.deps = deps

    def _ask(self, role: str, ctx: dict, temperature: float) -> list[CandidateDraft]:
        cfg = self.deps.cfg
        out = ask(self.deps.llm, role, self.deps.prompts("interpreter_tot"), ctx, CandidateList,
                  temperature=temperature, model=cfg.llm.interpreter.model)
        return out.candidates[: cfg.tot.branching_factor]

    def level1(self, ctx: dict, generation: int) -> list[Candidate]:
        drafts = self._ask("interpret_tot_l1", ctx, self.deps.cfg.llm.interpreter.temperature)
        p = branch_prefix(generation)
        return [to_candidate(d, f"{p}L1-B{i}", None, 1, generation) for i, d in enumerate(drafts, 1)]

    def level2(self, ctx: dict, parents: list[Candidate], generation: int, level: int = 2) -> list[Candidate]:
        """Refine the beam. `level` is the interpreter pass (2 by default; higher when tot.max_depth allows more rounds)."""
        cfg = self.deps.cfg
        p, out, failures = branch_prefix(generation), [], 0
        for parent in parents[: cfg.tot.beam_width]:
            b = re.sub(r"^(?:R\d+-)?L\d+-", "", parent["branch_id"])  # L1-B1 -> B1, L2-B1-C2 -> B1-C2 (unique per lineage)
            payload = {**ctx, "parent": {k: parent[k] for k in
                                         ("interpretation", "category", "proposed_actions", "evidence")}}
            try:
                drafts = self._ask("interpret_tot_l2", payload, cfg.llm.interpreter.temperature_l2)
            except LLMError:
                failures += 1
                continue
            out += [to_candidate(d, f"{p}L{level}-{b}-C{j}", parent["branch_id"], level, generation)
                    for j, d in enumerate(drafts, 1)]
        if parents and failures == len(parents[: cfg.tot.beam_width]):
            raise LLMError("all level-2 expansions failed")
        return out
