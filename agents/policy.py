from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Action = Literal["retrieve", "web_search", "finalize"]


@dataclass
class ResearchBudget:
    """Hard limits that prevent an LLM controller from looping indefinitely."""
    max_steps: int = 3
    max_retrieval_rounds: int = 3
    max_web_searches: int = 2
    steps: int = 0
    retrieval_rounds: int = 0
    web_searches: int = 0

    def can_run(self, action: Action) -> bool:
        if self.steps >= self.max_steps:
            return False
        if action == "retrieve":
            return self.retrieval_rounds < self.max_retrieval_rounds
        if action == "web_search":
            return self.web_searches < self.max_web_searches
        return True

    def record(self, action: Action) -> None:
        self.steps += 1
        if action == "retrieve":
            self.retrieval_rounds += 1
        elif action == "web_search":
            self.web_searches += 1

    @property
    def exhausted(self) -> bool:
        return self.steps >= self.max_steps or (
            self.retrieval_rounds >= self.max_retrieval_rounds
            and self.web_searches >= self.max_web_searches
        )
