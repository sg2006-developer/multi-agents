from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from ..schemas import AgentName

In = TypeVar("In")
Out = TypeVar("Out")


class Agent(ABC, Generic[In, Out]):
    """An autonomous unit with one job and a typed input/output contract."""

    name: AgentName

    @abstractmethod
    def run(self, inp: In) -> Out: ...
