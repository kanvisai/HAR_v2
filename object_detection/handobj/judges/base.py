from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class JudgeResult:
    judge: str
    label: str  # holding | empty | unknown
    score: float
    obj_bbox_xyxy: tuple[int, int, int, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)