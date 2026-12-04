"""ROI texture hints only — never asserts holding (avoids pocket/fabric FPs)."""
from __future__ import annotations

import cv2

from handobj.judges.base import JudgeResult


def run_heuristic(
    bgr: np.ndarray,
    hand_roi: tuple[int, int, int, int],
    *,
    cfg: dict,
) -> JudgeResult:
    x0, y0, x1, y1 = hand_roi
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return JudgeResult("heuristic", "unknown", 0.0)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edge_ratio = float(edges.mean()) / 255.0
    thr = float(cfg.get("holding_edge_thresh", 0.08))
    # High texture (pocket, cloth) -> unknown, not holding
    if edge_ratio >= thr:
        return JudgeResult(
            "heuristic",
            "unknown",
            edge_ratio,
            extra={"edge_ratio": round(edge_ratio, 4), "note": "high_texture_not_object"},
        )
    return JudgeResult(
        "heuristic",
        "empty",
        min(0.99, 1.0 - edge_ratio / max(thr, 1e-6)),
        extra={"edge_ratio": round(edge_ratio, 4)},
    )