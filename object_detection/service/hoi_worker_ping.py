#!/usr/bin/env python3
"""Arranca el worker HOI-DETR una vez y reporta device / error (mismo entorno que gRPC)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

OD = Path(__file__).resolve().parents[1]
if str(OD) not in sys.path:
    sys.path.insert(0, str(OD))

from handobj.config import load_config  # noqa: E402
from handobj.judges import hoi_detr_judge  # noqa: E402


def main() -> int:
    for key in ("HOI_DETR_ROOT", "HOI_DETR_PYTHON", "HOI_DETR_CHECKPOINT", "HOI_DETR_DEVICE"):
        print(f"env {key}={os.environ.get(key, '')!r}")
    hoi_detr_judge.reset_infer_stats()
    from theft_filter.run import _hoi_config

    cfg = _hoi_config()
    hoi_cfg = dict((cfg.get("judges") or {}).get("hoi_detr") or {})
    print("paths:", hoi_detr_judge._path_status(hoi_cfg))  # noqa: SLF001
    print("available:", hoi_detr_judge.available(hoi_cfg))
    try:
        client = hoi_detr_judge._get_client(hoi_cfg)  # noqa: SLF001
        print("worker_ok device=", client.device, "ready_s=", round(client.ready_elapsed_s, 2))
        hoi_detr_judge.shutdown()
        return 0
    except Exception as exc:
        print("worker_fail:")
        print(exc)
        hoi_detr_judge.shutdown()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())