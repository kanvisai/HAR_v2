"""Pre-load HOI-DETR worker so the first gRPC theft-filter call skips ~15s model load."""
from __future__ import annotations

import os
import sys


def should_warmup() -> bool:
    return os.environ.get("KANVIS_SKIP_HOI_WARMUP", "0").strip().lower() not in {
        "1",
        "true",
        "yes",
    }


def warmup_hoi_worker() -> dict:
    from handobj.judges import hoi_detr_judge
    from theft_filter.run import _hoi_config

    hoi_cfg = dict((_hoi_config().get("judges") or {}).get("hoi_detr") or {})
    return hoi_detr_judge.warmup_worker(hoi_cfg)


def main() -> int:
    if not should_warmup():
        print("skip KANVIS_SKIP_HOI_WARMUP=1", file=sys.stderr)
        return 0
    out = warmup_hoi_worker()
    if out.get("warmed"):
        print(
            f"hoi warmup ok device={out.get('device')} "
            f"ready_s={out.get('worker_ready_s_at_process_start')} "
            f"infer_warmup_n={out.get('infer_warmup_n')} infer_warmup_s={out.get('infer_warmup_s')}",
            file=sys.stderr,
        )
        return 0
    print(f"hoi warmup skipped: {out}", file=sys.stderr)
    return 1 if out.get("reason") == "not_installed" else 0


if __name__ == "__main__":
    raise SystemExit(main())