"""Start the Kanvis hand service.

  cd object_detection
  python3 -m service
"""
from __future__ import annotations

import os
import sys

from service.hoi_warmup import should_warmup, warmup_hoi_worker
from service.server import serve, store_from_env


def main() -> None:
    if should_warmup():
        try:
            out = warmup_hoi_worker()
            if out.get("warmed"):
                sys.stderr.write(
                    f"kanvis-harhoi hoi warmup device={out.get('device')} "
                    f"ready_s={out.get('worker_ready_s')}\n"
                )
            else:
                sys.stderr.write(f"kanvis-harhoi hoi warmup skipped: {out}\n")
        except Exception as exc:
            sys.stderr.write(f"kanvis-harhoi hoi warmup failed: {exc}\n")
    port = int(os.environ.get("KANVIS_HAND_PORT", "50051"))
    host = os.environ.get("KANVIS_HAND_HOST", "0.0.0.0")
    serve(store_from_env(), host=host, port=port)


if __name__ == "__main__":
    main()
