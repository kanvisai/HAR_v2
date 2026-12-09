"""Start the Kanvis hand service.

  cd object_detection
  python3 -m service
"""
from __future__ import annotations

import os

from service.server import serve, store_from_env


def main() -> None:
    port = int(os.environ.get("KANVIS_HAND_PORT", "50051"))
    host = os.environ.get("KANVIS_HAND_HOST", "0.0.0.0")
    serve(store_from_env(), host=host, port=port)


if __name__ == "__main__":
    main()
