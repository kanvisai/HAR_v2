#!/usr/bin/env python3
"""C3 entry point. One JSON document on stdout.

  cd object_detection
  ../har/.venv/bin/python3 -m theft_filter.cli /path/chunk_003
  ../har/.venv/bin/python3 -m theft_filter.cli /path/chunk_003 --har-json /tmp/har_v3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from theft_filter.run import run_chunk  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Theft-candidate filter (HOI-DETR + HAR v3) for one Kanvis chunk"
    )
    parser.add_argument(
        "chunk_dir",
        type=Path,
        help="Chunk folder with frames/ and poses_full.npy",
    )
    parser.add_argument("--next-chunk", type=Path, default=None, help="Following chunk folder")
    parser.add_argument(
        "--next-chunk-status",
        choices=("auto", "ready", "not_ready", "session_ended", "missing_on_disk", "invalid"),
        default="auto",
    )
    parser.add_argument("--har-json", type=Path, default=None, help="Existing HAR v3 JSON for this chunk")
    parser.add_argument(
        "--label-only",
        action="store_true",
        help="Ignore HOI scores and use a constant evidence (shadow only)",
    )
    parser.add_argument(
        "--json-detail",
        choices=("minimal", "standard", "full"),
        default=None,
        help="JSON size on stdout (default: THEFT_FILTER_JSON_DETAIL or minimal)",
    )
    parser.add_argument(
        "--lab-overlay",
        action="store_true",
        help="Attach lab overlay (for MinIO viewer; still compact unless --json-detail full)",
    )
    args = parser.parse_args(argv)
    status = None if args.next_chunk_status == "auto" and args.next_chunk is None else args.next_chunk_status
    if args.next_chunk is not None and args.next_chunk_status == "auto":
        status = "ready"
    result = run_chunk(
        args.chunk_dir,
        next_chunk_dir=args.next_chunk,
        next_status=status,
        har_json=args.har_json,
        label_only=args.label_only,
        lab_overlay=args.lab_overlay,
        json_detail=args.json_detail,
    )
    code = int(result.pop("exit_code", 0))
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
