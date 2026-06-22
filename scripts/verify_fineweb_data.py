#!/usr/bin/env python3
"""Verify cached Slowrun FineWeb tensors before spending GPU time."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_data import EXPECTED_HASHES, sha256_file  # noqa: E402


EXPECTED_CONTENT_HASHES = {
    "fineweb_val.pt": "bbea0a14183f3dbc7ed78ebe5debeb322eef1cb6aa3696d036c4dd176f27dd01",
    "fineweb_train.pt": "81a8c9ae584e8967534334d4a579072e3bee8e0cbb3a717aab7702ff900536b5",
}


def stable_content_hash(path: Path) -> str:
    import hashlib
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    h = hashlib.sha256()
    for key in ("tokens", "doc_starts"):
        arr = data[key].contiguous().numpy()
        h.update(key.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    for key in ("bos_id", "seq_shuffle_seed", "seq_size"):
        h.update(key.encode())
        h.update(str(int(data[key])).encode())
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir",
        nargs="?",
        default="fineweb_data",
        help="Directory containing fineweb_train.pt and fineweb_val.pt",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    ok = True
    for filename, expected in EXPECTED_HASHES.items():
        path = data_dir / filename
        if not path.is_file():
            print(f"missing: {path}", file=sys.stderr)
            ok = False
            continue
        actual = sha256_file(str(path))
        if actual != expected:
            content_expected = EXPECTED_CONTENT_HASHES.get(filename)
            content_actual = stable_content_hash(path)
            if content_actual == content_expected:
                print(
                    f"file hash differs but tensor content is ok: {path}\n"
                    f"  file expected:    {expected}\n"
                    f"  file actual:      {actual}\n"
                    f"  content expected: {content_expected}\n"
                    f"  content actual:   {content_actual}"
                )
            else:
                print(
                    f"hash mismatch: {path}\n"
                    f"  file expected:    {expected}\n"
                    f"  file actual:      {actual}\n"
                    f"  content expected: {content_expected}\n"
                    f"  content actual:   {content_actual}",
                    file=sys.stderr,
                )
                ok = False
        else:
            print(f"hash ok: {path} {actual}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
