#!/usr/bin/env python3
"""Scan GGUF headers and report raw tensor type ids per file.

Usage: python3 scan-gguf-types.py <dir>...

Walks each directory for *.gguf files, parses only the header (KVs + tensor
infos), and prints every raw type id with its tensor count. Ids not in
REGISTERED (keep in sync with ggml-type-enum.md and
crates/model-loader/src/formats.rs) are flagged MISSING. Header-only: large
files are never read past their tensor info section.
"""

import collections
import os
import struct
import sys

# Raw GGUF type ids registered in burn-vllm's formats.rs as of 2026-12-24
# (Q5_0, Q2_K and Q2_0 added by PR #162; F8_E4M3 added in this PR). Keep in
# sync with ggml-type-enum.md when formats land.
REGISTERED = {0, 1, 2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22,
              23, 29, 30, 39, 40, 42, 43}

KV_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def scan(path):
    """Return a Counter of raw type id -> tensor count, or None if not GGUF."""
    types = collections.Counter()
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return None
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            read_str(f)  # key
            t = struct.unpack("<I", f.read(4))[0]
            if t == 8:
                read_str(f)
            elif t == 9:
                et, alen = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    for _ in range(alen):
                        read_str(f)
                else:
                    f.read(alen * KV_SIZES.get(et, 8))
            else:
                f.read(KV_SIZES.get(t, 8))
        for _ in range(n_tensors):
            read_str(f)  # name
            nd = struct.unpack("<I", f.read(4))[0]
            f.read(8 * nd)  # dims
            tt, _off = struct.unpack("<IQ", f.read(12))
            types[tt] += 1
    return types


def main():
    roots = sys.argv[1:] or ["."]
    total = collections.Counter()
    n_files = 0
    for root in roots:
        for dirpath, _dirs, names in os.walk(root):
            for name in sorted(names):
                if not name.endswith(".gguf"):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    types = scan(path)
                except Exception as e:
                    print(f"ERR {path}: {e}", flush=True)
                    continue
                if types is None:
                    continue
                n_files += 1
                total.update(types)
                missing = {t: c for t, c in types.items() if t not in REGISTERED}
                if missing:
                    print(path, flush=True)
                    for t, c in sorted(missing.items()):
                        print(f"  type {t}: {c} tensors  <-- MISSING", flush=True)
    print(f"scanned {n_files} gguf files", flush=True)
    print("raw type id -> tensor count:", flush=True)
    for t, c in sorted(total.items()):
        mark = "  <-- MISSING" if t not in REGISTERED else ""
        print(f"  {t:3d}: {c:7d}{mark}", flush=True)


if __name__ == "__main__":
    main()
