#!/usr/bin/env python
"""Pre-download the SANA-WM weights so the first inference run is not a download.

The inference CLIs resolve ``hf://`` URIs lazily on first use, which means the
first run of a freshly rented box spends 20-40 minutes pulling ~75-100 GB before
a single frame is generated. Running this once up front makes that cost explicit
and restartable, and lets ``--offline`` runs work afterwards.

Usage:
    python deploy/vastai/prefetch_weights.py --pipeline streaming
    python deploy/vastai/prefetch_weights.py --pipeline bidirectional
    python deploy/vastai/prefetch_weights.py --pipeline both
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Repo -> (allow_patterns, download size in decimal GB). Sizes are summed from
# the actual HF repo listings, not the docs table, and are only used for logging.
# Note the two pipelines are the same size to within a gigabyte: streaming's
# 31.9 GB sana_dit/model.pt offsets its smaller text encoder and VAE.
BIDIRECTIONAL = [
    ("Efficient-Large-Model/SANA-WM_bidirectional", None, 102),
    # This repo ships the 2B weights twice (a single-file .safetensors and a
    # 2-shard copy); we fetch both rather than guess which the loader resolves.
    ("Efficient-Large-Model/gemma-2-2b-it", None, 11),
]
STREAMING = [
    ("Efficient-Large-Model/SANA-WM_streaming", None, 102),
    ("Efficient-Large-Model/gemma-2-2b-it", None, 11),
]
PIPELINES = {
    "streaming": STREAMING,
    "bidirectional": BIDIRECTIONAL,
    "both": STREAMING + [r for r in BIDIRECTIONAL if r[0] not in {s[0] for s in STREAMING}],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", choices=sorted(PIPELINES), default="streaming")
    parser.add_argument("--max-workers", type=int, default=8, help="Parallel file downloads per repo.")
    parser.add_argument("--retries", type=int, default=3, help="Retries per repo on transient network failures.")
    args = parser.parse_args()

    # hf_transfer gives a large speedup on the fat pipes vast.ai machines have.
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub is not installed; activate the sana env first.", file=sys.stderr)
        return 1

    repos = PIPELINES[args.pipeline]
    total_gb = sum(size for _, _, size in repos)
    print(f"[prefetch] pipeline={args.pipeline}  repos={len(repos)}  ~{total_gb} GB  cache={os.environ.get('HF_HOME', '~/.cache/huggingface')}")

    failed = []
    for repo_id, allow_patterns, size_gb in repos:
        for attempt in range(1, args.retries + 1):
            started = time.time()
            try:
                print(f"[prefetch] {repo_id} (~{size_gb} GB), attempt {attempt}/{args.retries}")
                snapshot_download(
                    repo_id=repo_id,
                    allow_patterns=allow_patterns,
                    max_workers=args.max_workers,
                )
                print(f"[prefetch] {repo_id} done in {(time.time() - started) / 60:.1f} min")
                break
            except Exception as exc:  # noqa: BLE001 - report and retry any hub/network error
                print(f"[prefetch] {repo_id} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                if attempt == args.retries:
                    failed.append(repo_id)
                else:
                    time.sleep(5 * attempt)

    if failed:
        print(f"[prefetch] FAILED: {', '.join(failed)}", file=sys.stderr)
        print("[prefetch] re-run this script to resume; snapshot_download skips completed files.", file=sys.stderr)
        return 1

    print("[prefetch] all weights cached.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
