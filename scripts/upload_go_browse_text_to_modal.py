#!/usr/bin/env python3
"""Upload text Go-Browse artifacts from scratch to a Modal volume."""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath

import modal


DEFAULT_SOURCES = (
    (
        Path("/scratch/2026_04/shang/go-browse-wa-raw"),
        PurePosixPath("/2026_04/shang/go-browse-wa-raw"),
    ),
    (
        Path("/scratch/current/shang/go-browse-wa-raw"),
        PurePosixPath("/current/shang/go-browse-wa-raw"),
    ),
)

TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".gitattributes",
    ".gitignore",
    ".ini",
    ".json",
    ".jsonl",
    ".log",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}

IMAGE_SUFFIXES = {
    ".bmp",
    ".gif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".png",
    ".svg",
    ".tif",
    ".tiff",
    ".webp",
}

SKIP_DIRS = {".cache", ".git", ".venv", "__pycache__", "screenshots"}


def is_text_artifact(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return False
    return suffix in TEXT_SUFFIXES or path.name in TEXT_SUFFIXES


def iter_text_files(root: Path):
    stack = [root]
    while stack:
        current = stack.pop()
        for child in sorted(current.iterdir(), key=lambda p: p.name):
            if child.is_dir():
                if child.name not in SKIP_DIRS:
                    stack.append(child)
                continue
            if child.is_file() and is_text_artifact(child):
                yield child


def collect_uploads(sources):
    uploads = []
    skipped_missing = []
    for local_root, remote_root in sources:
        if not local_root.exists():
            skipped_missing.append(local_root)
            continue
        for path in iter_text_files(local_root):
            rel = path.relative_to(local_root)
            remote = remote_root / PurePosixPath(rel.as_posix())
            uploads.append((path, remote))
    return uploads, skipped_missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume", default="go-browse-wa-raw-text")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    uploads, skipped_missing = collect_uploads(DEFAULT_SOURCES)
    total_bytes = sum(path.stat().st_size for path, _ in uploads)

    print(f"volume={args.volume}")
    print(f"text_files={len(uploads)}")
    print(f"text_bytes={total_bytes}")
    if skipped_missing:
        print("missing_sources=" + ",".join(str(path) for path in skipped_missing))

    by_source = {str(local_root): [0, 0] for local_root, _ in DEFAULT_SOURCES}
    for path, _ in uploads:
        for local_root, _ in DEFAULT_SOURCES:
            try:
                path.relative_to(local_root)
            except ValueError:
                continue
            by_source[str(local_root)][0] += 1
            by_source[str(local_root)][1] += path.stat().st_size
            break

    for source, (count, byte_count) in by_source.items():
        print(f"source={source} files={count} bytes={byte_count}")

    if args.dry_run:
        for path, remote in uploads[:20]:
            print(f"sample_upload={path} -> {remote}")
        return

    volume = modal.Volume.from_name(args.volume, create_if_missing=True)
    with volume.batch_upload(force=args.force) as batch:
        for path, remote in uploads:
            batch.put_file(path, remote)

    print("upload_complete=true")


if __name__ == "__main__":
    main()
