#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record and compare final bytes, modes and inventory of explicitly selected paths.

This is evidence of final-state equality, not a sandbox or a record of transient
writes. Symlinks are recorded as links; their targets are outside the scope unless
selected separately. Output parent directories must already exist.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys


def _is_int(value):
    """True for an int that is not a bool (bool subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


class Failure(ValueError):
    """The scope, snapshot or destination cannot be used safely."""


LIMITATIONS = [
    "Final-state comparison only; transient writes and writes outside the selected paths are not observed.",
    "Symlinks are recorded without following their targets; select target paths separately when required.",
    "This helper records evidence; host permissions or a sandbox must enforce write restrictions.",
]


def absolute(path):
    return Path(os.path.abspath(Path(path).expanduser()))


def selected_path(path):
    """Resolve parent aliases while preserving the selected object's link identity."""
    path = absolute(path)
    return path.parent.resolve(strict=True) / path.name


def inside(path, directory):
    return path == directory or directory in path.parents


def roots_for(paths):
    roots = [selected_path(path) for path in paths]
    for i, root in enumerate(roots):
        if not root.exists() and not root.is_symlink():
            raise Failure(f"Selected path does not exist: {root}")
        for other in roots[:i]:
            if inside(root, other) or inside(other, root):
                raise Failure(f"Select distinct, nonoverlapping paths: {root}, {other}")
    return roots


def destination(path, roots):
    original = absolute(path)
    parent = original.parent.resolve(strict=True)
    if not parent.is_dir():
        raise Failure("Output parent must be an existing directory")
    resolved = parent / original.name
    spellings = [selected_path(prefix) for prefix in (original, *original.parents)]
    for root in roots:
        # Check the spelling as well as its actual parent to reject paths routed
        # through a symlink under a protected directory.
        if inside(resolved, root) or any(inside(prefix, root) for prefix in spellings):
            raise Failure(f"Output must be outside selected paths: {root}")
    if resolved.exists() or resolved.is_symlink():
        raise Failure(f"Use a new output file: {resolved}")
    return resolved


def unchanged_identity(before, after):
    return (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    ) == (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )


def entry(path, before):
    permissions = stat.S_IMODE(before.st_mode)
    if stat.S_ISLNK(before.st_mode):
        value = {"type": "symlink", "mode": permissions, "target": os.readlink(path)}
    elif stat.S_ISDIR(before.st_mode):
        value = {"type": "directory", "mode": permissions}
    elif stat.S_ISREG(before.st_mode):
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode) or not unchanged_identity(
                before, opened
            ):
                raise Failure(f"Selected file changed while opening: {path}")
            digest = hashlib.sha256()
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if not unchanged_identity(opened, os.fstat(descriptor)):
                raise Failure(f"Selected file changed while reading: {path}")
            value = {
                "type": "file",
                "mode": permissions,
                "size": before.st_size,
                "sha256": digest.hexdigest(),
            }
        finally:
            os.close(descriptor)
    else:
        raise Failure(
            f"Only regular files, directories and symlinks are supported: {path}"
        )
    return value


def inventory(root, *, allow_missing=False):
    result = {}

    def visit(path, relative):
        try:
            before = path.lstat()
        except FileNotFoundError:
            if allow_missing and relative == ".":
                return
            raise Failure(f"Selected path disappeared while scanning: {path}")
        value = entry(path, before)
        result[relative] = value
        if value["type"] == "directory":
            for child in sorted(path.iterdir(), key=lambda item: item.name):
                name = child.name if relative == "." else relative + "/" + child.name
                visit(child, name)
        if not unchanged_identity(before, path.lstat()):
            raise Failure(f"Selected path changed while scanning: {path}")

    visit(root, ".")
    return result


def write_new(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def read_snapshot(path):
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != 1
        or value.get("kind") != "workspace_guard_snapshot"
        or not isinstance(value.get("roots"), list)
        or not value["roots"]
    ):
        raise Failure("Expected a nonempty version-1 workspace_guard_snapshot")
    roots = []
    for root in value["roots"]:
        if not isinstance(root, dict) or set(root) != {"path", "entries"}:
            raise Failure("Invalid root record")
        if not isinstance(root["path"], str) or not Path(root["path"]).is_absolute():
            raise Failure("Snapshot root must be an absolute path")
        root_path = Path(root["path"])
        if str(absolute(root_path)) != str(root_path):
            raise Failure("Snapshot root must be normalized")
        if any(inside(root_path, other) or inside(other, root_path) for other in roots):
            raise Failure("Snapshot roots overlap")
        roots.append(root_path)
        entries = root["entries"]
        if not isinstance(entries, dict) or "." not in entries:
            raise Failure("Snapshot root inventory is missing")
        for relative, item in entries.items():
            if (
                not isinstance(relative, str)
                or not relative
                or (
                    relative != "."
                    and (
                        PurePosixPath(relative).is_absolute()
                        or any(part in {"", ".", ".."} for part in relative.split("/"))
                    )
                )
            ):
                raise Failure("Invalid relative inventory path")
            if (
                not isinstance(item, dict)
                or item.get("type") not in {"file", "directory", "symlink"}
                or not _is_int(item.get("mode"))
                or not 0 <= item["mode"] <= 0o7777
            ):
                raise Failure("Invalid inventory type or mode")
            expected = {"type", "mode"}
            if item["type"] == "file":
                expected |= {"size", "sha256"}
                digest = item.get("sha256")
                if (
                    not _is_int(item.get("size"))
                    or item["size"] < 0
                    or not isinstance(digest, str)
                    or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)
                ):
                    raise Failure("Invalid file fingerprint")
            elif item["type"] == "symlink":
                expected.add("target")
                if not isinstance(item.get("target"), str):
                    raise Failure("Invalid symlink target")
            if set(item) != expected:
                raise Failure("Unexpected inventory fields")
            if relative != ".":
                parent = PurePosixPath(relative).parent.as_posix()
                if entries.get(parent, {}).get("type") != "directory":
                    raise Failure("Inventory entry has no directory parent")
    return value, hashlib.sha256(raw).hexdigest()


def record(paths, output):
    roots = roots_for(paths)
    target = destination(output, roots)
    snapshot = {
        "schema_version": 1,
        "kind": "workspace_guard_snapshot",
        "roots": [{"path": str(root), "entries": inventory(root)} for root in roots],
        "limitations": LIMITATIONS,
    }
    write_new(target, snapshot)
    return {
        "status": "recorded",
        "snapshot": str(target),
        "protected_roots": len(roots),
        "entries": sum(len(root["entries"]) for root in snapshot["roots"]),
    }


def verify(snapshot_path, output):
    snapshot, digest = read_snapshot(snapshot_path)
    roots = [Path(root["path"]) for root in snapshot["roots"]]
    target = destination(output, roots)
    if target == Path(snapshot_path).resolve():
        raise Failure("Verification output must be a new file")
    changes = []
    for root in snapshot["roots"]:
        current = inventory(Path(root["path"]), allow_missing=True)
        previous = root["entries"]
        for relative in sorted(set(previous) | set(current)):
            before, after = previous.get(relative), current.get(relative)
            if before == after:
                continue
            change = {
                "root": root["path"],
                "path": relative,
                "change": "added"
                if before is None
                else "deleted"
                if after is None
                else "modified",
            }
            if before is not None and after is not None:
                change["fields"] = sorted(
                    key
                    for key in set(before) | set(after)
                    if before.get(key) != after.get(key)
                )
            changes.append(change)
    result = {
        "schema_version": 1,
        "kind": "workspace_guard_verification",
        "status": "passed" if not changes else "changed",
        "unchanged": not changes,
        "snapshot": {"path": str(Path(snapshot_path).resolve()), "sha256": digest},
        "protected_roots": len(roots),
        "changes": changes,
        "limitations": LIMITATIONS,
    }
    write_new(target, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    child = commands.add_parser(
        "record", help="Record explicitly selected source/configuration paths"
    )
    child.add_argument("--path", action="append", required=True)
    child.add_argument("--output", required=True)
    child = commands.add_parser(
        "verify", help="Compare final state with a recorded snapshot"
    )
    child.add_argument("--snapshot", required=True)
    child.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        result = (
            record(args.path, args.output)
            if args.action == "record"
            else verify(args.snapshot, args.output)
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 1 if result.get("unchanged") is False else 0
    except (Failure, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
