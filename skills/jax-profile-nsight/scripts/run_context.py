#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record named profiling settings in a workload; compare saved snapshots.

Call record_context(...) inside the target, after wrapper configuration and before
importing JAX. The standalone snapshot command records only its launcher process.
No settings are changed. Environment snapshots do not certify runtime API settings,
later mutations, numerical equivalence, or executable identity.
"""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys


SETTING_CATEGORIES = {
    "CUDA_VISIBLE_DEVICES": "device_visibility",
    "XLA_FLAGS": "compiler",
    "JAX_ENABLE_X64": "precision",
    "JAX_DEFAULT_MATMUL_PRECISION": "precision",
    "JAX_ENABLE_PGLE": "compiler",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "allocation",
    "XLA_PYTHON_CLIENT_MEM_FRACTION": "allocation",
    "JAX_LOG_COMPILES": "diagnostic",
    "JAX_TRACEBACK_IN_LOCATIONS_LIMIT": "diagnostic",
}
LIMITATION = (
    "These are named environment settings at the snapshot point. Runtime API "
    "configuration, later mutations, arguments, and executable identity need "
    "their own evidence. Declared changes remain configuration differences."
)


def _is_int(value):
    """True for an int that is not a bool (bool subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _validate(snapshot):
    if (
        not isinstance(snapshot, dict)
        or not _is_int(snapshot.get("schema_version"))
        or snapshot["schema_version"] != 1
    ):
        raise ValueError("snapshot must be an object with schema_version 1")
    for key in ("run_id", "role"):
        _text(snapshot.get(key), key)
    if snapshot.get("scope") not in ("launcher", "workload"):
        raise ValueError("scope must be launcher or workload")
    if not isinstance(snapshot.get("jax_already_imported"), bool):
        raise ValueError("jax_already_imported must be boolean")
    settings = snapshot.get("environment")
    if not isinstance(settings, dict) or set(settings) != set(SETTING_CATEGORIES):
        raise ValueError(
            "environment must contain exactly the documented named settings, including unset values"
        )
    if any(
        value is not None and not isinstance(value, str) for value in settings.values()
    ):
        raise ValueError("environment values must be strings or null for unset")
    sources = snapshot.get("sources")
    if not isinstance(sources, list):
        raise ValueError("sources must be a list")
    paths = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("each source must contain a path and SHA256")
        path = _text(source.get("path"), "source path")
        digest = source.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(
                "source SHA256 must be 64 lowercase hexadecimal characters"
            )
        if path in paths:
            raise ValueError("duplicate source path")
        paths.add(path)
    return snapshot


def _write_json(output, value):
    path = Path(output)
    # Refuse accidental replacement of the baseline or any previous evidence.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def record_context(output, *, run_id, role, source_paths=(), scope="workload"):
    """Save and return this process's settings, preferably before importing JAX.

    Call this after all wrapper environment changes. source_paths hashes only
    explicitly supplied files. output must be a new file in an existing directory.
    A launcher can set scope='launcher'; it cannot establish child settings.
    """
    sources = []
    for source in source_paths:
        path = Path(source).resolve(strict=True)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        sources.append({"path": str(path), "sha256": digest.hexdigest()})
    snapshot = {
        "schema_version": 1,
        "run_id": run_id,
        "role": role,
        "scope": scope,
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pid": os.getpid(),
        "cwd": str(Path.cwd()),
        "jax_already_imported": "jax" in sys.modules,
        "environment": {key: os.environ.get(key) for key in SETTING_CATEGORIES},
        "sources": sources,
    }
    _validate(snapshot)
    _write_json(output, snapshot)
    return snapshot


def load_context(path):
    with Path(path).open(encoding="utf-8") as stream:
        return _validate(json.load(stream))


def compare_contexts(baseline, diagnostic, *, declared_changes=None):
    """Compare named settings; declarations disclose differences, not equivalence."""
    _validate(baseline)
    _validate(diagnostic)
    declarations = {} if declared_changes is None else dict(declared_changes)
    for key, reason in declarations.items():
        if key not in SETTING_CATEGORIES:
            raise ValueError(f"unknown setting in declaration: {key}")
        _text(reason, "change reason")
    differences = []
    for key, category in SETTING_CATEGORIES.items():
        before, after = baseline["environment"][key], diagnostic["environment"][key]
        if before != after:
            difference = {
                "setting": key,
                "category": category,
                "baseline": before,
                "diagnostic": after,
                "declared": key in declarations,
                "reason": declarations.get(key),
            }
            if key == "XLA_FLAGS":
                try:
                    old_tokens = shlex.split(before or "")
                    new_tokens = shlex.split(after or "")
                    difference["token_changes"] = {
                        "removed": [
                            token for token in old_tokens if token not in new_tokens
                        ],
                        "added": [
                            token for token in new_tokens if token not in old_tokens
                        ],
                        "limitation": "Shell-like token differences only; no compiler-flag equivalence is inferred.",
                    }
                except ValueError:
                    difference["token_changes"] = {
                        "warning": "Cannot split quoting; compare the original setting strings."
                    }
            differences.append(difference)
    warnings = []
    scope_sufficient = all(
        item["scope"] == "workload" for item in (baseline, diagnostic)
    )
    if not scope_sufficient:
        warnings.append(
            "A launcher snapshot cannot establish the workload's settings after wrapper changes."
        )
    pre_jax = not any(item["jax_already_imported"] for item in (baseline, diagnostic))
    if not pre_jax:
        warnings.append(
            "JAX was already imported at a snapshot; environment settings may have been consumed earlier."
        )
    unexplained = [item["setting"] for item in differences if not item["declared"]]
    status = (
        "unexplained_changes"
        if unexplained
        else "declared_changes"
        if differences
        else "matching_settings"
    )
    if not scope_sufficient or not pre_jax:
        status = "insufficient_context"
    return {
        "schema_version": 1,
        "baseline_run_id": baseline["run_id"],
        "diagnostic_run_id": diagnostic["run_id"],
        "status": status,
        "settings_match": not differences,
        "workload_scope_confirmed": scope_sufficient,
        "recorded_before_jax_import": pre_jax,
        "differences": differences,
        "unexplained_settings": unexplained,
        "unused_declarations": sorted(
            set(declarations) - {item["setting"] for item in differences}
        ),
        "warnings": warnings,
        "limitation": LIMITATION,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    snapshot = commands.add_parser(
        "snapshot", help="record this helper/launcher process only"
    )
    snapshot.add_argument(
        "--output", required=True, help="new JSON file; parent directory must exist"
    )
    snapshot.add_argument("--run-id", required=True)
    snapshot.add_argument("--role", required=True)
    snapshot.add_argument(
        "--source",
        action="append",
        default=[],
        help="explicit source file to hash; repeatable",
    )
    compare = commands.add_parser(
        "compare",
        help="compare workload-side records; return 1 for unexplained changes or insufficient context",
    )
    compare.add_argument("baseline")
    compare.add_argument("diagnostic")
    compare.add_argument(
        "--allow-change",
        action="append",
        default=[],
        metavar="SETTING=REASON",
        help="disclose an intentional difference; does not certify equivalence",
    )
    compare.add_argument("--output", help="also retain comparison in a new JSON file")
    args = parser.parse_args(argv)
    try:
        if args.action == "snapshot":
            result = record_context(
                args.output,
                run_id=args.run_id,
                role=args.role,
                source_paths=args.source,
                scope="launcher",
            )
            code = 0
        else:
            declared = {}
            for declaration in args.allow_change:
                key, separator, reason = declaration.partition("=")
                if not separator or key in declared:
                    raise ValueError(
                        "--allow-change requires unique SETTING=REASON entries"
                    )
                declared[key] = reason
            result = compare_contexts(
                load_context(args.baseline),
                load_context(args.diagnostic),
                declared_changes=declared,
            )
            if args.output:
                _write_json(args.output, result)
            code = (
                0
                if result["status"] in ("matching_settings", "declared_changes")
                else 1
            )
        print(json.dumps(result, indent=2, allow_nan=False))
        return code
    except (OSError, ValueError, TypeError, UnicodeError) as exc:
        print(f"run_context: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
