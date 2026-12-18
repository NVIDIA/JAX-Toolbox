#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Query a structured HLO source index without loading JAX or protobuf."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys


SOURCE_FIELDS = (
    "op_type",
    "op_name",
    "source_file",
    "source_line",
    "source_end_line",
    "source_column",
    "source_end_column",
    "stack_frame_id",
)
MAX_STACK_FRAMES = 16
ATTRIBUTE_VIEW_LIMITS = {
    "string_characters": 1024,
    "container_items": 24,
    "depth": 8,
    "total_characters": 4096,
    "nodes": 128,
}


def _is_int(value):
    """True for an int that is not a bool (bool subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


class Failure(Exception):
    """Invalid input or an unsupported source-index structure."""


def read_index(path):
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    try:
        index = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise Failure(f"Cannot read source-index JSON: {exc}") from exc
    if (
        not isinstance(index, dict)
        or index.get("schema_version") != 1
        or index.get("kind") != "hlo_source_index"
        or not isinstance(index.get("modules"), list)
        or not isinstance(index.get("provenance"), dict)
    ):
        raise Failure("Expected a version-1 hlo_source_index from hlo_sources.py index")
    for module in index["modules"]:
        if (
            not isinstance(module, dict)
            or not isinstance(module.get("name"), str)
            or not isinstance(module.get("computations"), list)
        ):
            raise Failure("Invalid source index: module name/computations are required")
        seen = set()
        for computation in module["computations"]:
            if (
                not isinstance(computation, dict)
                or not _is_int(computation.get("id"))
                or not isinstance(computation.get("name"), str)
                or not isinstance(computation.get("instructions"), list)
                or computation["id"] in seen
            ):
                raise Failure(
                    "Invalid source index: computation IDs must be unique within a module"
                )
            seen.add(computation["id"])
            instruction_ids = set()
            for instruction in computation["instructions"]:
                if (
                    not isinstance(instruction, dict)
                    or not _is_int(instruction.get("id"))
                    or instruction["id"] in instruction_ids
                    or not isinstance(instruction.get("name"), str)
                    or not isinstance(instruction.get("opcode"), str)
                    or not isinstance(instruction.get("metadata"), dict)
                    or not isinstance(instruction.get("called_computation_ids"), list)
                    or any(
                        not _is_int(item)
                        for item in instruction["called_computation_ids"]
                    )
                ):
                    raise Failure(
                        "Invalid source index: malformed or duplicate scoped instruction"
                    )
                instruction_ids.add(instruction["id"])
                if any(
                    key in instruction and not isinstance(instruction[key], dict)
                    for key in (
                        "attributes",
                        "attribute_defaults",
                        "omitted_attributes",
                    )
                ):
                    raise Failure(
                        "Invalid source index: instruction attribute records must be JSON objects"
                    )
    return index, {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "provenance": index["provenance"],
    }


def bounded_attributes(value, *, field="attributes"):
    """Render a small typed view; the index retains the full reflected values."""
    remaining = {
        "characters": ATTRIBUTE_VIEW_LIMITS["total_characters"],
        "nodes": ATTRIBUTE_VIEW_LIMITS["nodes"],
    }
    truncations = []

    def truncated(path, reason, **facts):
        if len(truncations) < 32:
            truncations.append({"path": path, "reason": reason, **facts})

    def render(item, path, depth):
        remaining["nodes"] -= 1
        if remaining["nodes"] < 0 or remaining["characters"] <= 0:
            truncated(path, "attribute view budget")
            return {"_view_omitted": True}
        if isinstance(item, str):
            shown = min(
                len(item),
                ATTRIBUTE_VIEW_LIMITS["string_characters"],
                remaining["characters"],
            )
            remaining["characters"] -= shown
            if shown < len(item):
                truncated(
                    path,
                    "string view limit",
                    original_characters=len(item),
                    shown_characters=shown,
                )
            return item[:shown]
        if isinstance(item, (dict, list)):
            if depth >= ATTRIBUTE_VIEW_LIMITS["depth"]:
                truncated(path, "depth view limit")
                return {"_view_omitted": True}
            result = {} if isinstance(item, dict) else []
            values = item.items() if isinstance(item, dict) else enumerate(item)
            for ordinal, (key, child) in enumerate(values):
                if (
                    ordinal >= ATTRIBUTE_VIEW_LIMITS["container_items"]
                    or remaining["nodes"] <= 0
                    or remaining["characters"] <= 0
                ):
                    break
                label = str(key)[:128]
                remaining["characters"] -= len(label)
                view = render(child, path + "." + label, depth + 1)
                if isinstance(result, dict):
                    result[label] = view
                    if len(label) != len(str(key)):
                        truncated(
                            path,
                            "map key view limit",
                            original_characters=len(str(key)),
                        )
                else:
                    result.append(view)
            if len(result) < len(item):
                truncated(
                    path,
                    "container view limit",
                    original_items=len(item),
                    shown_items=len(result),
                )
            return result
        remaining["characters"] -= len(str(item))
        return item

    return render(value, field, 0), truncations


def source_stack(instruction, frames):
    """Return a bounded parent chain; IDs remain local to this module."""
    current = instruction.get("stack_frame_id", 0)
    chain, visited, warnings = [], set(), []
    while current:
        if current in visited:
            warnings.append(f"stack frame cycle at {current}")
            break
        if len(chain) == MAX_STACK_FRAMES:
            warnings.append(f"stack truncated after {MAX_STACK_FRAMES} frames")
            break
        visited.add(current)
        frame = frames.get(current)
        if frame is None:
            warnings.append(f"unresolved stack frame {current}")
            break
        chain.append(
            {
                key: frame.get(key)
                for key in (
                    "id",
                    "parent_frame_id",
                    "location",
                    "stack_status",
                    "warnings",
                )
            }
        )
        current = frame.get("parent_frame_id", 0)
    return chain, warnings


def instruction_record(
    module_ordinal, module, computation, instruction, reason, frames
):
    metadata = instruction["metadata"]
    stack, stack_warnings = source_stack(instruction, frames)
    direct = instruction.get("direct_source") or {}
    locations = [frame.get("location") or {} for frame in stack]
    has_file = bool(
        direct.get("source_file")
        or metadata.get("source_file")
        or any(location.get("file_name") for location in locations)
    )
    has_line = bool(
        direct.get("source_line")
        or metadata.get("source_line")
        or any(location.get("line") for location in locations)
    )
    missing = [
        name
        for name, present in (("source_file", has_file), ("source_line", has_line))
        if not present
    ]
    available = "attributes" in instruction
    attributes, attribute_truncations = (
        bounded_attributes(instruction["attributes"]) if available else (None, [])
    )
    defaults, default_truncations = (
        bounded_attributes(
            instruction["attribute_defaults"], field="attribute_defaults"
        )
        if "attribute_defaults" in instruction
        else (None, [])
    )
    attribute_truncations.extend(default_truncations)
    return {
        "selection": reason,
        "module": {
            "ordinal": module_ordinal,
            "id": module.get("id"),
            "name": module["name"],
            "artifact": module.get("artifact"),
        },
        "computation": {key: computation.get(key) for key in ("id", "name", "root_id")},
        "instruction": {
            key: instruction.get(key)
            for key in ("id", "name", "opcode", "custom_call_target")
        },
        "metadata": {key: metadata[key] for key in SOURCE_FIELDS if key in metadata},
        "metadata_fields_omitted": sorted(set(metadata) - set(SOURCE_FIELDS)),
        "attributes_available": available,
        "attributes_status": "recorded_populated_fields"
        if available
        else "not_recorded",
        "attributes": attributes,
        "omitted_attributes": instruction.get("omitted_attributes"),
        "attribute_defaults": defaults,
        "attribute_semantics": module.get("instruction_attribute_semantics"),
        "attributes_truncated": bool(attribute_truncations),
        "attribute_view_truncations": attribute_truncations,
        "direct_source": direct or None,
        "stack_frame_id": instruction.get("stack_frame_id", 0),
        "stack_status": instruction.get("stack_status", "absent"),
        "stack": stack,
        "missing_source_metadata": bool(missing),
        "missing_metadata_fields": missing,
        "warnings": list(instruction.get("warnings", [])) + stack_warnings,
    }


def query_index(
    path,
    *,
    module=None,
    instruction=None,
    identity=None,
    search=None,
    inventory=False,
    limit=20,
    follow_calls=False,
):
    """Select scoped records, optionally expanding callees within the same index."""
    if not _is_int(limit) or not 1 <= limit <= 1000:
        raise Failure("--limit must be between 1 and 1000")
    selectors = sum(
        item is not None for item in (instruction, identity, search)
    ) + bool(inventory)
    if selectors != 1:
        raise Failure(
            "Choose exactly one --instruction, --id, --search, or --inventory"
        )
    if any(
        value is not None and not value.strip()
        for value in (module, instruction, search)
    ):
        raise Failure("Module, instruction, and search selectors must be nonempty")
    if inventory and follow_calls:
        raise Failure("--follow-calls requires an instruction selector")
    index, provenance = read_index(path)
    modules = [
        (ordinal, item)
        for ordinal, item in enumerate(index["modules"])
        if module is None or item["name"] == module
    ]
    result = {
        "schema_version": 1,
        "kind": "hlo_source_query",
        "source_index": provenance,
        "query": {
            "module": module,
            "instruction": instruction,
            "id": identity,
            "search": search,
            "inventory": inventory,
            "limit": limit,
            "follow_calls": follow_calls,
        },
        "correlation_required": True,
        "evidence_scope": "HLO source metadata; GPU-event association requires capture-matched native launch/Thunk evidence",
        "id_scope": "source-index hash, module ordinal, computation ID, instruction ID",
        "attribute_view_limits": dict(ATTRIBUTE_VIEW_LIMITS),
        "warnings": [],
        "truncated": False,
    }
    if not modules:
        result["warnings"].append("No module matched the exact module name")
    if inventory:
        result["module_count"] = len(modules)
        result["modules"] = [
            {
                "ordinal": ordinal,
                "id": item.get("id"),
                "name": item["name"],
                "computation_count": len(item["computations"]),
                "instruction_count": sum(
                    len(comp["instructions"]) for comp in item["computations"]
                ),
            }
            for ordinal, item in modules[:limit]
        ]
        result["truncated"] = len(modules) > limit
        return result

    maps = {
        ordinal: {comp["id"]: comp for comp in item["computations"]}
        for ordinal, item in modules
    }
    frames = {
        ordinal: {frame["id"]: frame for frame in item.get("resolved_stack_frames", [])}
        for ordinal, item in modules
    }
    selected = []
    needle = search.casefold() if search is not None else None
    for ordinal, item in modules:
        for computation in item["computations"]:
            for candidate in computation["instructions"]:
                matched = (
                    candidate["name"] == instruction
                    if instruction is not None
                    else False
                )
                if identity is not None:
                    matched = candidate["id"] == identity
                if needle is not None:
                    stack, _ = source_stack(candidate, frames[ordinal])
                    text = [
                        candidate["name"],
                        candidate["opcode"],
                        computation["name"],
                        candidate.get("custom_call_target"),
                        candidate["metadata"].get("op_name"),
                        candidate.get("direct_source"),
                        {key: candidate["metadata"].get(key) for key in SOURCE_FIELDS},
                        stack,
                    ]
                    matched = needle in json.dumps(text, ensure_ascii=False).casefold()
                if matched:
                    selected.append((ordinal, item, computation, candidate))

    result.update(
        {
            "match_count": len(selected),
            "matches_returned": min(len(selected), limit),
            "ambiguous_multiple_matches": len(selected) > 1,
            "records": [],
            "call_edges": [],
        }
    )
    if not selected:
        result["warnings"].append("No instruction matched the selector")
    if len(selected) > 1:
        result["warnings"].append(
            "Multiple scoped instructions matched; no unique source association is assumed"
        )
    pending, emitted, visited_computations, edge_keys = deque(), set(), set(), set()
    edge_count, revisits = 0, 0

    def emit(ordinal, item, computation, candidate, reason):
        nonlocal edge_count
        key = (ordinal, computation["id"], candidate["id"])
        if key in emitted:
            return
        emitted.add(key)
        result["records"].append(
            instruction_record(
                ordinal, item, computation, candidate, reason, frames[ordinal]
            )
        )
        for position, target in enumerate(candidate["called_computation_ids"]):
            edge_key = (*key, position)
            if edge_key in edge_keys:
                continue
            edge_keys.add(edge_key)
            edge_count += 1
            resolved = target in maps[ordinal]
            if len(result["call_edges"]) < limit:
                result["call_edges"].append(
                    {
                        "module_ordinal": ordinal,
                        "caller_computation_id": computation["id"],
                        "caller_instruction_id": candidate["id"],
                        "callee_computation_id": target,
                        "callee_ordinal": position,
                        "resolved": resolved,
                    }
                )
            if not resolved:
                result["warnings"].append(
                    f"Module {ordinal}: unresolved called computation {target}"
                )
            elif follow_calls:
                pending.append((ordinal, item, target))

    for ordinal, item, computation, candidate in selected[:limit]:
        emit(ordinal, item, computation, candidate, "match")
    expansion_truncated = False
    while pending:
        ordinal, item, target = pending.popleft()
        key = (ordinal, target)
        if key in visited_computations:
            revisits += 1
            continue
        visited_computations.add(key)
        computation = maps[ordinal][target]
        for candidate in computation["instructions"]:
            if (ordinal, target, candidate["id"]) in emitted:
                continue
            if len(result["records"]) == limit:
                expansion_truncated = True
                break
            emit(ordinal, item, computation, candidate, "called_computation")
        if expansion_truncated:
            break
    result["truncated"] = (
        len(selected) > limit or expansion_truncated or edge_count > limit
    )
    result["call_edges_encountered"] = edge_count
    result["called_computations_expanded"] = len(visited_computations)
    result["missing_source_metadata_count"] = sum(
        row["missing_source_metadata"] for row in result["records"]
    )
    result["attribute_views_truncated"] = any(
        row["attributes_truncated"] for row in result["records"]
    )
    if result["attribute_views_truncated"]:
        result["warnings"].append(
            "Some attribute views are bounded; full retained attributes remain in source_index.path at the recorded scoped instruction IDs"
        )
    if revisits:
        result["warnings"].append(
            f"Skipped {revisits} already visited called computation(s)"
        )
    if result["truncated"]:
        result["warnings"].append(
            "Output limit reached; use a narrower selector or inspect the full source index"
        )
    result["warnings"] = list(dict.fromkeys(result["warnings"]))
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "index", metavar="INDEX", help="source-index.json from hlo_sources.py index"
    )
    result.add_argument("--module", help="Exact module name")
    selector = result.add_mutually_exclusive_group(required=True)
    selector.add_argument("--instruction", help="Exact instruction name")
    selector.add_argument(
        "--id",
        dest="identity",
        type=int,
        help="Instruction ID; scoped matches are retained",
    )
    selector.add_argument(
        "--search",
        help="Case-insensitive text in instruction, computation, or source metadata",
    )
    selector.add_argument(
        "--inventory",
        action="store_true",
        help="Compact module names and instruction counts",
    )
    result.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum records and call edges (1–1000; default: 20)",
    )
    result.add_argument(
        "--follow-calls",
        action="store_true",
        help="Expand called computations within the record limit",
    )
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = query_index(
            args.index,
            module=args.module,
            instruction=args.instruction,
            identity=args.identity,
            search=args.search,
            inventory=args.inventory,
            limit=args.limit,
            follow_calls=args.follow_calls,
        )
        print(
            json.dumps(
                result, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            )
        )
        return 0
    except (Failure, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
