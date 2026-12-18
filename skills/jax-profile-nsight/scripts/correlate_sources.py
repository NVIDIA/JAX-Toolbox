#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Join captured native launch annotations to scoped HLO source identities.

This is a reference-implementation correspondence, not an attestation of the
installed compiler or executable binary. No JAX/protobuf imports or GPU work.
"""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys


REVISION = "7e92462d44a7c94eb777b30ecb7ff35c77271aab"
UPSTREAM = "https://github.com/openxla/xla/blob/" + REVISION + "/"
REFERENCE_CONTRACT = {
    "id": "openxla-gpu-module-thunk-annotations-v1",
    "reference_revision": REVISION,
    "reference_scope": "Reference implementation; installed producer revision is not attested",
    "module_keys": {
        "program_id": "HloModuleProto.id",
        "hlo_module": "HloModuleProto.name",
    },
    "instruction_keys": {
        "unique_hlo_op_id": "HloInstructionProto.id",
        "hlo_op": "HloInstructionProto.name",
    },
    "id_rule": "Compare full exact integer values within the same captured process and module; never mask local bits",
    "sources": [
        UPSTREAM + "xla/backends/gpu/runtime/annotation.cc#L267-L275",
        UPSTREAM + "xla/backends/gpu/runtime/annotation.cc#L540-L566",
        UPSTREAM + "xla/backends/gpu/runtime/annotation.cc#L803-L874",
        UPSTREAM + "xla/backends/gpu/runtime/gpu_executable.cc#L1660-L1661",
        UPSTREAM + "xla/backends/gpu/runtime/thunk_executor.cc#L94-L128",
        UPSTREAM + "xla/hlo/ir/hlo_module.cc#L626-L632",
        UPSTREAM + "xla/hlo/ir/hlo_instruction.cc#L4811-L4824",
        UPSTREAM + "xla/hlo/ir/hlo_instruction.cc#L6280-L6292",
        UPSTREAM + "xla/hlo/ir/hlo_instruction.h#L1948-L1977",
        UPSTREAM + "xla/hlo/ir/hlo_module.cc#L105-L125",
        UPSTREAM + "xla/hlo/ir/hlo_module.cc#L1077-L1081",
        UPSTREAM + "xla/hlo/ir/hlo_module.cc#L1826-L1837",
        UPSTREAM + "xla/hlo/ir/hlo_computation.cc#L937-L965",
        UPSTREAM + "xla/backends/gpu/runtime/command_buffer_thunk.cc#L370-L439",
        UPSTREAM + "third_party/tsl/tsl/profiler/lib/nvtx_utils.cc#L54-L57",
        "https://docs.nvidia.com/nsight-systems/AnalysisGuide/",
        "https://docs.nvidia.com/nsight-compute/NvRulesAPI/index.html#NvRules.IAction.nvtx_state",
    ],
}
MATCHED = "matched_by_reference_annotation_contract"
CAPTURE_BINDING = "caller_supplied_capture_match_not_attested"
LIMITATIONS = [
    "Reference source defines the matching namespaces; it does not attest the installed compiler build.",
    "Matching annotations, process context and HLO hashes do not establish executable binary identity.",
    "Summed GPU kernel durations can overlap; they are not a critical path or per-source-operation timing.",
    "Graph launch/module scope alone does not identify individual graph nodes or HLO instructions.",
    "Missing or ambiguous process, module, instruction or native launch scope remains a gap.",
]


def _is_int(value):
    """True for an int that is not a bool (bool subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


class Failure(Exception):
    """Invalid input to correspondence analysis."""


def _integer(value):
    if _is_int(value):
        return value if 0 <= value < 2**63 else None
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        number = int(value)
        return number if number < 2**63 else None
    return None


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


CALLER_DISPLAY_BYTES = 4096


def _caller_display_size(value):
    # CLI and retained ranked examples use indent=2 at nesting depth three.
    text = json.dumps(value, indent=2, allow_nan=False)
    return len(text.encode("utf-8")) + 6 * text.count("\n")


def _caller_display(context, instruction_ordinal):
    """Keep a small, byte-bounded preview; the full graph stays in the audit."""
    if context is None:
        return None
    all_paths = context["paths"]
    total_edges = sum(len(path["edges"]) for path in all_paths)
    for path_limit, edge_limit, name_limit in (
        (2, 2, 64),
        (1, 2, 40),
        (1, 2, 0),
        (1, 1, 0),
        (0, 0, 0),
    ):
        shortened = [0]

        def name(value):
            if isinstance(value, str) and len(value) > name_limit:
                shortened[0] += 1
                return value[: max(0, name_limit - 3)] + "..." if name_limit else None
            return value

        entry = dict(context["entry_computation"])
        entry["name"] = name(entry.get("name"))
        shown_paths, shown_edges = [], 0
        for original in all_paths[:path_limit]:
            edges = original["edges"]
            indexes = (
                list(range(len(edges)))
                if len(edges) <= edge_limit
                else ([0, len(edges) - 1] if edge_limit == 2 else [len(edges) - 1])
            )
            selected = []
            for index in indexes:
                edge = {
                    key: name(value)
                    if key.endswith("_name") or key == "caller_opcode"
                    else value
                    for key, value in edges[index].items()
                }
                selected.append((index, edge))
            shown_edges += len(selected)
            path = {key: value for key, value in original.items() if key != "edges"}
            if len(selected) == len(edges):
                path["edges"] = [edge for _, edge in selected]
            else:
                # Separate segments cannot be mistaken for adjacent call edges.
                path.update(
                    edge_segments=[
                        {"start_edge_index": index, "edges": [edge]}
                        for index, edge in selected
                    ],
                    original_edge_count=len(edges),
                    display_omitted_edges=len(edges) - len(selected),
                    display_path_complete=False,
                )
            shown_paths.append(path)
        omissions = {
            "paths": len(all_paths) - len(shown_paths),
            "edges": total_edges - shown_edges,
            "names_shortened": shortened[0],
        }
        view = dict(
            context,
            entry_computation=entry,
            paths=shown_paths,
            display_truncated=any(omissions.values()),
            display_omissions=omissions,
            display_omissions_scope="Relative to the full saved context; graph traversal limits are separate.",
            display_limits={
                "bytes": CALLER_DISPLAY_BYTES,
                "paths": path_limit,
                "edges_per_path": edge_limit,
                "name_characters": name_limit,
            },
            full_audit_lookup={
                "json_pointer": f"/instructions/{instruction_ordinal}/source_view/call_context"
            },
        )
        if _caller_display_size(view) <= CALLER_DISPLAY_BYTES:
            return view
    raise Failure("Caller display metadata exceeds its byte budget")


def _example(item, instruction_ordinal):
    """Bound display text; complete compiler records stay in instructions."""
    view = item["source_view"]

    def short(value):
        return (
            value[:237] + "..."
            if isinstance(value, str) and len(value) > 240
            else value
        )

    def fields(value, names):
        return {
            key: short(value.get(key)) for key in names if value.get(key) is not None
        }

    attributes = view.get("attributes")
    compact_attributes = (
        None
        if attributes is None
        else {
            key: value
            for key, value in attributes.items()
            if value not in ({}, [], "") and key not in {"backend_config", "literal"}
        }
    )
    attributes_fit = (
        compact_attributes is None
        or len(json.dumps(compact_attributes, ensure_ascii=False)) <= 1200
    )
    defaults = view.get("attribute_defaults") or {}
    opcode_prefix = str(view["instruction"].get("opcode", "")).replace("-", "_") + "_"
    compact_defaults = {
        name: fields(value, ("value", "number", "presence"))
        for name, value in defaults.items()
        if name.startswith(opcode_prefix) and isinstance(value, dict)
    }
    kernels = sorted(item["kernels"].items(), key=lambda pair: pair[1], reverse=True)
    return {
        "module": fields(view["module"], ("ordinal", "id", "name")),
        "computation": fields(view["computation"], ("id", "name")),
        "instruction": fields(
            view["instruction"], ("id", "name", "opcode", "custom_call_target")
        ),
        "metadata": fields(
            view["metadata"],
            ("op_type", "op_name", "source_file", "source_line", "source_column"),
        ),
        "attribute_fields": list((view.get("attributes") or {}).keys())[:16],
        "attributes": compact_attributes if attributes_fit else None,
        "attributes_status": view.get("attributes_status"),
        "attribute_example_omitted": not attributes_fit,
        "attribute_fields_omitted_from_example": [
            key
            for key in (attributes or {})
            if compact_attributes is None or key not in compact_attributes
        ],
        "enum_defaults": compact_defaults,
        "other_enum_defaults_in_full_record": len(defaults) - len(compact_defaults),
        "native_kernels": [
            {"name": short(name), "event_count": count} for name, count in kernels[:4]
        ],
        "native_kernels_truncated": len(kernels) > 4,
        "source_origin": fields(
            view.get("direct_source") or view["metadata"],
            ("source_file", "source_line", "source_column"),
        ),
        "call_context": _caller_display(view.get("call_context"), instruction_ordinal),
        "stack_status": view.get("stack_status"),
        "tracing_stack_examples": [
            fields(
                frame.get("location") or {},
                ("file_name", "function_name", "line", "column"),
            )
            for frame in view.get("stack", [])[:3]
        ],
        "tracing_stack_examples_truncated": len(view.get("stack", [])) > 3,
        "event_count": item["event_count"],
        "summed_clipped_duration_ns": item["summed_clipped_duration_ns"],
        "duration_coverage_complete": item["duration_coverage_complete"],
    }


def _query_helper():
    spec = importlib.util.spec_from_file_location(
        "_correspondence_source_query", Path(__file__).with_name("source_query.py")
    )
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def _annotation(text):
    if not isinstance(text, str):
        return None
    match = re.fullmatch(
        r"(?:(?P<domain>[^:@#/]+)[:@])?(?P<kind>XlaModule|Thunk):#(?P<fields>[^#]*)#",
        text,
    )
    if not match:
        return None
    result = {
        "kind": "module" if match["kind"] == "XlaModule" else "thunk",
        "text": text,
        "domain": match["domain"],
        "keys": {},
        "error": None,
    }
    if match["domain"] not in (None, "TSL"):
        result["error"] = "unsupported_nvtx_domain"
    for key, value in re.findall(
        r"(?:^|,)(hlo_module|program_id|hlo_op|unique_hlo_op_id)=([^,]*)",
        match["fields"],
    ):
        if key in result["keys"]:
            result["error"] = "ambiguous_annotation_keys"
        result["keys"][key] = value
    name, identity = (
        ("hlo_module", "program_id")
        if result["kind"] == "module"
        else ("hlo_op", "unique_hlo_op_id")
    )
    result["name"] = result["keys"].get(name)
    result["id"] = _integer(result["keys"].get(identity))
    if not result["name"] or result["id"] is None:
        result["error"] = (
            "incomplete_module_namespace"
            if result["kind"] == "module"
            else "incomplete_instruction_namespace"
        )
    return result


def _compute_stack(annotations):
    """Accept explicitly ordered native push/pop stacks, never a bag of labels.

    A domain-qualified slash stack in Push/Pop_Range is supported. Structured
    callers can retain {domain: TSL, scope: thread, complete: true,
    push_pop_ranges: [...]} in the same native annotation field.
    """
    if not isinstance(annotations, dict):
        return None, "missing_compute_nvtx_context"
    stacks = []
    for key, value in annotations.items():
        normalized = re.sub(r"[^a-z]", "", key.lower())
        if normalized not in (
            "pushpoprange",
            "pushpopranges",
            "nvtxpushpoprange",
            "nvtxpushpopranges",
        ):
            continue
        if isinstance(value, dict):
            if (
                value.get("domain") != "TSL"
                or value.get("scope") != "thread"
                or value.get("complete") is not True
            ):
                continue
            parts = value.get("push_pop_ranges")
        elif isinstance(value, str) and value.startswith(("TSL@", "TSL:")):
            parts = re.split(r"(?<=#)/(?=(?:TSL[:@])?(?:XlaModule|Thunk):#)", value)
        else:
            continue
        if (
            not isinstance(parts, list)
            or not parts
            or not all(isinstance(p, str) for p in parts)
        ):
            continue
        parsed = [_annotation(part) for part in parts]
        if any(p is None for p in parsed):
            continue
        stacks.append(parts)
    if not stacks:
        return None, "unrecognized_or_incomplete_compute_stack"
    if len({tuple(stack) for stack in stacks}) != 1:
        return None, "ambiguous_compute_stacks"
    return [
        {"text": text, "stack_ordinal": ordinal}
        for ordinal, text in enumerate(stacks[0])
    ], None


def _selection(enclosures, *, ordered=False, examples=()):
    annotations = []
    for enclosure in enclosures:
        if not isinstance(enclosure, dict):
            continue
        parsed = _annotation(enclosure.get("text"))
        if parsed:
            if enclosure.get("domain_name") not in (None, "TSL"):
                parsed["error"] = "unsupported_nvtx_domain"
            if not ordered:
                if enclosure.get("domain_name") != "TSL":
                    parsed["error"] = "unsupported_or_missing_native_nvtx_domain"
                start, end = enclosure.get("start_ns"), enclosure.get("end_ns")
                tid, end_tid = (
                    enclosure.get("global_tid"),
                    enclosure.get("end_global_tid"),
                )
                if (
                    _integer(enclosure.get("event_type")) != 59
                    or tid is None
                    or not _is_int(start)
                    or not _is_int(end)
                    or not 0 <= start < end
                    or (end_tid is not None and str(tid) != str(end_tid))
                ):
                    parsed["error"] = "unsupported_or_missing_native_push_pop_scope"
            annotations.append(dict(parsed, enclosure=enclosure))
    if any(a["error"] for a in annotations):
        return None, next(a["error"] for a in annotations if a["error"]), annotations
    modules = [a for a in annotations if a["kind"] == "module"]
    thunks = [a for a in annotations if a["kind"] == "thunk"]
    if not modules:
        return None, "missing_module_annotation", annotations
    if not thunks:
        return None, "missing_instruction_annotation_graph_or_module_only", annotations
    if len({(a["id"], a["name"]) for a in modules}) != 1:
        return None, "ambiguous_module_annotations", annotations
    module = modules[0]
    if (
        len(
            {
                str(a["enclosure"]["domain_id"])
                for a in modules
                if a["enclosure"].get("domain_id") is not None
            }
        )
        > 1
    ):
        return None, "ambiguous_module_domains", annotations
    identities = {(a["id"], a["name"]) for a in thunks}
    if ordered:
        module_position = max(a["enclosure"]["stack_ordinal"] for a in modules)
        eligible = [
            a for a in thunks if a["enclosure"]["stack_ordinal"] > module_position
        ]
        if not eligible:
            return None, "invalid_compute_stack_order", annotations
        thunk = max(eligible, key=lambda a: a["enclosure"]["stack_ordinal"])
    elif len(identities) == 1:
        thunk = thunks[0]
    else:
        # Group range rows are bounded representatives. Only a shared native
        # API witness can establish nesting between different Thunk labels.
        leaves = []
        for example in examples:
            api = example.get("api", {})
            start, end, tid = (
                api.get("start_ns"),
                api.get("end_ns"),
                api.get("global_tid"),
            )
            if not _is_int(start) or not _is_int(end) or end < start or tid is None:
                continue
            candidates = [
                a
                for a in thunks
                if a["enclosure"].get("global_tid") == tid
                and _is_int(a["enclosure"].get("start_ns"))
                and _is_int(a["enclosure"].get("end_ns"))
                and a["enclosure"]["start_ns"]
                <= start
                <= end
                <= a["enclosure"]["end_ns"]
            ]
            module_witness = [
                a
                for a in modules
                if a["enclosure"].get("global_tid") == tid
                and a["enclosure"]["start_ns"]
                <= start
                <= end
                <= a["enclosure"]["end_ns"]
            ]
            if (
                module_witness
                and {(a["id"], a["name"]) for a in candidates} == identities
            ):
                for position, left in enumerate(candidates):
                    for right in candidates[position + 1 :]:
                        if (left["id"], left["name"]) == (right["id"], right["name"]):
                            continue
                        li = (
                            left["enclosure"]["start_ns"],
                            left["enclosure"]["end_ns"],
                        )
                        ri = (
                            right["enclosure"]["start_ns"],
                            right["enclosure"]["end_ns"],
                        )
                        if li == ri or not (
                            (li[0] <= ri[0] and ri[1] <= li[1])
                            or (ri[0] <= li[0] and li[1] <= ri[1])
                        ):
                            return (
                                None,
                                "ambiguous_non_nested_thunk_annotations",
                                annotations,
                            )
                for candidate in candidates:
                    interval = (
                        candidate["enclosure"]["start_ns"],
                        candidate["enclosure"]["end_ns"],
                    )
                    # A shorter crossing range is not an inner stack frame.
                    # Coincident timestamps cannot order different identities;
                    # repeated observations of one identity remain equivalent.
                    if all(
                        (other["id"], other["name"])
                        == (candidate["id"], candidate["name"])
                        or (
                            other["enclosure"]["start_ns"] <= interval[0]
                            and interval[1] <= other["enclosure"]["end_ns"]
                            and interval
                            != (
                                other["enclosure"]["start_ns"],
                                other["enclosure"]["end_ns"],
                            )
                        )
                        for other in candidates
                    ):
                        leaves.append(candidate)
        if len({(a["id"], a["name"]) for a in leaves}) != 1:
            return None, "ambiguous_nested_thunk_annotations", annotations
        thunk = leaves[0]
    md, td = module["enclosure"].get("domain_id"), thunk["enclosure"].get("domain_id")
    if (
        len(
            {
                str(a["enclosure"]["domain_id"])
                for a in thunks
                if (a["id"], a["name"]) == (thunk["id"], thunk["name"])
                and a["enclosure"].get("domain_id") is not None
            }
        )
        > 1
    ):
        return None, "ambiguous_instruction_domains", annotations
    if md is not None and td is not None and str(md) != str(td):
        return None, "module_thunk_domain_mismatch", annotations
    if not ordered:
        # Every group has the same marker signature, but its bounded proof rows
        # can span repeated launches. Find an actual same-thread nested pair.
        pairs = [
            (m, t)
            for m in modules
            for t in thunks
            if (t["id"], t["name"]) == (thunk["id"], thunk["name"])
            and m["enclosure"].get("global_tid") == t["enclosure"].get("global_tid")
            and m["enclosure"]["start_ns"] <= t["enclosure"]["start_ns"]
            and m["enclosure"]["end_ns"] >= t["enclosure"]["end_ns"]
            and (
                m["enclosure"].get("domain_id") is None
                or t["enclosure"].get("domain_id") is None
                or str(m["enclosure"]["domain_id"]) == str(t["enclosure"]["domain_id"])
            )
        ]
        if not pairs:
            return None, "module_thunk_nesting_not_established", annotations
        if examples:
            witnessed = False
            for example in examples:
                api = example.get("api", {})
                start, end, tid = (
                    api.get("start_ns"),
                    api.get("end_ns"),
                    api.get("global_tid"),
                )
                if not _is_int(start) or not _is_int(end) or tid is None or end < start:
                    continue
                if any(
                    m["enclosure"].get("global_tid") == tid
                    and t["enclosure"]["start_ns"]
                    <= start
                    <= end
                    <= t["enclosure"]["end_ns"]
                    for m, t in pairs
                ):
                    witnessed = True
                    break
            if not witnessed:
                return None, "native_api_enclosure_not_witnessed", annotations
    return (
        {
            "module_id": module["id"],
            "module_name": module["name"],
            "instruction_id": thunk["id"],
            "instruction_name": thunk["name"],
        },
        None,
        annotations,
    )


def _process_map(native):
    values = native.get("scope", {}).get("selected_processes", [])
    result = {}
    if isinstance(values, dict):
        values = [
            {
                "global_pid": key,
                "pid": value.get("pid") if isinstance(value, dict) else value,
            }
            for key, value in values.items()
        ]
    for value in values:
        if not isinstance(value, dict) or value.get("global_pid") is None:
            continue
        key = str(value["global_pid"])
        pid = _integer(value.get("pid"))
        if key in result and result[key] != pid:
            result[key] = None
        else:
            result[key] = pid
    pid_counts = Counter(pid for pid in result.values() if pid is not None)
    return {
        key: pid if pid is not None and pid_counts[pid] == 1 else None
        for key, pid in result.items()
    }


def _compute_duration(launch):
    scales = {
        "ns": 1,
        "nsecond": 1,
        "us": 1000,
        "usecond": 1000,
        "ms": 1000000,
        "msecond": 1000000,
        "s": 1000000000,
        "second": 1000000000,
    }
    candidates = []
    for metric in launch.get("metrics", []):
        if (
            metric.get("name") != "gpu__time_duration.sum"
            or metric.get("unit") not in scales
        ):
            continue
        try:
            value = Decimal(str(metric.get("raw_value"))) * scales[metric["unit"]]
        except (InvalidOperation, ValueError):
            continue
        if value.is_finite() and value >= 0:
            candidates.append(value)
    if len(candidates) != 1:
        return None
    value = candidates[0]
    return int(value) if value == value.to_integral_value() else float(value)


def _inputs(native, kind):
    if kind == "compute":
        launches = native.get("launches", [])
        if not isinstance(launches, list):
            raise Failure("Compute input needs a launches list")
        return [
            (launch, _integer(launch.get("process_id")), 1, _compute_duration(launch))
            for launch in launches
        ], "measured_compute_actions"
    launches = native.get("launches", {})
    if not isinstance(launches, dict):
        raise Failure("Systems input needs a launches object")
    processes = _process_map(native)
    if isinstance(launches.get("annotation_groups"), list):
        return [
            (
                group,
                processes.get(str(group.get("global_pid"))),
                group.get("event_count"),
                group.get("summed_clipped_duration_ns"),
            )
            for group in launches["annotation_groups"]
        ], "all_unique_api_linked_groups"
    groups = []
    for example in launches.get("examples", []):
        identity = example.get("native", {})
        start, end = example.get("gpu_start_ns"), example.get("gpu_end_ns")
        duration = (
            end - start if _is_int(start) and _is_int(end) and end >= start else None
        )
        group = dict(
            example,
            global_pid=identity.get("global_pid"),
            event_count=1,
            nvtx_enclosures=example.get("enclosing_host_nvtx", []),
            example_native_events=[example],
        )
        groups.append(
            (group, processes.get(str(identity.get("global_pid"))), 1, duration)
        )
    return groups, "bounded_legacy_examples"


def _index_lookups(index):
    """Index graph identities and reverse call edges once, preserving ambiguity."""
    modules = defaultdict(list)
    for ordinal, module in enumerate(index["modules"]):
        artifact = module.get("artifact", {})
        pid = _integer(
            artifact.get("process_id", index.get("provenance", {}).get("process_id"))
        )
        instructions, callers = defaultdict(list), defaultdict(list)
        computations = {}
        duplicate_computations = False
        invalid_call_targets = 0
        for computation in module.get("computations", []):
            identity = _integer(computation.get("id"))
            if identity in computations:
                duplicate_computations = True
            computations[identity] = computation
            for instruction in computation.get("instructions", []):
                key = (_integer(instruction.get("id")), instruction.get("name"))
                instructions[key].append((computation, instruction))
                targets = instruction.get("called_computation_ids", [])
                if not isinstance(targets, list):
                    invalid_call_targets += 1
                    continue
                for position, target in enumerate(targets):
                    target_id = _integer(target)
                    if target_id is None:
                        invalid_call_targets += 1
                    else:
                        callers[target_id].append((computation, instruction, position))
        modules[(pid, _integer(module.get("id")), module.get("name"))].append(
            {
                "ordinal": ordinal,
                "process_id": pid,
                "module": module,
                "instructions": instructions,
                "computations": computations,
                "callers": callers,
                "unresolved_call_targets": invalid_call_targets
                + sum(
                    len(edges)
                    for target, edges in callers.items()
                    if target not in computations
                ),
                "duplicate_computations": duplicate_computations,
                "frames": {
                    frame["id"]: frame
                    for frame in module.get("resolved_stack_frames", [])
                },
            }
        )
    return modules


def _caller_context(selected, computation, instruction, *, max_paths, max_depth):
    """Bound reverse ancestry inside the already matched module, never by name."""
    module, computations, callers = (
        selected["module"],
        selected["computations"],
        selected["callers"],
    )
    target_id, entry_id = (
        _integer(computation.get("id")),
        _integer(module.get("entry_computation_id")),
    )
    entry = computations.get(entry_id) if entry_id is not None else None
    paths, reasons = [], []
    counters = {
        "edges": 0,
        "branching": False,
        "cycles": False,
        "names_truncated": False,
    }
    edge_budget = max_paths * max_depth

    def name(value):
        if isinstance(value, str) and len(value) > 240:
            counters["names_truncated"] = True
            return value[:237] + "..."
        return value if isinstance(value, str) else None

    def truncate(reason):
        if reason not in reasons:
            reasons.append(reason)

    def finish(edges, termination, ancestor):
        paths.append(
            {
                "termination": termination,
                "ancestor_computation_id": ancestor,
                "reaches_recorded_entry": termination == "entry",
                "edges": list(reversed(edges)),
            }
        )

    def walk(current, reverse_edges, seen):
        if entry is not None and current == entry_id:
            finish(reverse_edges, "entry", current)
            return
        incoming = callers.get(current, [])
        counters["branching"] |= len(incoming) > 1
        if not incoming:
            finish(reverse_edges, "no_recorded_caller", current)
            return
        if len(reverse_edges) == max_depth:
            truncate("depth_limit")
            finish(reverse_edges, "depth_limit", current)
            return
        for caller, call, position in incoming:
            if len(paths) == max_paths:
                truncate("path_limit")
                break
            if counters["edges"] == edge_budget:
                truncate("edge_budget")
                break
            counters["edges"] += 1
            caller_id = _integer(caller.get("id"))
            edge = {
                "caller_computation_id": caller_id,
                "caller_computation_name": name(caller.get("name")),
                "caller_instruction_id": _integer(call.get("id")),
                "caller_instruction_name": name(call.get("name")),
                "caller_opcode": name(call.get("opcode")),
                "callee_computation_id": current,
                "callee_computation_name": name(
                    computations.get(current, {}).get("name")
                ),
                "callee_ordinal": position,
            }
            ancestry = reverse_edges + [edge]
            if caller_id in seen:
                counters["cycles"] = True
                finish(ancestry, "cycle", caller_id)
            else:
                walk(caller_id, ancestry, seen | {caller_id})

    walk(target_id, [], {target_id})
    entry_name = name(entry.get("name")) if entry is not None else None
    return {
        "kind": "static_hlo_caller_context",
        "semantics": "Static caller relationships in the matched HLO module; not an observed runtime path, timing attribution or critical-path proof.",
        "scope": {
            "module_ordinal": selected["ordinal"],
            "process_id": selected["process_id"],
            "module_id": _integer(module.get("id")),
            "matched_computation_id": target_id,
            "matched_instruction_id": _integer(instruction.get("id")),
        },
        "entry_computation": {"id": entry_id, "name": entry_name},
        "entry_status": "resolved"
        if entry is not None
        else "not_recorded"
        if module.get("entry_computation_id") is None
        else "unresolved",
        "path_order": "ancestor_to_matched_computation",
        "paths": paths,
        "entry_paths_found": sum(path["reaches_recorded_entry"] for path in paths),
        "multiple_callers_observed": counters["branching"],
        "cycle_detected": counters["cycles"],
        "exploration_scope": "Reverse ancestry until the recorded entry, a root, cycle or stated limit; flags describe explored paths only.",
        "unresolved_call_targets_in_module": selected["unresolved_call_targets"],
        "truncated": bool(reasons),
        "truncation_reasons": reasons,
        "names_truncated": counters["names_truncated"],
        "limits": {
            "paths": max_paths,
            "depth": max_depth,
            "expanded_edges": edge_budget,
        },
        "expanded_edges": counters["edges"],
    }


def correlate(native, index, *, kind, limit=8, caller_paths=8, caller_depth=16):
    """Return complete group/action results and bounded ranked source examples."""
    if kind not in ("systems", "compute"):
        raise Failure("kind must be systems or compute")
    if not _is_int(limit) or not 1 <= limit <= 1000:
        raise Failure("limit must be between 1 and 1000")
    if not _is_int(caller_paths) or not 1 <= caller_paths <= 64:
        raise Failure("caller_paths must be between 1 and 64")
    if not _is_int(caller_depth) or not 1 <= caller_depth <= 64:
        raise Failure("caller_depth must be between 1 and 64")
    if (
        not isinstance(native, dict)
        or not isinstance(index, dict)
        or not isinstance(index.get("modules"), list)
    ):
        raise Failure("Expected native JSON and an HLO source index with modules")
    if index.get("kind") != "hlo_source_index" or index.get("schema_version") != 1:
        raise Failure("Expected a version-1 hlo_source_index")
    query = _query_helper()
    population, coverage_scope = _inputs(native, kind)
    module_lookup = _index_lookups(index)
    records, aggregates, gaps = [], {}, Counter()
    evaluated_events = matched_events = 0
    for ordinal, (evidence, pid, count, duration) in enumerate(population):
        if not _is_int(count) or count < 1:
            raise Failure("Native event_count must be a positive integer")
        if duration is not None and (
            type(duration) not in (int, float)
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise Failure("Native duration must be nonnegative or absent")
        evaluated_events += count
        record = {
            "ordinal": ordinal,
            "status": "gap",
            "event_count": count,
            "capture_binding": CAPTURE_BINDING,
            "summed_clipped_duration_ns": duration,
            "process_id": pid,
            "native_evidence": evidence,
            "producer_build_attested": False,
            "binary_identity": "not_established",
        }
        records.append(record)
        reason = None
        if pid is None or pid <= 0:
            reason = "native_process_identity_not_established"
        if kind == "compute":
            enclosures, stack_error = _compute_stack(evidence.get("annotations"))
        else:
            enclosures, stack_error = evidence.get("nvtx_enclosures", []), None
        keys, error, parsed = _selection(
            enclosures or [],
            ordered=kind == "compute",
            examples=evidence.get("example_native_events", []),
        )
        record["annotation_keys"] = [
            {key: item[key] for key in ("kind", "keys", "id", "name", "error")}
            for item in parsed
        ]
        reason = reason or stack_error or error
        candidates = []
        if not reason:
            record["matching_keys"] = dict(keys, process_id=pid)
            candidates = module_lookup.get(
                (pid, keys["module_id"], keys["module_name"]), []
            )
            if len(candidates) != 1:
                reason = (
                    "ambiguous_scoped_modules"
                    if candidates
                    else "no_exact_process_module_match"
                )
        matches = []
        if not reason:
            selected_module = candidates[0]
            module_ordinal, module = (
                selected_module["ordinal"],
                selected_module["module"],
            )
            if selected_module["duplicate_computations"]:
                reason = "ambiguous_computation_namespace"
            matches = selected_module["instructions"].get(
                (keys["instruction_id"], keys["instruction_name"]), []
            )
            if not reason and len(matches) != 1:
                reason = (
                    "ambiguous_scoped_instructions"
                    if matches
                    else "no_exact_instruction_match"
                )
        if reason:
            record["reason"] = reason
            gaps[reason] += count
            continue
        computation, instruction = matches[0]
        scoped_key = (module_ordinal, computation.get("id"), instruction["id"])
        record.update(
            status=MATCHED,
            source_key={
                "module_ordinal": module_ordinal,
                "computation_id": computation.get("id"),
                "instruction_id": instruction["id"],
            },
        )
        matched_events += count
        if scoped_key not in aggregates:
            view = query.instruction_record(
                module_ordinal,
                module,
                computation,
                instruction,
                "exact native process/module/instruction annotation keys",
                selected_module["frames"],
            )
            view["call_context"] = _caller_context(
                selected_module,
                computation,
                instruction,
                max_paths=caller_paths,
                max_depth=caller_depth,
            )
            aggregates[scoped_key] = {
                "status": MATCHED,
                "module": view["module"],
                "capture_binding": CAPTURE_BINDING,
                "computation": view["computation"],
                "instruction": view["instruction"],
                "source_view": view,
                "compiler_instruction": instruction,
                "event_count": 0,
                "duration_events": 0,
                "summed_clipped_duration_ns": 0,
                "native_record_ordinals": [],
                "kernels": {},
                "producer_build_attested": False,
                "binary_identity": "not_established",
            }
        aggregate = aggregates[scoped_key]
        aggregate["event_count"] += count
        if duration is not None:
            aggregate["summed_clipped_duration_ns"] += duration
            aggregate["duration_events"] += count
        aggregate["native_record_ordinals"].append(ordinal)
        kernel = evidence.get("kernel")
        if isinstance(kernel, str):
            aggregate["kernels"][kernel] = aggregate["kernels"].get(kernel, 0) + count
    instructions = list(aggregates.values())
    for instruction in instructions:
        if not instruction["duration_events"]:
            instruction["summed_clipped_duration_ns"] = None
        instruction["duration_coverage_complete"] = (
            instruction["duration_events"] == instruction["event_count"]
        )
    instructions.sort(
        key=lambda item: (item["summed_clipped_duration_ns"] or 0, item["event_count"]),
        reverse=True,
    )
    upstream_coverage = (
        native.get("launches", {}).get("annotation_group_coverage", {})
        if kind == "systems"
        else {}
    )
    total_events = (
        _integer(upstream_coverage.get("kernel_events"))
        if isinstance(upstream_coverage, dict)
        else None
    )
    if total_events is None and kind == "systems":
        total_events = _integer(
            native.get("launches", {}).get("counts", {}).get("kernel_events")
        )
    excluded_events = (
        max(0, total_events - evaluated_events) if total_events is not None else None
    )
    coverage = {
        "coverage_scope": coverage_scope,
        "records_evaluated": len(records),
        "evaluated_events": evaluated_events,
        "matched_events": matched_events,
        "unknown_events": evaluated_events - matched_events + (excluded_events or 0),
        "unmapped_evaluated_events": evaluated_events - matched_events,
        "selected_kernel_events": total_events,
        "excluded_native_events": excluded_events,
        "unknown_events_scope": "selected native population"
        if total_events is not None or kind == "compute"
        else "evaluated groups only; excluded population is unknown",
        "gap_reasons": dict(gaps),
        "upstream_native_coverage": upstream_coverage,
        "eligible_population_complete": coverage_scope != "bounded_legacy_examples",
        "native_population_complete": kind == "compute"
        or (
            coverage_scope != "bounded_legacy_examples"
            and total_events is not None
            and total_events >= evaluated_events
        ),
        "collection_completeness": "not_established",
    }
    return {
        "schema_version": 1,
        "kind": "hlo_native_correspondence",
        "native_kind": kind,
        "status": MATCHED if matched_events else "no_complete_correspondence",
        "capture_binding": CAPTURE_BINDING,
        "producer_build_attested": False,
        "binary_identity": "not_established",
        "reference_contract": REFERENCE_CONTRACT,
        "coverage": coverage,
        "provenance": {
            "native_document_sha256": _digest(native),
            "source_index_document_sha256": _digest(index),
            "native_source": native.get("source"),
            "source_index": index.get("provenance"),
            "capture_association": "Caller supplies capture-matched inputs; exact native/index process IDs are checked, capture identity is not independently attested",
        },
        "records": records,
        "instructions": instructions,
        "ranked_source_examples": [
            _example(item, ordinal) for ordinal, item in enumerate(instructions[:limit])
        ],
        "examples_limit": limit,
        "examples_truncated": len(instructions) > limit,
        "duration_scope": "Selected Systems kernel clipped durations"
        if kind == "systems"
        else "Measured Compute replay kernel durations when an exact native time metric/unit is available",
        "limitations": LIMITATIONS,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native",
        required=True,
        help="Systems timeline or Compute selected-metrics JSON",
    )
    parser.add_argument(
        "--index", required=True, help="Capture-matched source-index.json"
    )
    parser.add_argument("--kind", required=True, choices=("systems", "compute"))
    parser.add_argument(
        "--output", required=True, help="Fresh full correspondence JSON file"
    )
    parser.add_argument(
        "--limit", type=int, default=8, help="Ranked CLI source examples, default 8"
    )
    parser.add_argument(
        "--caller-paths",
        type=int,
        default=8,
        help="Maximum static caller paths (1–64; default 8)",
    )
    parser.add_argument(
        "--caller-depth",
        type=int,
        default=16,
        help="Maximum caller edges per path (1–64; default 16)",
    )
    args = parser.parse_args(argv)
    try:
        native_path, index_path = (
            Path(args.native).resolve(),
            Path(args.index).resolve(),
        )
        native_raw, index_raw = native_path.read_bytes(), index_path.read_bytes()
        result = correlate(
            json.loads(native_raw),
            json.loads(index_raw),
            kind=args.kind,
            limit=args.limit,
            caller_paths=args.caller_paths,
            caller_depth=args.caller_depth,
        )
        result["provenance"].update(
            native_file={
                "path": str(native_path),
                "sha256": hashlib.sha256(native_raw).hexdigest(),
            },
            source_index_file={
                "path": str(index_path),
                "sha256": hashlib.sha256(index_raw).hexdigest(),
            },
        )
        path = Path(args.output).resolve()
        with path.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        summary = {
            key: result[key]
            for key in (
                "status",
                "capture_binding",
                "native_kind",
                "coverage",
                "producer_build_attested",
                "binary_identity",
                "examples_truncated",
            )
        }
        summary.update(
            output=str(path),
            native=str(native_path),
            source_index=str(index_path),
            ranked_source_examples=result["ranked_source_examples"],
        )
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    except (Failure, OSError, ValueError, TypeError) as exc:
        print("correlate_sources: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
