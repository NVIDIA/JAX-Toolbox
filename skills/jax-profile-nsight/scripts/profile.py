#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect and analyze JAX GPU evidence using the installed tools.

systems: capture, export and summarize a representative GPU window in one call.
compute: capture one selected kernel, export metrics and retain native identities.
launch: record effective settings and run a Python workload in this process.
triage: fingerprint the inputs and print what each one says (start here).
analyze, source, correlate, index: analyze retained Systems (SQLite or CSV), HLO and source evidence.
hlo-inventory: list backends, fusions and collectives in optimized HLO text dumps.
check-report: check report.md and write findings.json from its tables.
"""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import socket
import sys
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parent
HLO_MESSAGE_TYPES = ("xla.HloProto", "xla.HloModuleProto", "xla.HloSnapshot")
HLO_PRODUCER_CONTRACT = {
    "message_type": "xla.HloProto",
    "producer_flag": "--xla_dump_hlo_as_proto",
    "source_revision": "7e92462d44a7c94eb777b30ecb7ff35c77271aab",
    "source_url": "https://github.com/openxla/xla/blob/7e92462d44a7c94eb777b30ecb7ff35c77271aab/xla/debug_options_flags.cc#L1963-L1967",
    "serialization_source_url": "https://github.com/openxla/xla/blob/7e92462d44a7c94eb777b30ecb7ff35c77271aab/xla/service/dump.cc#L569-L581",
    "scope": "Supported controlled XLA dump contract; reference revision is not an attestation of the installed compiler revision",
}
HLO_OWNERSHIP_CONTRACT = {
    "id": "openxla-native-host-pid-subfolders-v1",
    "producer_flag": "--xla_dump_hlo_to_subfolder",
    "layout": "dump_root/SanitizeFileName(module_name)/SanitizeFileName(hostname_PID)/artifact",
    "source_revision": "7e92462d44a7c94eb777b30ecb7ff35c77271aab",
    "source_url": "https://github.com/openxla/xla/blob/7e92462d44a7c94eb777b30ecb7ff35c77271aab/xla/service/dump_options.cc#L61-L73",
    "test_source_url": "https://github.com/openxla/xla/blob/7e92462d44a7c94eb777b30ecb7ff35c77271aab/xla/service/dump_test.cc#L680-L712",
    "sanitization_source_url": "https://github.com/openxla/xla/blob/7e92462d44a7c94eb777b30ecb7ff35c77271aab/xla/util.cc#L495-L501",
    "scope": "Reference producer layout for the emitter's own finalized, fork-guarded wrapper context on its recorded host; installed producer support and build revision are not attested",
    "fork_limit": "The reference caches hostname/PID. Python at-fork observations withhold ownership; arbitrary direct libc fork is not monitored or supported by this ownership proof",
}


def _is_int(value):
    """True for an int that is not a bool (bool subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def helper(name):
    """Use private module names so launch does not shadow workload imports."""
    spec = importlib.util.spec_from_file_location(
        "_jax_nsight_" + name, SCRIPTS / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


nsight = helper("nsight")
run_context = helper("run_context")


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sanitize_dump_component(value):
    """Match the pinned producer's SanitizeFileName, not a generic path rule."""
    return value.translate(str.maketrans({char: "_" for char in "/\\[] "}))


def write_context_update(path, context):
    temporary = path.with_name(path.name + f".ownership-update-{os.getpid()}")
    try:
        with temporary.open("x") as stream:
            json.dump(context, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def begin_dump_ownership(directory):
    """Observe Python forks before workload import; no native-fork claim."""
    marker_directory = directory / ".profile-ownership"
    marker_directory.mkdir()
    state = {
        "contract_id": HLO_OWNERSHIP_CONTRACT["id"],
        "status": "pending",
        "dump_root": str(directory),
        "hostname": socket.gethostname(),
        "process_id": os.getpid(),
        "fork_observed": False,
        "fork_guard_registered": False,
        "fork_monitor_scope": "Python os.register_at_fork callbacks only; arbitrary libc forks are not observed",
    }
    sequence = [0]

    def before_fork():
        state["fork_observed"] = True
        sequence[0] += 1
        # Persist before fork, including forks which fail or whose children
        # compile/exit before native capture starts. No imports in the callback.
        path = marker_directory / f"fork-{os.getpid()}-{sequence[0]}.marker"
        try:
            descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(
                    descriptor,
                    b"Python fork requested; native cached-PID ownership withheld\n",
                )
            finally:
                os.close(descriptor)
        except OSError:
            state["fork_marker_write_failed"] = True

    if hasattr(os, "register_at_fork"):
        os.register_at_fork(before=before_fork)
        state["fork_guard_registered"] = True
    elif not hasattr(os, "fork"):
        state["fork_guard_registered"] = True
        state["fork_monitor_scope"] = (
            "Python os.fork is unavailable on this platform; arbitrary native process creation is not attested"
        )
    return state


def ownership_root_proof(context, folder):
    state = context.get("hlo_dump_ownership") or {}
    markers = sorted((folder / ".profile-ownership").glob("fork-*.marker"))
    if state.get("contract_id") != HLO_OWNERSHIP_CONTRACT["id"]:
        reason = "native_ownership_contract_not_recorded"
    elif state.get("status") != "finalized" or state.get(
        "finalized_process_id"
    ) != context.get("pid"):
        reason = "postlaunch_context_finalization_not_observed"
    elif state.get("process_id") != context.get("pid") or state.get("dump_root") != str(
        folder
    ):
        reason = "ownership_context_root_or_process_mismatch"
    elif not state.get("fork_guard_registered"):
        reason = "python_fork_guard_not_available"
    elif state.get("fork_observed") or markers:
        reason = "python_fork_observed_cached_pid_unsafe"
    elif not isinstance(state.get("hostname"), str) or not state["hostname"]:
        reason = "wrapper_hostname_not_recorded"
    else:
        reason = None
    return {
        "state": state,
        "reason": reason,
        "fork_markers": [
            {"path": str(path), "sha256": digest(path)} for path in markers
        ],
    }


def dump_owner(path, folder, module_name, context, context_path, proof):
    """Unknown is explicit: never replace emitter identity with wrapper PID."""
    result = {
        "process_id": None,
        "workload_context": None,
        "workload_context_sha256": None,
        "capture_context": str(context_path),
        "capture_context_sha256": digest(context_path),
        "emitter_hostname": None,
        "emitter_pid_candidate": None,
        "dump_directory": str(folder),
        "ownership_status": "unknown",
        "ownership_contract": dict(HLO_OWNERSHIP_CONTRACT),
    }
    relative = path.relative_to(folder)
    parts = relative.parts
    if len(parts) == 1:
        reason = "flat_shared_directory_has_no_emitter_identity"
    elif len(parts) != 3 or parts[0] != sanitize_dump_component(module_name):
        reason = "unsupported_native_dump_layout"
    else:
        match = re.fullmatch(r"(.+)_([1-9][0-9]*)", parts[1])
        if not match or int(match[2]) >= 2**63:
            reason = "invalid_native_hostname_pid_component"
        else:
            result.update(
                emitter_hostname=match[1], emitter_pid_candidate=int(match[2])
            )
            reason = proof["reason"]
            if reason is None and match[1] != sanitize_dump_component(
                proof["state"]["hostname"]
            ):
                reason = "foreign_emitter_hostname_not_in_native_process_namespace"
            if reason is None and int(match[2]) != context["pid"]:
                # The root wrapper's fork hook does not survive exec into an
                # ordinary child. That child could fork with a cached PID too.
                reason = "emitter_has_no_own_finalized_guarded_wrapper_context"
            if reason is None and not path.resolve().is_relative_to(folder.resolve()):
                reason = "artifact_resolves_outside_dump_root"
            if reason is None:
                result.update(
                    process_id=int(match[2]),
                    ownership_status="native_hostname_pid_layout_under_finalized_context",
                )
                result.update(
                    workload_context=str(context_path),
                    workload_context_sha256=digest(context_path),
                )
    result["ownership_reason"] = reason
    return result


def target(arguments):
    result = list(arguments)
    if result and result[0] == "--":
        result = result[1:]
    if not result:
        raise nsight.Failure("Supply the target command after --")
    return result


def python_target(command):
    """Recognize ordinary Python script/-m launches; never guess shell wrappers."""
    import re

    if len(command) < 2 or not re.fullmatch(
        r"python(?:\d+(?:\.\d+)*)?", Path(command[0]).name
    ):
        return None
    if command[1] == "-m" and len(command) >= 3:
        return {"interpreter": command[0], "module": command[2], "args": command[3:]}
    if command[1].endswith(".py") and Path(command[1]).is_file():
        return {"interpreter": command[0], "script": command[1], "args": command[2:]}
    return None


def wrapped_target(command, directory, args):
    selected = python_target(command)
    if selected is None:
        if args.hlo_descriptor_set:
            raise nsight.Failure(
                "HLO collection needs python script.py or python -m module; use launch explicitly for another Python invocation"
            )
        return command, [
            "Target wrapper is not an ordinary Python launch; effective child settings were not observed."
        ]
    launch = [
        selected["interpreter"],
        str(SCRIPTS / "profile.py"),
        "launch",
        "--context",
        str(directory / "workload-context.json"),
        "--run-id",
        directory.name,
        "--role",
        "capture",
    ]
    if getattr(args, "action", None) == "compute" and getattr(
        args, "replay_mode", None
    ) in ("application", "app-range"):
        launch += ["--process-instance"]
    if args.hlo_descriptor_set:
        launch += ["--hlo-directory", str(directory / "hlo-dumps")]
    if "script" in selected:
        launch += ["--script", selected["script"]]
    else:
        launch += ["--module", selected["module"]]
    return launch + ["--", *selected["args"]], []


def captured_contexts(source):
    """Return retained workload snapshots; filenames do not imply event joins."""
    source = Path(source)
    ordinary = source / "workload-context.json"
    return ([ordinary] if ordinary.is_file() else []) + sorted(
        source.glob("workload-context.[0-9]*.json")
    )


def hlo_message_selection(args):
    """Choose from the controlled producer contract or an explicit declaration."""
    supplied = getattr(args, "hlo_message_type", None)
    if not args.hlo_descriptor_set:
        if supplied:
            raise nsight.Failure("--hlo-message-type requires --hlo-descriptor-set")
        return None
    controlled = getattr(args, "action", None) in ("systems", "compute")
    if not supplied and not controlled:
        raise nsight.Failure("Retained dumps require an explicit --hlo-message-type")
    return {
        "message_type": supplied or HLO_PRODUCER_CONTRACT["message_type"],
        "selection_origin": ("caller_override" if controlled else "caller_declared")
        if supplied
        else "controlled_producer_contract",
        "controlled_producer_contract": dict(HLO_PRODUCER_CONTRACT)
        if controlled
        else None,
        "controlled_ownership_contract": dict(HLO_OWNERSHIP_CONTRACT)
        if controlled
        else None,
        "producer_build_identity": "not_observed",
        "compatibility_basis": "caller-supplied descriptor and typed structural checks; installed compiler revision is not attested",
        "wire_format_inference": False,
    }


def preflight_hlo_envelope(schema, message_type):
    """Check the selected envelope's declared module field before GPU capture."""
    descriptor = schema["message_class"](message_type).DESCRIPTOR
    chain = (
        (("hlo", "xla.HloProto"), ("hlo_module", "xla.HloModuleProto"))
        if message_type == "xla.HloSnapshot"
        else (
            (("hlo_module", "xla.HloModuleProto"),)
            if message_type == "xla.HloProto"
            else ()
        )
    )
    for name, expected in chain:
        field = descriptor.fields_by_name.get(name)
        repeated = getattr(field, "is_repeated", None) if field is not None else None
        if field is not None and repeated is None:
            repeated = field.label == 3
        if (
            field is None
            or field.number != 1
            or field.type != 11
            or repeated
            or field.message_type is None
            or field.message_type.full_name != expected
        ):
            raise nsight.Failure(
                f"Selected envelope requires {descriptor.full_name}.{name} as a singular {expected} field 1"
            )
        descriptor = field.message_type


def index_dumps(run, args, capture_directory=None):
    """Index modules; assign emitter PID only with native ownership evidence."""
    if not args.hlo_descriptor_set:
        return None
    hlo_sources = helper("hlo_sources")
    descriptor = Path(args.hlo_descriptor_set).resolve()
    schema = hlo_sources.load_schema(descriptor)
    selection = hlo_message_selection(args)
    message_type = selection["message_type"]
    source = (Path(capture_directory) if capture_directory else run.directory).resolve()
    indexed = []
    inventory = []
    contexts = []
    context_paths = captured_contexts(source)
    specific_roots = {
        source / "hlo-dumps" / path.stem.rsplit(".", 1)[1]
        for path in context_paths
        if path.name != "workload-context.json"
    }
    for context_path in context_paths:
        context = json.loads(context_path.read_text())
        pid = context.get("pid")
        if not _is_int(pid) or pid <= 0:
            raise nsight.Failure(
                "Captured workload context has no valid process ID: "
                + str(context_path)
            )
        ordinary = context_path.name == "workload-context.json"
        if not ordinary and context_path.name != f"workload-context.{pid}.json":
            raise nsight.Failure(
                "Process context filename disagrees with its recorded PID: "
                + str(context_path)
            )
        folder = source / "hlo-dumps" if ordinary else source / "hlo-dumps" / str(pid)
        proof = ownership_root_proof(context, folder)
        # Keep optimized modules; do not confuse before/after-autotune artifacts.
        modules = [
            p
            for p in sorted([*folder.rglob("*.hlo.pb"), *folder.rglob("*.hlo.pb.gz")])
            if "after_optimizations" in p.name
            and not any(
                root != folder and p.is_relative_to(root) for root in specific_roots
            )
        ]
        contexts.append(
            {
                "capture_context_process_id": pid,
                "capture_context": str(context_path),
                "capture_context_sha256": digest(context_path),
                "dump_directory": str(folder),
                "module_count": len(modules),
                "ownership_root_proof": proof,
            }
        )
        for path in modules:
            raw = path.read_bytes()
            compression = "gzip" if path.name.endswith(".gz") else "none"
            try:
                data = gzip.decompress(raw) if compression == "gzip" else raw
            except (OSError, EOFError) as exc:
                raise nsight.Failure(
                    f"Cannot decode gzip HLO dump {path}: {exc}"
                ) from exc
            module_proto = hlo_sources.parse_module(data, message_type, schema)
            association = dump_owner(
                path, folder, module_proto.name, context, context_path, proof
            )
            artifact = {
                "path": str(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
                "compression": compression,
                "decoded_size_bytes": len(data),
                "decoded_sha256": hashlib.sha256(data).hexdigest(),
                "message_type": message_type,
                **association,
            }
            module = hlo_sources.index_module(module_proto, schema, artifact)
            indexed.append(module)
            inventory.append(
                {
                    "file": str(path),
                    "name": module["name"],
                    "proto_id": module["id"],
                    **association,
                    "compression": compression,
                    "decoded_size_bytes": len(data),
                    "computations": len(module["computations"]),
                    "warnings": module["warnings"],
                }
            )
    if hasattr(run, "metadata"):
        run.metadata["hlo_discovery"] = {
            "optimized_module_count": len(indexed),
            "workload_contexts": contexts,
            "patterns": [
                "*after_optimizations*.hlo.pb",
                "*after_optimizations*.hlo.pb.gz",
            ],
        }
    save(run.directory / "source-inventory.json", inventory)
    run.artifact(run.directory / "source-inventory.json")
    if not indexed:
        raise nsight.Failure(
            "No optimized .hlo.pb/.hlo.pb.gz dumps with a captured workload context were produced; inspect retained context, compilation-cache state and dump filters"
        )
    provenance = {
        "origin": "captured_process_optimized_dumps",
        "workload_contexts": contexts,
        "descriptor_set": schema["descriptor_set"],
        "message_type": message_type,
        "message_type_selection": selection,
        "ownership_contract": dict(HLO_OWNERSHIP_CONTRACT),
        "artifact_association": "Emitter PID comes only from native PID layout matching that emitter's own finalized, guarded, non-forked wrapper context; flat, unwrapped-child or unsupported ownership remains unknown; native event join still required",
    }
    if args.hlo_message_type:
        provenance["message_type_declared_by_caller"] = args.hlo_message_type
    # No top-level exporter PID: this source index may contain several emitting
    # processes or explicit unknown owners from one inherited dump root.
    result = {
        "schema_version": 1,
        "kind": "hlo_source_index",
        "correlation_required": True,
        "provenance": provenance,
        "modules": indexed,
        "limitations": [
            "A dump filename, proto ID or shared name alone is not the executed-module mapping.",
            "Native launch/Thunk/graph evidence is required to link selected instructions to measured GPU work.",
        ],
    }
    path = run.directory / "source-index.json"
    save(path, result)
    run.artifact(path)
    return {
        "index": str(path),
        "inventory": str(run.directory / "source-inventory.json"),
        "module_count": len(indexed),
        "process_count": len(contexts),
        "emitter_process_count": len(
            {
                module["artifact"]["process_id"]
                for module in indexed
                if module["artifact"]["process_id"] is not None
            }
        ),
        "unknown_ownership_module_count": sum(
            module["artifact"]["process_id"] is None for module in indexed
        ),
        "message_type": message_type,
        "selection_origin": selection["selection_origin"],
        "native_correlation_required": True,
    }


def core_compute_metrics(path):
    """Keep metric names, raw values and units; do not infer a hardware cause."""
    previous_limit = csv.field_size_limit()
    csv.field_size_limit(max(previous_limit, min(sys.maxsize, 2**31 - 1)))
    try:
        return read_compute_rows(path)
    finally:
        csv.field_size_limit(previous_limit)


def read_compute_rows(path):
    with Path(path).open(newline="", errors="replace") as stream:
        reader = csv.reader(stream)
        header = None
        for row in reader:
            if "ID" in row and "Kernel Name" in row:
                header = row
                break
        if header is None:
            raise nsight.Failure("Compute CSV has no native measured-launch header")
        unit_row = next(reader, [])
        first_values = dict(zip(header, unit_row))
        rows = reader
        if first_values.get("ID", "").isdigit() and first_values.get("Kernel Name"):
            rows = itertools.chain([unit_row], reader)
            unit_row = []
        launches = []
        metadata_columns = {
            "id",
            "launch id",
            "kernel id",
            "process id",
            "process name",
            "host name",
            "kernel name",
            "mangled name",
            "demangled name",
            "context",
            "context id",
            "stream",
            "stream id",
            "device",
            "device id",
            "device name",
            "device uuid",
            "cc",
            "section",
            "section name",
            "block size",
            "grid size",
            "cluster size",
            "block x",
            "block y",
            "block z",
            "grid x",
            "grid y",
            "grid z",
        }

        def annotation(name):
            return any(
                word in name.lower() for word in ("nvtx", "push/pop", "start/stop")
            )

        for row in rows:
            values = dict(zip(header, row))
            if not values.get("ID", "").isdigit() or not values.get("Kernel Name"):
                continue
            metrics = [
                {
                    "name": name,
                    "unit": unit_row[i] if i < len(unit_row) else None,
                    "raw_value": values.get(name),
                }
                for i, name in enumerate(header)
                if name.lower().replace("_", " ").replace("-", " ").strip()
                not in metadata_columns
                and not annotation(name)
            ]
            annotations = {
                key: value for key, value in values.items() if value and annotation(key)
            }
            launches.append(
                {
                    "id": values["ID"],
                    "kernel": values["Kernel Name"],
                    "process_id": values.get("Process ID"),
                    "device": values.get("Device"),
                    "context": values.get("Context"),
                    "stream": values.get("Stream"),
                    "annotations": annotations,
                    "metrics": metrics,
                }
            )
    if not launches:
        raise nsight.Failure("Compute export contains no measured launch")
    return {
        "launches": launches,
        "limitations": [
            "Counters and durations describe this replay collection, not application speedup.",
            "Missing pipeline/tier metrics are unknown, not zero.",
        ],
    }


def compact_compute_result(run, result):
    """Bound CLI output while preserving full metrics and provenance on disk."""

    def short(value, limit=160):
        if value is None:
            return None
        value = str(value).replace("\n", " ").replace("\r", " ")
        return value if len(value) <= limit else value[: limit - 3] + "..."

    families = (
        "gpu__time_duration",
        "sm__throughput",
        "dram__throughput",
        "dram__bytes",
        "lts__t_sector_hit_rate",
        "sm__warps_active",
    )
    examples = []
    launches = result.get("launches", [])
    for launch in launches[:3]:
        metrics = launch["metrics"]
        selected = []
        for family in families:
            found = next((m for m in metrics if m["name"].startswith(family)), None)
            if found is not None and found not in selected:
                selected.append(found)
        selected.extend(m for m in metrics if m not in selected)
        examples.append(
            {
                **{
                    key: short(launch.get(key))
                    for key in (
                        "id",
                        "kernel",
                        "process_id",
                        "device",
                        "context",
                        "stream",
                    )
                },
                "counter_examples": [
                    {
                        "name": short(m["name"]),
                        "unit": short(m["unit"], 24),
                        "raw_value": short(m["raw_value"], 48),
                    }
                    for m in selected[:6]
                ],
                "counter_count": len(metrics),
                "annotation_examples": {
                    short(k, 48): short(v)
                    for k, v in list(launch["annotations"].items())[:2]
                },
            }
        )
    contexts = result.get("effective_workload_contexts", [])
    return {
        "status": run.metadata["status"],
        "manifest": str(run.directory / "manifest.json"),
        "native_report": result["native_report"],
        "selected_metrics": str(run.directory / "selected-metrics.json"),
        "tables": result["tables"],
        "launch_count": len(launches),
        "launch_examples": examples,
        "workload_context_count": len(contexts),
        "workload_context_examples": contexts[:3],
        "hlo": result.get("hlo"),
        "source_correspondence_examples": result.get(
            "source_correspondence_examples", []
        ),
        "warnings": [short(w, 240) for w in result.get("warnings", [])[:3]],
        "scope": "Bounded examples; complete launch metrics, annotations and process contexts remain in the referenced JSON files. Replay counters do not establish application speedup.",
    }


def correlate_capture(run, args, result):
    """Compose native/HLO evidence produced by this managed capture operation."""
    native_path = (
        Path(result["timeline"])
        if args.action == "systems"
        else run.directory / "selected-metrics.json"
    )
    index_path = Path(result["hlo"]["index"])
    correspondence = helper("correlate_sources").correlate(
        json.loads(native_path.read_text()),
        json.loads(index_path.read_text()),
        kind=args.action,
        limit=6,
    )
    binding = "managed_same_capture_operation"
    correspondence["capture_binding"] = binding
    for item in correspondence["records"] + correspondence["instructions"]:
        item["capture_binding"] = binding
    correspondence["provenance"].update(
        capture_association="Native evidence and HLO index generated by this managed operation; emitter PID uses the recorded native ownership contract, unknown owners remain gaps, and binary identity is not independently attested",
        managed_manifest=str(run.directory / "manifest.json"),
        native_file={"path": str(native_path), "sha256": digest(native_path)},
        source_index_file={"path": str(index_path), "sha256": digest(index_path)},
    )
    path = run.directory / "source-correspondences.json"
    save(path, correspondence)
    run.artifact(path)
    result["hlo"].update(
        native_correspondences=str(path),
        correspondence_coverage=correspondence["coverage"],
        correspondence_status=correspondence["status"],
        producer_build_attested=False,
        binary_identity="not_established",
    )
    result["source_correspondence_examples"] = correspondence["ranked_source_examples"]


def collect(args):
    command = target(args.command)
    selection = hlo_message_selection(args)
    schema = None
    if args.hlo_descriptor_set:
        descriptor = Path(args.hlo_descriptor_set).resolve()
        if not descriptor.is_file():
            raise nsight.Failure("HLO descriptor is missing: " + str(descriptor))
        try:
            schema = helper("hlo_sources").load_schema(descriptor)
            preflight_hlo_envelope(schema, selection["message_type"])
        except Exception as exc:
            raise nsight.Failure(
                "HLO descriptor preflight failed: " + str(exc)
            ) from exc
    if args.action == "systems":
        if (args.start_ns is None) != (args.end_ns is None):
            raise nsight.Failure("Provide both --start-ns and --end-ns")
        if args.start_ns is not None and (
            args.start_ns < 0 or args.end_ns <= args.start_ns
        ):
            raise nsight.Failure("The selected window must have 0 <= start-ns < end-ns")
        if any(value is not None and value < 0 for value in (args.device, args.pid)):
            raise nsight.Failure("Device and process selectors must be nonnegative")
        if (args.capture_range == "nvtx") != bool(args.nvtx_range):
            raise nsight.Failure(
                "Supply --nvtx-range exactly when --capture-range nvtx is selected"
            )
    elif not (args.kernel_name or args.kernel_id or args.nvtx_include):
        raise nsight.Failure(
            "Select an observed launch using --kernel-name, --kernel-id or --nvtx-include"
        )
    run = nsight.Run(
        SimpleNamespace(
            output=args.output,
            action="profile-" + args.action,
            timeout=args.timeout,
            dry_run=False,
        )
    )
    exit_code = 0
    result = {}
    try:
        run.metadata["original_target_command"] = command
        if selection:
            run.metadata["hlo_producer"] = {
                **selection,
                "descriptor_set": schema["descriptor_set"],
                "envelope_preflight": "selected message type and module field checked against supplied descriptor",
            }
        launch, warnings = wrapped_target(command, run.directory, args)
        run.metadata["target_command"] = launch
        run.metadata["warnings"] = warnings
        native = run.directory / "native"
        tables = run.directory / "tables"
        native_helper = [sys.executable, str(SCRIPTS / "nsight.py")]
        if args.action == "systems":
            capture = [
                *native_helper,
                "capture-systems",
                "--output",
                str(native),
                "--graph",
                args.graph,
                "--trace",
                args.trace,
                "--capture-range",
                args.capture_range,
                "--timeout",
                str(args.timeout),
            ]
            if args.nvtx_range:
                capture += ["--nvtx-range", args.nvtx_range]
        else:
            capture = [
                *native_helper,
                "capture-compute",
                "--output",
                str(native),
                "--timeout",
                str(args.timeout),
                "--launch-count",
                str(args.launch_count),
                "--launch-skip",
                str(args.launch_skip),
                "--kernel-name-base",
                args.kernel_name_base,
                "--nvtx",
            ]
            for field in (
                "kernel_name",
                "kernel_id",
                "nvtx_include",
                "clock_control",
                "cache_control",
                "replay_mode",
            ):
                value = getattr(args, field)
                if value is not None:
                    capture += ["--" + field.replace("_", "-"), value]
            if args.profiler_api:
                capture += ["--profiler-api"]
            if args.section:
                for section in args.section:
                    capture += ["--section", section]
            elif args.metrics:
                capture += ["--metrics", args.metrics]
            else:
                capture += ["--set", args.metric_set or "basic"]
        run.command(
            capture + ["--", *launch], "native-capture", timeout=args.timeout + 30
        )
        native_manifest = json.loads((native / "manifest.json").read_text())
        report = native_manifest["report"]
        export = [
            *native_helper,
            "export-" + args.action,
            report,
            "--output",
            str(tables),
            "--timeout",
            str(args.timeout),
        ]
        if args.action == "systems":
            export += ["--sqlite"]
        run.command(export, "native-export", timeout=args.timeout + 30)
        result = {"native_report": report, "tables": str(tables), "warnings": warnings}
        if args.action == "systems":
            timeline = run.directory / "timeline.json"
            analysis = [
                sys.executable,
                str(SCRIPTS / "analyze_systems.py"),
                str(tables / "analysis.sqlite"),
                "--output",
                str(timeline),
                "--source-manifest",
                str(native / "manifest.json"),
            ]
            for field, option in (
                ("steps", "--steps"),
                ("device", "--device"),
                ("pid", "--pid"),
                ("start_ns", "--start-ns"),
                ("end_ns", "--end-ns"),
            ):
                value = getattr(args, field)
                if value is not None:
                    analysis += [option, str(value)]
            text = run.command(analysis, "timeline-analysis", timeout=run.args.timeout)
            result["timeline"] = str(timeline)
            result["timeline_summary"] = text.strip()
            run.artifact(timeline)
        else:
            metrics = core_compute_metrics(tables / "metrics.csv")
            save(run.directory / "selected-metrics.json", metrics)
            run.artifact(run.directory / "selected-metrics.json")
            result.update(metrics)
        if args.hlo_descriptor_set:
            result["hlo"] = index_dumps(run, args)
            correlate_capture(run, args, result)
        run.metadata["status"] = "succeeded"
    except Exception as exc:
        exit_code = getattr(exc, "code", 1)
        run.metadata.update(status="failed", error=str(exc))
        result["error"] = str(exc)
        if (run.directory / "hlo-dumps").is_dir():
            result["hlo_recovery"] = (
                "Inspect retained context and dump directories. Index any retained optimized dumps with profile.py index without another capture; compilation caching or dump filters may leave no optimized modules."
            )
    except KeyboardInterrupt:
        exit_code = 130
        run.metadata.update(status="interrupted", error="Interrupted")
    finally:
        contexts = captured_contexts(run.directory)
        if contexts:
            result["effective_workload_contexts"] = [str(path) for path in contexts]
            ordinary = run.directory / "workload-context.json"
            if ordinary.is_file():
                result["effective_workload_context"] = str(ordinary)
        run.metadata["finished_utc"] = nsight.utc_now()
        run.metadata["result"] = result
        run.save()
    output = (
        compact_compute_result(run, result)
        if args.action == "compute" and run.metadata["status"] == "succeeded"
        else {
            "status": run.metadata["status"],
            "manifest": str(run.directory / "manifest.json"),
            **result,
        }
    )
    print(json.dumps(output, indent=2))
    return exit_code


def launch(args):
    if "jax" in sys.modules:
        raise nsight.Failure("Launch must begin before importing JAX")
    source = Path(args.script).resolve() if args.script else None
    if source and not source.is_file():
        raise nsight.Failure("Python workload is missing: " + str(source))
    context_path = Path(args.context)
    if args.process_instance:
        context_path = context_path.with_name(
            context_path.stem + f".{os.getpid()}" + context_path.suffix
        )
    ownership = None
    if args.hlo_directory:
        directory = Path(args.hlo_directory).resolve()
        if args.process_instance:
            directory = directory / str(os.getpid())
        flags = os.environ.get("XLA_FLAGS", "")
        tokens = shlex.split(flags)
        if any(t == "--xla_dump_to" or t.startswith("--xla_dump_to=") for t in tokens):
            raise nsight.Failure(
                "Inherited XLA_FLAGS already select an HLO dump directory; retain or explicitly reconcile it"
            )
        ownership_flag = "--xla_dump_hlo_to_subfolder"
        if any(
            t.startswith(ownership_flag)
            and t
            not in (ownership_flag, ownership_flag + "=true", ownership_flag + "=1")
            for t in tokens
        ):
            raise nsight.Failure(
                "Managed HLO ownership needs --xla_dump_hlo_to_subfolder=true; reconcile conflicting inherited settings"
            )
        directory.mkdir(parents=True, exist_ok=False)
        os.environ["XLA_FLAGS"] = (
            flags
            + " --xla_dump_to="
            + shlex.quote(str(directory))
            + " --xla_dump_hlo_as_proto --xla_dump_hlo_to_subfolder=true"
        )
        ownership = begin_dump_ownership(directory)
    context = run_context.record_context(
        context_path,
        run_id=args.run_id,
        role=args.role,
        source_paths=[source] if source else [],
    )
    if ownership is not None:
        context["hlo_dump_ownership"] = dict(ownership)
        write_context_update(context_path, context)
    arguments = list(args.arguments)
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    # Keep imported workload modules and package initializers read-only in both
    # script and -m launches. This setting belongs to this process and is always
    # restored, including when application execution raises or exits.
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if source:
            sys.argv = [args.script, *arguments]
            sys.path[0] = str(source.parent)
            spec = importlib.util.spec_from_file_location("__main__", source)
            module = importlib.util.module_from_spec(spec)
            module.__spec__ = None
            module.__package__ = None
            module.__cached__ = None
            sys.modules["__main__"] = module
            spec.loader.exec_module(module)
        else:
            sys.argv = [args.module, *arguments]
            sys.path[0] = str(Path.cwd())
            runpy.run_module(args.module, run_name="__main__", alter_sys=True)
    finally:
        sys.dont_write_bytecode = previous_bytecode
        # Fork children inherit this frame; they must never finalize or replace
        # the parent's context. Their durable pre-fork marker withholds proof.
        if ownership is not None and os.getpid() == ownership["process_id"]:
            ownership.update(
                status="finalized",
                finalized_process_id=os.getpid(),
                finalized_utc=nsight.utc_now(),
            )
            context["hlo_dump_ownership"] = dict(ownership)
            try:
                write_context_update(context_path, context)
            except OSError as exc:
                # Initial state remains pending: source attribution fails closed
                # without replacing the workload's original outcome.
                print(
                    "profile: HLO ownership finalization unavailable: " + str(exc),
                    file=sys.stderr,
                )
    return 0


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = p.add_subparsers(dest="action", required=True)
    for name in ("systems", "compute"):
        c = commands.add_parser(
            name, help="Capture, export and summarize " + name + " evidence"
        )
        c.add_argument("--output", required=True, help="New output directory")
        c.add_argument(
            "--timeout",
            type=nsight.positive,
            default=600,
            help="Per-native-command seconds; not a task time limit",
        )
        c.add_argument(
            "--hlo-descriptor-set",
            help="Optional producer-compatible descriptor; dumps and indexes captured-process optimized HLO",
        )
        c.add_argument(
            "--hlo-message-type",
            choices=HLO_MESSAGE_TYPES,
            help="Optional envelope override; controlled --xla_dump_hlo_as_proto defaults to xla.HloProto",
        )
        if name == "systems":
            c.add_argument(
                "--steps",
                type=nsight.count,
                help="Completed logical updates in the selected window",
            )
            c.add_argument("--device", type=int, help="Analysis selector: device ID")
            c.add_argument(
                "--pid", type=int, help="Analysis selector: captured OS process ID"
            )
            c.add_argument(
                "--start-ns",
                type=int,
                help="Analysis window start in export nanoseconds",
            )
            c.add_argument(
                "--end-ns", type=int, help="Analysis window end in export nanoseconds"
            )
            c.add_argument(
                "--capture-range",
                choices=("cudaProfilerApi", "nvtx", "none"),
                default="cudaProfilerApi",
                help="Capture window: the program's cudaProfilerStart/Stop calls (default), an NVTX range, "
                "or the whole process bounded by --timeout",
            )
            c.add_argument(
                "--nvtx-range", help="NVTX range NAME@DOMAIN for --capture-range nvtx"
            )
            c.add_argument(
                "--graph",
                choices=("graph", "node"),
                default="node",
                help="nsys --cuda-graph-trace granularity (default: node)",
            )
            c.add_argument(
                "--trace",
                default="cuda,nvtx,osrt",
                help="nsys --trace value (default: cuda,nvtx,osrt)",
            )
        else:
            c.add_argument(
                "--kernel-name", help="Exact native kernel name observed in Systems"
            )
            c.add_argument("--kernel-id")
            c.add_argument("--nvtx-include")
            c.add_argument(
                "--kernel-name-base",
                choices=("demangled", "function", "mangled"),
                default="demangled",
            )
            c.add_argument(
                "--launch-count",
                type=nsight.count,
                default=1,
                help="Launches to profile (default: 1)",
            )
            c.add_argument(
                "--launch-skip",
                type=nsight.skip_count,
                default=0,
                help="Matching launches to skip first (default: 0)",
            )
            c.add_argument("--profiler-api", action="store_true")
            metric = c.add_mutually_exclusive_group()
            metric.add_argument("--set", dest="metric_set")
            metric.add_argument("--section", action="append")
            metric.add_argument("--metrics")
            for control in ("clock-control", "cache-control", "replay-mode"):
                c.add_argument("--" + control)
        c.add_argument("command", nargs=argparse.REMAINDER)
    c = commands.add_parser(
        "launch", help="Run a Python workload with a pre-JAX context record"
    )
    c.add_argument(
        "--context", required=True, help="New context JSON in an existing directory"
    )
    c.add_argument("--run-id", required=True)
    c.add_argument("--role", default="benchmark")
    c.add_argument(
        "--process-instance",
        action="store_true",
        help="Use PID-specific context filenames and HLO subdirectories for application replay",
    )
    source = c.add_mutually_exclusive_group(required=True)
    source.add_argument("--script")
    source.add_argument("--module")
    c.add_argument("--hlo-directory")
    c.add_argument("arguments", nargs=argparse.REMAINDER)
    commands.add_parser(
        "triage",
        help="Fingerprint the inputs and print what each one says (start here)",
    )
    commands.add_parser(
        "analyze", help="Analyze an existing Systems SQLite export or nsys stats CSV"
    )
    commands.add_parser(
        "source", help="Query scoped HLO/source metadata without writing a parser"
    )
    commands.add_parser(
        "correlate",
        help="Join retained native annotations and capture-matched HLO source evidence",
    )
    commands.add_parser(
        "hlo-inventory",
        help="List custom calls, fusions and collectives in optimized HLO text dumps",
    )
    commands.add_parser(
        "check-report", help="Check report.md and write findings.json from its tables"
    )
    c = commands.add_parser(
        "index",
        help="Index retained captured-process HLO dumps without another GPU run",
    )
    c.add_argument(
        "--capture",
        required=True,
        help="Existing profile output containing hlo-dumps and workload-context.json",
    )
    c.add_argument("--output", required=True, help="New index output directory")
    c.add_argument("--hlo-descriptor-set", required=True)
    c.add_argument("--hlo-message-type", required=True, choices=HLO_MESSAGE_TYPES)
    return p


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in (
        "analyze",
        "source",
        "correlate",
        "hlo-inventory",
        "check-report",
        "triage",
    ):
        module_name = {
            "analyze": "analyze_systems",
            "source": "source_query",
            "correlate": "correlate_sources",
            "hlo-inventory": "hlo_inventory",
            "check-report": "report_check",
            "triage": "triage",
        }[arguments[0]]
        if arguments[0] == "analyze" and any(
            value.lower().endswith(".csv") for value in arguments[1:2]
        ):
            module_name = "trace_csv"
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            return helper(module_name).main(arguments[1:])
        finally:
            sys.dont_write_bytecode = previous
    try:
        args = parser().parse_args(arguments)
        if args.action == "index":
            run = nsight.Run(
                SimpleNamespace(
                    output=args.output,
                    action="index-captured-hlo",
                    timeout=60,
                    dry_run=False,
                )
            )
            try:
                result = index_dumps(run, args, capture_directory=args.capture)
                run.metadata.update(status="succeeded", result=result)
                print(json.dumps(result, indent=2))
                return 0
            except Exception as exc:
                run.metadata.update(status="failed", error=str(exc))
                print("error: " + str(exc), file=sys.stderr)
                return 1
            finally:
                run.metadata["finished_utc"] = nsight.utc_now()
                run.save()
        return launch(args) if args.action == "launch" else collect(args)
    except (nsight.Failure, OSError, ValueError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        return getattr(exc, "code", 1)


if __name__ == "__main__":
    sys.exit(main())
