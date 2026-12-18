#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export an existing compiled executable's HLO and index structured source metadata.

Export needs only Python's standard library. Indexing additionally needs protobuf
and a compatible, complete XLA FileDescriptorSet supplied by the caller.
"""

import argparse
import base64
from contextlib import contextmanager
import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys


MESSAGE_TYPES = ("xla.HloModuleProto", "xla.HloProto", "xla.HloSnapshot")
INDEXED_INSTRUCTION_FIELDS = frozenset(
    (
        "id",
        "name",
        "opcode",
        "metadata",
        "custom_call_target",
        "operand_ids",
        "control_predecessor_ids",
        "called_computation_ids",
    )
)
MAX_INLINE_LITERAL_BYTES = 2048


class Failure(Exception):
    """An actionable capability, artifact, or structural error."""


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@contextmanager
def operation(output, action):
    directory = Path(output).expanduser().absolute()
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise Failure(f"Output directory already exists: {directory}") from exc
    record = {
        "schema_version": 1,
        "action": action,
        "status": "running",
        "started_utc": utc_now(),
        "output_directory": str(directory),
        "artifacts": [],
    }
    save_json(directory / "manifest.json", record)
    try:
        yield directory, record
        record["status"] = "succeeded"
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = str(exc)
        if isinstance(exc, Failure):
            raise
        raise Failure(str(exc)) from exc
    finally:
        if record["status"] == "running":
            record["status"] = "interrupted"
        record["finished_utc"] = utc_now()
        save_json(directory / "manifest.json", record)


def producer_versions():
    distributions = {}
    runtime = {}
    for name in ("jax", "jaxlib"):
        try:
            distributions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            distributions[name] = None
        module = sys.modules.get(name)
        runtime[name] = getattr(module, "__version__", None) if module else None
    return {
        "python": sys.version.split()[0],
        "distribution_versions": distributions,
        "already_imported_runtime_versions": runtime,
    }


def export_executable(compiled, output_dir, *, capture_id, context=None):
    """Serialize HLO from this existing compiled object without recompiling it.

    Execute this same object in the measured target. The manifest records the
    caller's capture association; GPU-event correlation still requires Nsight
    launch/Thunk evidence. Context should identify source/configuration/schema.
    """
    with operation(output_dir, "export-executable") as (directory, record):
        if not isinstance(capture_id, str) or not capture_id.strip():
            raise Failure(
                "capture_id must be a nonempty string identifying this capture run"
            )
        if context is not None and not isinstance(context, dict):
            raise Failure("context must be a JSON object")
        record.update(
            {
                "origin": "runtime_executable",
                "capture_id": capture_id,
                "process_id": os.getpid(),
                "producer": producer_versions(),
                "context": json.loads(json.dumps(context or {}, allow_nan=False)),
                "correlation_required": True,
                "modules": [],
            }
        )
        try:
            runtime = compiled.runtime_executable()
            modules = runtime.hlo_modules()
        except (AttributeError, TypeError, RuntimeError) as exc:
            raise Failure(
                "This compiled executable cannot expose runtime HLO modules; "
                "retain readable HLO and native Thunk/source evidence instead"
            ) from exc
        for index, module in enumerate(modules):
            try:
                data = module.as_serialized_hlo_module_proto()
            except (AttributeError, TypeError, RuntimeError) as exc:
                raise Failure(
                    "Runtime HLO serialization is unavailable in this JAX/XLA build; "
                    "retain readable HLO and native source evidence"
                ) from exc
            if not isinstance(data, bytes) or not data:
                raise Failure("Runtime HLO serialization returned no protobuf bytes")
            name = f"module-{index:04d}.hlo.pb"
            (directory / name).write_bytes(data)
            artifact = {
                "path": name,
                "sha256": digest(data),
                "size_bytes": len(data),
                "message_type": "xla.HloModuleProto",
                "ordinal": index,
            }
            record["modules"].append(artifact)
            record["artifacts"].append(dict(artifact))
        if not record["modules"]:
            raise Failure("The runtime executable exposed no HLO modules")
    return record


def protobuf_tools():
    try:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    except ImportError as exc:
        raise Failure(
            "Structured indexing needs the optional 'protobuf' Python package and "
            "a compatible XLA descriptor set. Use readable HLO and native "
            "Thunk/source metadata when those capabilities are unavailable."
        ) from exc
    return descriptor_pb2, descriptor_pool, message_factory


def load_schema(path):
    descriptor_pb2, descriptor_pool, message_factory = protobuf_tools()
    path = Path(path).expanduser().resolve()
    data = path.read_bytes()
    files = descriptor_pb2.FileDescriptorSet.FromString(data)
    if not files.file:
        raise Failure(
            "Descriptor set is empty; generate it with protoc --include_imports"
        )
    pool = descriptor_pool.DescriptorPool()
    pending = {item.name: item for item in files.file}
    if len(pending) != len(files.file):
        raise Failure("Descriptor set contains duplicate file names")
    while pending:
        ready = [
            name
            for name, item in pending.items()
            if all(dependency not in pending for dependency in item.dependency)
        ]
        if not ready:
            raise Failure("Descriptor dependencies contain a cycle")
        for name in ready:
            try:
                pool.AddSerializedFile(pending[name].SerializeToString())
            except (TypeError, ValueError) as exc:
                raise Failure(
                    "Cannot load XLA descriptors; include all matching imports "
                    f"with protoc --include_imports ({name}: {exc})"
                ) from exc
            del pending[name]

    def message_class(name):
        try:
            descriptor = pool.FindMessageTypeByName(name)
        except KeyError as exc:
            raise Failure(f"Descriptor set does not define {name}") from exc
        if hasattr(message_factory, "GetMessageClass"):
            return message_factory.GetMessageClass(descriptor)
        return message_factory.MessageFactory(pool).GetPrototype(descriptor)

    def require(descriptor, name, number, field_type, repeated=False, target=None):
        field = descriptor.fields_by_name.get(name)
        actual_repeated = getattr(field, "is_repeated", None) if field else None
        if field is not None and actual_repeated is None:
            actual_repeated = field.label == 3
        if (
            field is None
            or field.number != number
            or field.type != field_type
            or actual_repeated != repeated
            or (
                target
                and (
                    field.message_type is None or field.message_type.full_name != target
                )
            )
        ):
            raise Failure(
                f"Incompatible XLA descriptor: {descriptor.full_name}.{name}; "
                "use a descriptor set matching the HLO-producing build"
            )
        return field.message_type

    module = message_class("xla.HloModuleProto").DESCRIPTOR
    require(module, "name", 1, 9)
    require(module, "id", 5, 3)
    require(module, "entry_computation_id", 6, 3)
    computation = require(
        module, "computations", 3, 11, True, "xla.HloComputationProto"
    )
    require(computation, "name", 1, 9)
    require(computation, "id", 5, 3)
    require(computation, "root_id", 6, 3)
    instruction = require(
        computation, "instructions", 2, 11, True, "xla.HloInstructionProto"
    )
    for name, number, kind, repeated in (
        ("name", 1, 9, False),
        ("opcode", 2, 9, False),
        ("id", 35, 3, False),
        ("operand_ids", 36, 3, True),
        ("control_predecessor_ids", 37, 3, True),
        ("called_computation_ids", 38, 3, True),
    ):
        require(instruction, name, number, kind, repeated)
    metadata = require(instruction, "metadata", 7, 11, target="xla.OpMetadata")
    require(metadata, "op_name", 2, 9)
    require(metadata, "source_file", 3, 9)
    require(metadata, "source_line", 4, 5)
    if "stack_frame_id" in metadata.fields_by_name:
        require(metadata, "stack_frame_id", 15, 5)
    if "stack_frame_index" in module.fields_by_name:
        stacks = require(
            module, "stack_frame_index", 17, 11, target="xla.StackFrameIndexProto"
        )
        require(stacks, "file_names", 1, 9, True)
        require(stacks, "function_names", 2, 9, True)
        location = require(stacks, "file_locations", 3, 11, True)
        frame = require(stacks, "stack_frames", 4, 11, True)
        for name, number in (
            ("file_name_id", 1),
            ("function_name_id", 2),
            ("line", 3),
            ("column", 4),
            ("end_line", 5),
            ("end_column", 6),
        ):
            # Older producers can omit end positions while retaining useful stacks.
            if name in location.fields_by_name or name in (
                "file_name_id",
                "function_name_id",
                "line",
            ):
                require(location, name, number, 5)
        require(frame, "file_location_id", 1, 5)
        require(frame, "parent_frame_id", 2, 5)
    return {
        "message_class": message_class,
        "pool": pool,
        "descriptor_set": {"path": str(path), "sha256": digest(data)},
        "has_stack_frame_index": "stack_frame_index" in module.fields_by_name,
        "has_stack_frame_id": "stack_frame_id" in metadata.fields_by_name,
    }


def as_dict(message, schema, warnings=None, *, omit_fields=None):
    """Preserve known fields; omit_fields applies only to this message level."""
    omit_fields = set(omit_fields or ())
    if message.DESCRIPTOR.full_name == "google.protobuf.Any":
        if warnings is not None:
            warnings.append(
                f"opaque Any preserved without decoding: {message.type_url}"
            )
        result = {"encoding": "opaque-google.protobuf.Any-base64"}
        if "type_url" not in omit_fields:
            result["type_url"] = message.type_url
        if "value" not in omit_fields:
            result["value"] = base64.b64encode(message.value).decode("ascii")
        return result

    def value_to_json(field, value):
        if field.type in (10, 11):  # Message/group fields.
            return as_dict(value, schema, warnings)
        if field.type == 12:
            return base64.b64encode(value).decode("ascii")
        if field.type == 14:
            known = field.enum_type.values_by_number.get(value)
            return known.name if known else value
        if field.type in (3, 4, 6, 16, 18):
            return str(value)  # ProtoJSON preserves 64-bit integers as strings.
        if field.type in (1, 2) and not math.isfinite(value):
            return (
                "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
            )
        return value

    result = {}
    for field, value in message.ListFields():
        if field.name in omit_fields:
            continue
        repeated = getattr(field, "is_repeated", None)
        if repeated is None:
            repeated = field.label == 3
        if (
            repeated
            and field.message_type is not None
            and field.message_type.GetOptions().map_entry
        ):
            mapped = field.message_type.fields_by_name["value"]
            result[field.name] = {
                str(key).lower() if isinstance(key, bool) else str(key): value_to_json(
                    mapped, item
                )
                for key, item in value.items()
            }
        elif repeated:
            result[field.name] = [value_to_json(field, item) for item in value]
        else:
            result[field.name] = value_to_json(field, value)
    return result


def instruction_attributes(instruction, schema, artifact, warnings):
    """Reflect op-specific fields, keeping large literal payloads in the proto."""
    omit = set(INDEXED_INSTRUCTION_FIELDS)
    omitted = {}
    for field, value in instruction.ListFields():
        if (
            field.name in omit
            or field.message_type is None
            or field.message_type.full_name != "xla.LiteralProto"
        ):
            continue
        repeated = getattr(field, "is_repeated", None)
        if repeated is None:
            repeated = field.label == 3
        size = sum(item.ByteSize() for item in value) if repeated else value.ByteSize()
        if size > MAX_INLINE_LITERAL_BYTES:
            omit.add(field.name)
            omitted[field.name] = {
                "reason": "literal payload exceeds inline byte limit",
                "protobuf_type": field.message_type.full_name,
                "serialized_size_bytes": size,
                "inline_limit_bytes": MAX_INLINE_LITERAL_BYTES,
                "original_artifact": dict(artifact),
            }
            warnings.append(
                f"{field.name}: {size}-byte literal omitted; original protobuf artifact retained"
            )
    populated = {field.name for field, _ in instruction.ListFields()}
    defaults = {}
    for field in instruction.DESCRIPTOR.fields:
        repeated = getattr(field, "is_repeated", None)
        if repeated is None:
            repeated = field.label == 3
        if (
            field.name not in omit
            and field.name not in populated
            and field.type == 14
            and not repeated
        ):
            value = field.default_value
            enum = field.enum_type.values_by_number.get(value)
            defaults[field.name] = {
                "value": enum.name if enum else value,
                "number": value,
                "enum_type": field.enum_type.full_name,
                "presence": "unpopulated descriptor default",
            }
    return as_dict(instruction, schema, warnings, omit_fields=omit), omitted, defaults


def has_field(message, name):
    return name in message.DESCRIPTOR.fields_by_name


def stack_index(module, schema, warnings):
    """Resolve one-based frame/location/string indices while keeping parent links."""
    if not has_field(module, "stack_frame_index"):
        return {}, [], {}
    index = module.stack_frame_index
    needed = ("file_names", "function_names", "file_locations", "stack_frames")
    if not all(has_field(index, name) for name in needed):
        raise Failure(
            "Unsupported stack_frame_index structure in the supplied XLA descriptors"
        )

    def lookup(values, identity, label, missing):
        if 0 < identity <= len(values):
            return values[identity - 1]
        if identity:
            missing.append(f"unresolved {label} {identity}")
        return None

    frames = []
    for position, frame in enumerate(index.stack_frames, 1):
        missing = []
        location_id = frame.file_location_id
        location = lookup(index.file_locations, location_id, "file location", missing)
        resolved = None
        if location is not None:
            resolved = {
                "file_name": lookup(
                    index.file_names, location.file_name_id, "file name", missing
                ),
                "function_name": lookup(
                    index.function_names,
                    location.function_name_id,
                    "function name",
                    missing,
                ),
            }
            for name in ("line", "column", "end_line", "end_column"):
                if has_field(location, name):
                    resolved[name] = getattr(location, name)
        elif not location_id:
            missing.append("unset file location")
        frames.append(
            {
                "id": position,
                "parent_frame_id": frame.parent_frame_id,
                "file_location_id": location_id,
                "location": resolved,
                "warnings": missing,
            }
        )
    statuses = {}
    for frame_id in range(1, len(frames) + 1):
        current, path, visited = frame_id, [], set()
        while current and current not in statuses and current not in visited:
            if not 0 < current <= len(frames):
                break
            visited.add(current)
            path.append(current)
            current = frames[current - 1]["parent_frame_id"]
        tail = (
            statuses[current]
            if current in statuses
            else "complete"
            if current == 0
            else "cycle"
            if current in visited
            else "unresolved"
        )
        for identity in reversed(path):
            frame = frames[identity - 1]
            if frame["warnings"] and tail == "complete":
                tail = "unresolved"
            statuses[identity] = tail
    for frame in frames:
        frame["stack_status"] = statuses[frame["id"]]
        if frame["stack_status"] != "complete":
            warnings.append(f"stack frame {frame['id']}: {frame['stack_status']}")
    return as_dict(index, schema), frames, statuses


def index_module(module, schema, artifact):
    """Represent all computations and edges without assuming an opcode/callee role."""
    warnings, computations, edges = [], [], []
    by_id = {}
    for computation in module.computations:
        if computation.id in by_id:
            raise Failure(
                f"Duplicate computation ID {computation.id} in module {module.name!r}"
            )
        by_id[computation.id] = computation
    if not by_id or module.entry_computation_id not in by_id:
        raise Failure(
            "HLO module has no resolvable entry computation; check its message type and schema"
        )
    raw_stacks, resolved_stacks, stack_statuses = stack_index(module, schema, warnings)
    adjacency = {identity: set() for identity in by_id}
    for computation in module.computations:
        identities = {instruction.id for instruction in computation.instructions}
        if len(identities) != len(computation.instructions):
            raise Failure(f"Duplicate instruction ID in computation {computation.id}")
        if computation.root_id not in identities:
            warnings.append(
                f"computation {computation.id}: unresolved root instruction {computation.root_id}"
            )
        instructions = []
        for instruction in computation.instructions:
            local = []
            metadata = instruction.metadata
            direct = {}
            for name in (
                "source_file",
                "source_line",
                "source_end_line",
                "source_column",
                "source_end_column",
            ):
                if has_field(metadata, name) and getattr(metadata, name):
                    direct[name] = getattr(metadata, name)
            frame_id = (
                metadata.stack_frame_id if has_field(metadata, "stack_frame_id") else 0
            )
            frame_status = (
                stack_statuses.get(frame_id, "unresolved") if frame_id else "absent"
            )
            if frame_status not in ("complete", "absent"):
                local.append(f"stack frame {frame_id}: {frame_status}")
            if has_field(metadata, "metadata_payload") and metadata.HasField(
                "metadata_payload"
            ):
                local.append(
                    "metadata_payload preserved as encoded metadata; its payload is not interpreted"
                )
            for name in ("operand_ids", "control_predecessor_ids"):
                for target in getattr(instruction, name):
                    if target not in identities:
                        local.append(f"unresolved {name} instruction {target}")
            called = list(instruction.called_computation_ids)
            for ordinal, target in enumerate(called):
                found = target in by_id
                edges.append(
                    {
                        "caller_computation_id": computation.id,
                        "caller_instruction_id": instruction.id,
                        "callee_computation_id": target,
                        "callee_ordinal": ordinal,
                        "resolved": found,
                    }
                )
                if found:
                    adjacency[computation.id].add(target)
                else:
                    local.append(f"unresolved called computation {target}")
            attributes, omitted_attributes, attribute_defaults = instruction_attributes(
                instruction, schema, artifact, local
            )
            instructions.append(
                {
                    "id": instruction.id,
                    "name": instruction.name,
                    "opcode": instruction.opcode,
                    "metadata": as_dict(metadata, schema, local),
                    "attributes": attributes,
                    "omitted_attributes": omitted_attributes,
                    "attribute_defaults": attribute_defaults,
                    "custom_call_target": (
                        instruction.custom_call_target
                        if has_field(instruction, "custom_call_target")
                        else None
                    ),
                    "direct_source": direct or None,
                    "stack_frame_id": frame_id,
                    "stack_status": frame_status,
                    "operand_ids": list(instruction.operand_ids),
                    "control_predecessor_ids": list(
                        instruction.control_predecessor_ids
                    ),
                    "called_computation_ids": called,
                    "warnings": local,
                }
            )
        computations.append(
            {
                "id": computation.id,
                "name": computation.name,
                "root_id": computation.root_id,
                "instructions": instructions,
            }
        )
    reachable, pending = set(), [module.entry_computation_id]
    while pending:
        identity = pending.pop()
        if identity in reachable:
            continue
        reachable.add(identity)
        pending.extend(adjacency[identity] - reachable)
    # Kahn's algorithm detects cycles without recursive graph expansion.
    indegree = {identity: 0 for identity in by_id}
    for targets in adjacency.values():
        for target in targets:
            indegree[target] += 1
    pending = [identity for identity, degree in indegree.items() if degree == 0]
    visited = 0
    while pending:
        identity = pending.pop()
        visited += 1
        for target in adjacency[identity]:
            indegree[target] -= 1
            if indegree[target] == 0:
                pending.append(target)
    cyclic = visited != len(by_id)
    if cyclic:
        warnings.append(
            "call graph contains a cycle; edges retained without recursive expansion"
        )
    for computation in computations:
        computation["reachable_from_entry"] = computation["id"] in reachable
    return {
        "id": module.id,
        "name": module.name,
        "entry_computation_id": module.entry_computation_id,
        "artifact": artifact,
        "computations": computations,
        "call_edges": edges,
        "call_graph_contains_cycle": cyclic,
        "stack_frame_index": raw_stacks,
        "instruction_attribute_semantics": {
            "attributes": "Populated fields known to the supplied descriptor; missing fields can be unset/default, not proof that an operation lacks the property",
            "attribute_defaults": "Unpopulated singular enum descriptor defaults, independent of opcode relevance; not evidence of explicit field presence",
            "omitted_attributes": "Large literal payloads stay in their referenced original protobuf artifacts",
        },
        "resolved_stack_frames": resolved_stacks,
        "warnings": warnings,
    }


def parse_module(data, message_type, schema):
    if message_type not in MESSAGE_TYPES:
        raise Failure(
            "Specify the artifact's actual HLO message type; automatic wire-format guessing is unsupported"
        )
    parsed = schema["message_class"](message_type).FromString(data)
    if message_type == "xla.HloProto":
        return parsed.hlo_module
    if message_type == "xla.HloSnapshot":
        return parsed.hlo.hlo_module
    return parsed


def index_sources(
    *,
    output,
    descriptor_set,
    manifest=None,
    capture_id=None,
    proto=None,
    message_type=None,
):
    with operation(output, "index-hlo-sources") as (directory, record):
        if bool(manifest) == bool(proto):
            raise Failure("Choose exactly one export --manifest or standalone --proto")
        schema = load_schema(descriptor_set)
        inputs = []
        if manifest:
            if not capture_id:
                raise Failure(
                    "--capture-id is required with --manifest to check the capture association"
                )
            if message_type:
                raise Failure(
                    "Export manifests declare each module's message type; omit --message-type"
                )
            path = Path(manifest).expanduser().resolve()
            raw = path.read_bytes()
            exported = json.loads(raw)
            if (
                not isinstance(exported, dict)
                or exported.get("schema_version") != 1
                or exported.get("action") != "export-executable"
                or exported.get("status") != "succeeded"
                or exported.get("origin") != "runtime_executable"
            ):
                raise Failure(
                    "Expected a successful version-1 runtime-executable export manifest"
                )
            if exported.get("capture_id") != capture_id:
                raise Failure(
                    "Capture identity mismatch between --capture-id and the HLO export manifest"
                )
            modules = exported.get("modules")
            if not isinstance(modules, list) or not modules:
                raise Failure("Export manifest contains no modules")
            seen = set()
            for artifact in modules:
                relative = Path(artifact["path"])
                target = (path.parent / relative).resolve()
                if (
                    relative.is_absolute()
                    or not target.is_relative_to(path.parent)
                    or target in seen
                ):
                    raise Failure(
                        "Export module paths must be unique and stay inside the manifest directory"
                    )
                seen.add(target)
                data = target.read_bytes()
                if (
                    digest(data) != artifact["sha256"]
                    or len(data) != artifact["size_bytes"]
                ):
                    raise Failure(f"Export artifact identity mismatch: {relative}")
                inputs.append((data, dict(artifact)))
            provenance = {
                key: exported.get(key)
                for key in ("origin", "capture_id", "process_id", "producer", "context")
            }
            provenance.update(
                {
                    "export_manifest": str(path),
                    "export_manifest_sha256": digest(raw),
                    "artifact_association": "capture-label-and-artifact-hashes-checked",
                }
            )
        else:
            if not message_type:
                raise Failure("Standalone --proto requires explicit --message-type")
            path = Path(proto).expanduser().resolve()
            data = path.read_bytes()
            inputs.append(
                (
                    data,
                    {
                        "path": str(path),
                        "sha256": digest(data),
                        "size_bytes": len(data),
                        "message_type": message_type,
                        "ordinal": 0,
                    },
                )
            )
            provenance = {
                "origin": "external_proto",
                "capture_id": capture_id,
                "process_id": None,
                "artifact_association": "unverified-external-artifact",
            }
        provenance["descriptor_set"] = schema["descriptor_set"]
        record["provenance"] = provenance
        result = {
            "schema_version": 1,
            "kind": "hlo_source_index",
            "correlation_required": True,
            "provenance": provenance,
            "schema_capabilities": {
                "stack_frame_index": schema["has_stack_frame_index"],
                "stack_frame_id": schema["has_stack_frame_id"],
            },
            "modules": [
                index_module(
                    parse_module(data, item["message_type"], schema), schema, item
                )
                for data, item in inputs
            ],
            "limitations": [
                "Names and capture labels do not prove a GPU-event or binary identity; correlate native launch/Thunk evidence.",
                "Schema field checks do not prove producer/schema revision compatibility; retain the matching build identity.",
                "Only fields known to the supplied descriptors are indexed; original protobuf artifacts remain authoritative.",
            ],
        }
        save_json(directory / "source-index.json", result)
        raw = (directory / "source-index.json").read_bytes()
        record["artifacts"].append(
            {"path": "source-index.json", "sha256": digest(raw), "size_bytes": len(raw)}
        )
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="action", required=True)
    index = commands.add_parser(
        "index", help="Index HLO graph/source fields using compatible XLA descriptors."
    )
    source = index.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--manifest",
        help="Manifest from export_executable in the captured target process.",
    )
    source.add_argument(
        "--proto",
        help="Standalone protobuf; its capture association remains unverified.",
    )
    index.add_argument(
        "--message-type",
        choices=MESSAGE_TYPES,
        help="Required for a standalone protobuf.",
    )
    index.add_argument(
        "--capture-id", help="Expected capture label; required with an export manifest."
    )
    index.add_argument(
        "--descriptor-set",
        required=True,
        help="Compatible XLA FileDescriptorSet including all imports.",
    )
    index.add_argument(
        "--output",
        required=True,
        help="New directory for index and finalized manifest.",
    )
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        index_sources(
            output=args.output,
            descriptor_set=args.descriptor_set,
            manifest=args.manifest,
            capture_id=args.capture_id,
            proto=args.proto,
            message_type=args.message_type,
        )
        print(str(Path(args.output).expanduser().absolute() / "source-index.json"))
        return 0
    except (Failure, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
