#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inventory backends, fusions and collectives in optimized XLA HLO text dumps.

Reads *after_optimizations.txt files written with --xla_dump_to and --xla_dump_hlo_as_text,
selects modules by name and lists custom-call targets (for example cuBLAS, cuDNN or
Transformer Engine fused attention and Triton/Pallas kernels) with what each one is and the
kernel names to expect at run time, fusion kinds, backend-config kinds and collectives,
with line evidence and result shapes. This is a static inventory of the compiled program:
presence does not prove execution or measure cost. No JAX, protobuf or GPU is needed.
Modules are never chosen by file size. Prints a readable summary; --json prints the full JSON.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_EXAMPLES = 3
MODULE = re.compile(r"^HloModule\s+([^\s,]+)", re.MULTILINE)
CUSTOM_CALL = re.compile(r'custom_call_target="([^"]+)"')
FUSION_KIND = re.compile(r"\bkind=(k[A-Za-z]+)")
BACKEND_KIND = re.compile(r'"kind":"([^"]+)"')
OP_NAME = re.compile(r'op_name="([^"]*)"')
RESULT = re.compile(r"=\s*(.+?)\s+custom-call\(")
LAYOUT = re.compile(r"\{[0-9,:A-Za-z()*]*\}")
COLLECTIVE = re.compile(
    r"\b(all-reduce|all-gather|reduce-scatter|all-to-all|ragged-all-to-all|"
    r"collective-permute|collective-broadcast)(-start|-done)?\("
)
COLLECTIVE_RESULT = re.compile(
    r"=\s*(.+?)\s+(?:all-reduce|all-gather|reduce-scatter|all-to-all|ragged-all-to-all|"
    r"collective-permute|collective-broadcast)(?:-start)?\("
)
# Custom-call targets: what they are and which runtime kernels confirm them (names vary by version).
TARGETS = (
    (
        "__cublas$lt$matmul",
        "cuBLASLt GEMM, often with a fused epilogue",
        "nvjet_* or *gemm* kernels",
    ),
    ("__cublas$gemm", "cuBLAS GEMM", "nvjet_* or *gemm* kernels"),
    (
        "__cudnn$fmha",
        "cuDNN fused attention called from JAX (jax.nn.dot_product_attention, implementation='cudnn')",
        "cudnn_generated_*sdpa*flash* kernels",
    ),
    ("__cudnn$conv", "cuDNN convolution", "*fprop*, *dgrad* or *wgrad* kernels"),
    ("__cudnn$", "cuDNN call", "cudnn* kernels"),
    (
        "te_fused_attn",
        "Transformer Engine fused attention (cuDNN backend)",
        "cudnn_generated_*sdpa*flash* kernels",
    ),
    ("te_", "Transformer Engine operation", "Transformer Engine or cuBLAS kernels"),
    (
        "__gpu$xla.gpu.triton",
        "Pallas or Triton kernel; the op_name tells which function",
        "kernels named after the Pallas function",
    ),
    (
        "xla_ffi_python_gpu_callback",
        "host callback (jax.pure_callback, io_callback or jax.debug.print): a device-host round trip on every call",
        "device-to-host copies and synchronization around it",
    ),
    (
        "xla_ffi_partitioned_python_gpu_callback",
        "host callback (partitioned): a device-host round trip on every call",
        "device-to-host copies and synchronization around it",
    ),
    (
        "xla_buffer_python_gpu_callback",
        "host buffer callback: a device-host round trip on every call",
        "device-to-host copies and synchronization around it",
    ),
    ("MoveToHost", "host offload annotation", "device-to-host copies"),
    ("MoveToDevice", "host offload annotation", "host-to-device copies"),
)
BACKEND_KINDS = {
    "__triton_gemm": "XLA Triton GEMM fusion (gemm_fusion_dot* or triton_gemm* kernels)",
    "__triton": "XLA Triton fusion such as softmax or normalization",
    "__cudnn$fusion": "cuDNN fusion",
    "__dynamic_memcpy": "dynamic-slice copy",
    "__custom_fusion": "XLA custom fusion",
}
LIMITATIONS = [
    "Static inventory of the compiled program: presence does not prove that an operation executed, and counts are not costs.",
    "Associate the module with the profiled process and executable before attributing measured GPU time to it.",
    "HLO text syntax and backend names vary across XLA versions; confirm with kernel names in a capture.",
]


class Failure(Exception):
    pass


def describe(target):
    for prefix, meaning, runtime in TARGETS:
        if target.startswith(prefix):
            return meaning, runtime
    return "other custom call", "unknown"


def shape(text):
    return LAYOUT.sub("", text or "").replace(" ", "")[:160]


def discover(values):
    files = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            files.extend(
                sorted(p for p in path.rglob("*after_optimizations.txt") if p.is_file())
            )
        elif path.is_file():
            files.append(path)
        else:
            raise Failure("No such file or directory: " + value)
    if not files:
        raise Failure(
            "No *after_optimizations.txt files found; dump with --xla_dump_hlo_as_text"
        )
    return files


def inventory(path):
    data = path.read_bytes()
    if len(data) > MAX_FILE_BYTES:
        raise Failure("HLO file exceeds %d bytes: %s" % (MAX_FILE_BYTES, path))
    text = data.decode("utf-8", errors="replace")
    module = MODULE.search(text)
    custom_calls, fusion_kinds, backend_kinds, collectives, shapes = (
        {},
        Counter(),
        Counter(),
        Counter(),
        {},
    )
    lines = text.splitlines()
    for number, line in enumerate(lines, 1):
        for target in CUSTOM_CALL.findall(line):
            meaning, runtime = describe(target)
            entry = custom_calls.setdefault(
                target,
                {
                    "count": 0,
                    "meaning": meaning,
                    "runtime_kernels": runtime,
                    "examples": [],
                },
            )
            entry["count"] += 1
            if len(entry["examples"]) < MAX_EXAMPLES:
                name = OP_NAME.search(line)
                result = RESULT.search(line)
                entry["examples"].append(
                    {
                        "line": number,
                        "op_name": name.group(1)[:240] if name else None,
                        "result": shape(result.group(1)) if result else None,
                    }
                )
        fusion_kinds.update(FUSION_KIND.findall(line))
        backend_kinds.update(BACKEND_KIND.findall(line))
        for operation, phase in COLLECTIVE.findall(line):
            collectives[operation + phase] += 1
            if phase != "-done":
                result = COLLECTIVE_RESULT.search(line)
                if result:
                    key = operation + phase
                    shapes.setdefault(key, Counter())[shape(result.group(1))] += 1
    attention = {
        target: entry["count"]
        for target, entry in custom_calls.items()
        if target.startswith(("__cudnn$fmha", "te_fused_attn"))
    }
    pallas_attention = sum(
        1
        for target, entry in custom_calls.items()
        if target == "__gpu$xla.gpu.triton"
        for _ in range(entry["count"])
    )
    pallas_attention_named = sum(
        1
        for line in lines
        if "__gpu$xla.gpu.triton" in line
        and re.search(r"attention|mha|flash", line, re.IGNORECASE)
    )
    return {
        "file": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "lines": len(lines),
        "module": module.group(1) if module else None,
        "custom_calls": dict(
            sorted(custom_calls.items(), key=lambda item: (-item[1]["count"], item[0]))
        ),
        "fusion_kinds": dict(sorted(fusion_kinds.items())),
        "backend_config_kinds": dict(sorted(backend_kinds.items())),
        "collectives": dict(sorted(collectives.items())),
        "collective_result_shapes": {
            key: dict(counter.most_common(4)) for key, counter in sorted(shapes.items())
        },
        "attention": {
            "cudnn_or_transformer_engine_calls": attention,
            "pallas_triton_calls": pallas_attention,
            "pallas_triton_calls_named_like_attention": pallas_attention_named,
        },
    }


def run(paths, module_pattern=None):
    modules = [inventory(path) for path in discover(paths)]
    available = sorted({m["module"] for m in modules if m["module"]})
    selected = modules
    if module_pattern:
        try:
            pattern = re.compile(module_pattern)
        except re.error as exc:
            raise Failure("Invalid --module pattern: %s" % exc) from exc
        selected = [m for m in modules if m["module"] and pattern.search(m["module"])]
        if not selected:
            raise Failure(
                "No module name matches %r; available: %s"
                % (module_pattern, ", ".join(available) or "none")
            )
    return {
        "schema_version": 2,
        "artifact_type": "hlo_text_inventory",
        "selection": {
            "module_pattern": module_pattern,
            "basis": "module name match; never file size",
            "available_modules": available,
            "selected_files": len(selected),
        },
        "modules": selected,
        "limitations": LIMITATIONS,
    }


def tail(op_name, parts=4):
    if not op_name:
        return "no op_name"
    pieces = op_name.split("/")
    return ("…/" if len(pieces) > parts else "") + "/".join(pieces[-parts:])


def human(result):
    lines = []
    for module in result["modules"]:
        lines.append(
            "HLO module %s: %s (%d lines, sha256 %s...)"
            % (module["module"], module["file"], module["lines"], module["sha256"][:12])
        )
        if module["custom_calls"]:
            lines.append(
                "  Custom calls (count, what it is, kernels to expect at run time):"
            )
            for target, entry in module["custom_calls"].items():
                lines.append(
                    "    %-38s %4d  %s; %s"
                    % (
                        target,
                        entry["count"],
                        entry["meaning"],
                        entry["runtime_kernels"],
                    )
                )
                for example in entry["examples"][:2]:
                    lines.append(
                        "      line %d: %s -> %s"
                        % (
                            example["line"],
                            tail(example["op_name"]),
                            example["result"] or "?",
                        )
                    )
        else:
            lines.append("  Custom calls: none")
        attention = module["attention"]
        fused = attention["cudnn_or_transformer_engine_calls"]
        lines.append(
            "  Attention: cuDNN/Transformer Engine fused-attention calls %s; Pallas/Triton calls %d (%d with "
            "attention, mha or flash in the line)"
            % (
                ", ".join("%s %d" % item for item in fused.items()) or "none",
                attention["pallas_triton_calls"],
                attention["pallas_triton_calls_named_like_attention"],
            )
        )
        kinds = (
            ", ".join("%s %d" % item for item in module["fusion_kinds"].items())
            or "none"
        )
        configs = (
            ", ".join(
                "%s %d%s"
                % (
                    kind,
                    count,
                    " (" + BACKEND_KINDS[kind] + ")" if kind in BACKEND_KINDS else "",
                )
                for kind, count in module["backend_config_kinds"].items()
            )
            or "none"
        )
        lines.append("  Fusion kinds: %s" % kinds)
        lines.append("  Backend configs: %s" % configs)
        if module["collectives"]:
            lines.append(
                "  Collectives: "
                + ", ".join("%s %d" % item for item in module["collectives"].items())
            )
            for key, counter in module["collective_result_shapes"].items():
                lines.append(
                    "    %s result shapes: %s"
                    % (key, "; ".join("%s x%d" % item for item in counter.items()))
                )
        else:
            lines.append("  Collectives: none")
    lines.append(
        "Static inventory: presence is not execution or cost; confirm with kernel names in a capture."
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="HLO text files or dump directories (searched recursively)",
    )
    parser.add_argument(
        "--module",
        help="Regular expression matched against HloModule names, e.g. train_step",
    )
    parser.add_argument("--output", help="New JSON file for the full inventory")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full JSON instead of the readable summary",
    )
    args = parser.parse_args(argv)
    try:
        result = run(args.paths, args.module)
        text = json.dumps(result, indent=2) + "\n"
        if args.output:
            with open(args.output, "x", encoding="utf-8") as stream:
                stream.write(text)
    except (Failure, OSError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        return 1
    sys.stdout.write(text if args.json else human(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
