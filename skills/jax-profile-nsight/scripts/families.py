#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Name-based kernel families for GPU time breakdowns.

Kernel names are not a documented interface, so a family is a heuristic label for
reading a breakdown, never proof of a backend. The first matching rule wins.
"""

import bisect
import re

COMMUNICATION = re.compile(
    r"nccl|nvshmem|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|send_?recv|collective|cross_device",
    re.IGNORECASE,
)
RULES = (
    ("communication", COMMUNICATION),
    (
        "attention",
        re.compile(
            r"sdpa|fmha|flash_?(?:fwd|bwd|fprop|bprop|attn|attention)|attention|_mha|mha_|\bmha\b",
            re.IGNORECASE,
        ),
    ),
    (
        "autotuning",
        re.compile(r"redzone|autotun|xla_fp_comparison|DelayKernel", re.IGNORECASE),
    ),
    (
        "convolution",
        re.compile(
            r"implicit_?gemm|xmma_(?:fprop|dgrad|wgrad)|convolution|conv[123]d|cudnn.*conv(?!ert)",
            re.IGNORECASE,
        ),
    ),
    (
        "gemm",
        re.compile(
            r"nvjet|gemm|cublas|cutlass|xmma|matmul|wgmma|gemv|dot_general|_dot_|^dot",
            re.IGNORECASE,
        ),
    ),
    ("sort", re.compile(r"sort|cub::", re.IGNORECASE)),
    ("random", re.compile(r"threefry|philox|curand", re.IGNORECASE)),
    (
        "xla_fusion",
        re.compile(
            r"fusion|^loop_|^input_|^wrapped_|transpose|reduce|convert|concatenate|broadcast|"
            r"slice|scatter|gather|select|iota|copy|pad",
            re.IGNORECASE,
        ),
    ),
    ("triton", re.compile(r"triton", re.IGNORECASE)),
)
COLLECTIVES = (
    ("AllGather", re.compile(r"all_?gather", re.IGNORECASE)),
    ("ReduceScatter", re.compile(r"reduce_?scatter", re.IGNORECASE)),
    ("AllReduce", re.compile(r"all_?reduce", re.IGNORECASE)),
    ("AllToAll", re.compile(r"all_?to_?all", re.IGNORECASE)),
    ("SendRecv", re.compile(r"send_?recv|sendrecv", re.IGNORECASE)),
    ("Broadcast", re.compile(r"broadcast", re.IGNORECASE)),
)
DESCRIPTIONS = {
    "communication": "NCCL or other collectives; durations include waiting for peers",
    "attention": "fused attention (cuDNN SDPA, flash or Pallas/Triton attention)",
    "autotuning": "XLA autotuning checks: the window includes compilation",
    "convolution": "cuDNN convolutions",
    "gemm": "matrix multiplies (cuBLAS nvjet, CUTLASS, XLA Triton GEMM fusions)",
    "sort": "sort or scan (CUB)",
    "random": "random-number generation",
    "xla_fusion": "XLA elementwise, reduction and data-movement fusions",
    "triton": "other Triton or Pallas kernels",
    "other": "unclassified kernels",
    "memcpy": "memory copies",
    "memset": "memory sets",
}
BASIS = "Kernel names matched against fixed patterns, first match wins; a family is a reading aid, not proof of a backend"


def family(name):
    text = str(name or "")
    for label, pattern in RULES:
        if pattern.search(text):
            return label
    return "other"


def collective(name):
    text = str(name or "")
    for label, pattern in COLLECTIVES:
        if pattern.search(text):
            return label
    return "other"


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def breakdown(events, start, end):
    """Per-family counts, summed durations and unions for kernels, copies and memsets clipped to [start, end)."""
    groups = {}
    for event in events:
        if event["end"] <= start or event["start"] >= end:
            continue
        kind = event["kind"]
        label = family(event.get("name")) if kind == "kernel" else kind
        a, b = max(start, event["start"]), min(end, event["end"])
        group = groups.setdefault(
            label, {"count": 0, "summed_ns": 0, "intervals": [], "collectives": {}}
        )
        group["count"] += 1
        group["summed_ns"] += b - a
        group["intervals"].append((a, b))
        if label == "communication":
            sub = group["collectives"].setdefault(
                collective(event.get("name")), {"count": 0, "summed_ns": 0}
            )
            sub["count"] += 1
            sub["summed_ns"] += b - a
    result = []
    for label, group in groups.items():
        record = {
            "family": label,
            "description": DESCRIPTIONS.get(label, ""),
            "count": group["count"],
            "summed_ns": group["summed_ns"],
            "union_ns": sum(b - a for a, b in merge(group["intervals"])),
        }
        if group["collectives"]:
            record["collectives"] = dict(
                sorted(
                    group["collectives"].items(), key=lambda item: -item[1]["summed_ns"]
                )
            )
        result.append(record)
    return sorted(result, key=lambda record: -record["summed_ns"])


def exposed_by_collective(events, start, end):
    """Per collective type: union of its kernels and the part with no non-communication kernel running."""

    def clipped(event):
        return max(start, event["start"]), min(end, event["end"])

    kernels = [
        event
        for event in events
        if event["kind"] == "kernel" and event["end"] > start and event["start"] < end
    ]
    compute = merge(
        clipped(event)
        for event in kernels
        if not COMMUNICATION.search(str(event.get("name") or ""))
    )
    by_type = {}
    for event in kernels:
        if COMMUNICATION.search(str(event.get("name") or "")):
            by_type.setdefault(collective(event.get("name")), []).append(clipped(event))
    result = {}
    for label, intervals in by_type.items():
        merged = merge(intervals)
        union = sum(b - a for a, b in merged)
        overlap, i, j = 0, 0, 0
        while i < len(merged) and j < len(compute):
            a, b = merged[i]
            c, d = compute[j]
            overlap += max(0, min(b, d) - max(a, c))
            if b <= d:
                i += 1
            else:
                j += 1
        result[label] = {"union_ns": union, "exposed_ns": union - overlap}
    return dict(sorted(result.items(), key=lambda item: -item[1]["exposed_ns"]))


def _split(events, start, end):
    """Clipped communication kernels by collective type, and the merged non-communication kernels."""
    kernels = [
        event
        for event in events
        if event["kind"] == "kernel" and event["end"] > start and event["start"] < end
    ]
    compute = merge(
        (max(start, e["start"]), min(end, e["end"]))
        for e in kernels
        if not COMMUNICATION.search(str(e.get("name") or ""))
    )
    by_type = {}
    for event in kernels:
        if COMMUNICATION.search(str(event.get("name") or "")):
            by_type.setdefault(collective(event.get("name")), []).append(
                (max(start, event["start"]), min(end, event["end"]))
            )
    return by_type, compute


def _overlap(compute, starts, a, b):
    total, k = 0, max(0, bisect.bisect_right(starts, a) - 1)
    while k < len(compute) and compute[k][0] < b:
        total += max(0, min(b, compute[k][1]) - max(a, compute[k][0]))
        k += 1
    return total


def collective_instances(events, start, end):
    """Per collective type: kernel instances mostly hidden by compute (at least 90% overlapped), mostly exposed
    (at most 10%) or in between, with their median, 90th-percentile and largest durations."""
    by_type, compute = _split(events, start, end)
    starts = [interval[0] for interval in compute]
    result = {}
    for label, intervals in by_type.items():
        durations = sorted(b - a for a, b in intervals)
        classes = {"hidden": 0, "partly": 0, "exposed": 0}
        for a, b in intervals:
            share = _overlap(compute, starts, a, b) / (b - a) if b > a else 1.0
            classes[
                "hidden" if share >= 0.9 else "exposed" if share <= 0.1 else "partly"
            ] += 1
        result[label] = dict(
            count=len(intervals),
            **classes,
            median_ns=durations[len(durations) // 2],
            p90_ns=durations[min(len(durations) - 1, int(0.9 * len(durations)))],
            max_ns=durations[-1],
        )
    return dict(sorted(result.items(), key=lambda item: -item[1]["count"]))


def exposure_timeline(events, start, end, parts=8):
    """Exposed communication (communication kernels with no other kernel running) in equal parts of the window."""
    by_type, compute = _split(events, start, end)
    exposed, k = [], 0
    for a, b in merge(
        interval for intervals in by_type.values() for interval in intervals
    ):
        cursor = a
        while k < len(compute) and compute[k][1] <= a:
            k += 1
        j = k
        while j < len(compute) and compute[j][0] < b:
            if compute[j][0] > cursor:
                exposed.append((cursor, compute[j][0]))
            cursor = max(cursor, compute[j][1])
            j += 1
        if cursor < b:
            exposed.append((cursor, b))
    width = (end - start) / parts
    totals = [0.0] * parts
    for a, b in exposed:
        for index in range(
            max(0, int((a - start) // width)), min(parts, int((b - start) // width) + 1)
        ):
            lo, hi = start + index * width, start + (index + 1) * width
            totals[index] += max(0.0, min(b, hi) - max(a, lo))
    return {
        "parts": parts,
        "part_ns": width,
        "exposed_ns": [round(value) for value in totals],
    }
