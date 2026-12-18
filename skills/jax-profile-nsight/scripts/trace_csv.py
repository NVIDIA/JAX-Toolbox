#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize Nsight Systems and Nsight Compute CSV exports without a GPU.

Reads `nsys stats --format csv` reports (cuda_gpu_trace, cuda_gpu_kern_sum, cuda_api_sum and
other summaries) and `ncu --csv --page details` output. For a GPU trace it computes the same
interval facts as `analyze` on a SQLite export: activity union and idle gaps, kernel time by
family, collectives with and without overlapping compute (exposed communication), copies,
streams and the top kernels, optionally per declared completed step.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import statistics
import sys

# Nsight exports spell microseconds with U+03BC (Greek mu) or U+00B5 (micro sign).
UNITS = {"ns": 1, "us": 1e3, "\u03bcs": 1e3, "\u00b5s": 1e3, "ms": 1e6, "s": 1e9}
HEADER_UNIT = re.compile(
    r"^(.*?)\s*\((ns|us|\u03bcs|\u00b5s|ms|s|mb|MB|B|bytes|MB/s|%)\)\s*$"
)
DEVICE_ID = re.compile(r"\((\d+)\)\s*$")
SYNC_API = re.compile(r"synchronize|BlockHostUntilDone", re.IGNORECASE)
COPY_API = re.compile(r"memcpy", re.IGNORECASE)
LAUNCH_API = re.compile(r"LaunchKernel|GraphLaunch|LaunchCooperative", re.IGNORECASE)
LIMITATIONS = [
    "CSV exports keep only the columns they were written with; process identity, host threads and correlation to API calls are absent unless present as columns.",
    "Unions and gaps describe recorded GPU work in the window, not a dependency critical path; NCCL kernel time includes waiting for peers.",
    "Families are name-based reading aids; confirm a backend with the compiled program or a second source.",
]


class InputError(ValueError):
    pass


def _helper(name):
    spec = importlib.util.spec_from_file_location(
        "_jax_nsight_" + name, Path(__file__).with_name(name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


families = _helper("families")


def read_table(path):
    """Return (preamble lines, header, rows) for the first CSV table in a file with optional preamble."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("Processing ")
            or "," not in stripped
        ):
            continue
        header = next(csv.reader([stripped]))
        if (
            len(header) >= 2
            and sum(bool(re.search(r"[A-Za-z]", cell)) for cell in header) >= 2
        ):
            reader = csv.reader(io.StringIO("\n".join(lines[index + 1 :])))
            rows = [row for row in reader if row and any(cell.strip() for cell in row)]
            return lines[:index], [cell.strip() for cell in header], rows
    raise InputError("No CSV header found in " + str(path))


def column(header, *names):
    """Index and unit factor of the first header cell whose name (without unit) matches."""
    for position, cell in enumerate(header):
        match = HEADER_UNIT.match(cell)
        base, unit = (match.group(1), match.group(2)) if match else (cell, None)
        if base.strip().lower() in names:
            return position, unit
    return None, None


def kind_of(header):
    lower = {cell.lower() for cell in header}

    def has(*names):
        return column(header, *names)[0] is not None

    if has("start") and has("duration") and has("name"):
        return "gpu_trace"
    if has("total time") and has("instances") and has("name"):
        return "kernel_summary"
    if has("total time") and has("num calls") and has("name"):
        return "api_summary"
    if {"kernel name", "metric name", "metric value"} <= lower:
        return "ncu_details"
    return "table"


def number(text):
    text = (text or "").strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_trace(header, rows):
    start_at, start_unit = column(header, "start")
    duration_at, duration_unit = column(header, "duration")
    name_at, _ = column(header, "name")
    device_at, _ = column(header, "device")
    stream_at, _ = column(header, "strm", "stream")
    bytes_at, bytes_unit = column(header, "bytes")
    grid = [column(header, name)[0] for name in ("grdx", "grdy", "grdz")]
    block = [column(header, name)[0] for name in ("blkx", "blky", "blkz")]
    start_factor = UNITS.get(start_unit or "ns", 1)
    duration_factor = UNITS.get(duration_unit or "ns", 1)
    events, skipped = [], 0
    for row in rows:

        def cell(position):
            return row[position] if position is not None and position < len(row) else ""

        start, duration = number(cell(start_at)), number(cell(duration_at))
        if start is None or duration is None:
            skipped += 1
            continue
        name = cell(name_at).strip()
        lowered = name.lower()
        kind = (
            "memcpy"
            if lowered.startswith("[cuda memcpy")
            else "memset"
            if lowered.startswith("[cuda memset")
            else "kernel"
        )
        begin = int(round(start * start_factor))
        event = {
            "kind": kind,
            "start": begin,
            "end": begin + int(round(duration * duration_factor)),
            "name": name,
        }
        device = cell(device_at).strip()
        match = DEVICE_ID.search(device)
        event["deviceid"] = (
            int(match.group(1))
            if match
            else (int(device) if device.isdigit() else device or None)
        )
        event["streamid"] = cell(stream_at).strip() or None
        size = number(cell(bytes_at))
        if size is not None:
            event["bytes"] = int(
                round(size * (1e6 if (bytes_unit or "").lower() == "mb" else 1))
            )
        if kind == "memcpy":
            event["direction"] = (
                name.strip("[]").replace("CUDA memcpy", "").strip() or "unknown"
            )
        dims = [number(cell(position)) for position in grid]
        if kind == "kernel" and all(value is not None for value in dims):
            event["grid"] = int(dims[0] * dims[1] * dims[2])
            threads = [number(cell(position)) for position in block]
            if all(value is not None for value in threads):
                event["block"] = int(threads[0] * threads[1] * threads[2])
        events.append(event)
    if not events:
        raise InputError("The GPU trace CSV has no rows with start and duration values")
    return events, skipped


def gaps_of(intervals, start, end, limit):
    gaps, cursor = [], start
    for a, b in intervals:
        if a > cursor:
            gaps.append((a - cursor, cursor, a))
        cursor = max(cursor, b)
    if cursor < end:
        gaps.append((end - cursor, cursor, end))
    largest = sorted(gaps, reverse=True)[:limit]
    return len(gaps), [
        {"duration_ns": d, "start_ns": a, "end_ns": b, "offset_ns": a - start}
        for d, a, b in largest
    ]


def trace_facts(events, start_ns=None, end_ns=None, steps=None, top=10):
    analyze = _helper("analyze_systems")
    inferred = start_ns is None
    if inferred:
        start_ns = min(event["start"] for event in events)
        end_ns = max(event["end"] for event in events)
    if end_ns <= start_ns:
        raise InputError("The window end must exceed its start")
    selected = [
        event for event in events if event["end"] > start_ns and event["start"] < end_ns
    ]
    if not selected:
        raise InputError("No GPU activity overlaps the window")
    window = end_ns - start_ns
    activity, merged = analyze.activity(
        [(e["start"], e["end"]) for e in selected], start_ns, end_ns
    )
    kinds = analyze.kind_union_facts(selected, start_ns, end_ns)
    gap_count, largest = gaps_of(merged, start_ns, end_ns, 5)

    def clip(e):
        return min(end_ns, e["end"]) - max(start_ns, e["start"])

    counts, summed = {}, {}
    for event in selected:
        counts[event["kind"]] = counts.get(event["kind"], 0) + 1
        summed[event["kind"]] = summed.get(event["kind"], 0) + clip(event)
    groups = {}
    for event in selected:
        if event["kind"] == "kernel":
            groups.setdefault(event["name"], []).append(clip(event))
    kernels = [
        {
            "name": name,
            "family": families.family(name),
            "count": len(values),
            "summed_ns": sum(values),
            "mean_ns": sum(values) / len(values),
            "median_ns": statistics.median(values),
        }
        for name, values in groups.items()
    ]
    kernels.sort(key=lambda record: -record["summed_ns"])
    copies = {}
    for event in selected:
        if event["kind"] == "memcpy":
            group = copies.setdefault(
                event.get("direction", "unknown"),
                {"count": 0, "summed_ns": 0, "bytes": 0},
            )
            group["count"] += 1
            group["summed_ns"] += clip(event)
            group["bytes"] += event.get("bytes") or 0
    streams = {}
    for event in selected:
        streams.setdefault(str(event.get("streamid")), []).append(event)
    stream_rows = []
    for stream, members in streams.items():
        union = sum(
            b - a
            for a, b in families.merge(
                (max(start_ns, e["start"]), min(end_ns, e["end"])) for e in members
            )
        )
        labels = {}
        for event in members:
            label = (
                families.family(event["name"])
                if event["kind"] == "kernel"
                else event["kind"]
            )
            labels[label] = labels.get(label, 0) + clip(event)
        stream_rows.append(
            {
                "stream": stream,
                "events": len(members),
                "union_ns": union,
                "main_family": max(labels, key=labels.get),
            }
        )
    stream_rows.sort(key=lambda record: -record["union_ns"])
    small = [
        event
        for event in selected
        if event["kind"] == "memcpy"
        and (event.get("bytes") or 0) <= 64
        and "host" in event.get("direction", "").lower()
        and "device-to-host" in event.get("direction", "").lower()
    ]
    result = {
        "window": {
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ns": window,
            "basis": "first start to last end of the rows"
            if inferred
            else "caller-supplied boundaries",
            "steps": steps,
        },
        "counts": counts,
        "summed_ns": summed,
        "activity_union_ns": activity["activity_union_ns"],
        "inactive_ns": activity["inactive_ns"],
        "activity_fraction": activity["activity_fraction"],
        "gap_count": gap_count,
        "largest_gaps": largest,
        "kernel_union_ns": kinds["kernel_union_ns"],
        "copy_union_ns": kinds["copy_union_ns"],
        "communication_kernel_count": kinds["communication_kernel_count"],
        "summed_communication_ns": kinds["summed_communication_duration_ns"],
        "communication_union_ns": kinds["communication_kernel_union_ns"],
        "compute_union_ns": kinds["compute_kernel_union_ns"],
        "exposed_communication_ns": kinds["exposed_communication_ns"],
        "exposed_by_collective": families.exposed_by_collective(
            selected, start_ns, end_ns
        ),
        "collective_instances": families.collective_instances(
            selected, start_ns, end_ns
        ),
        "exposure_timeline": families.exposure_timeline(selected, start_ns, end_ns),
        "families": families.breakdown(selected, start_ns, end_ns),
        "family_basis": families.BASIS,
        "top_kernels": kernels[:top],
        "distinct_kernels": len(kernels),
        "copies": dict(sorted(copies.items(), key=lambda item: -item[1]["summed_ns"])),
        "small_device_to_host_copies": len(small),
        "streams": stream_rows[:8],
        "stream_count": len(stream_rows),
        "exposed_basis": "Communication-kernel union minus its overlap with other kernels; copies do not count as overlap",
    }
    if steps:
        result["per_step"] = {
            key: result[key] / steps
            for key in (
                "activity_union_ns",
                "inactive_ns",
                "communication_union_ns",
                "exposed_communication_ns",
                "compute_union_ns",
            )
        }
        result["per_step"]["window_ns"] = window / steps
        result["per_step"]["kernels"] = counts.get("kernel", 0) / steps
    return result


def analyze_trace(
    path, header, rows, start_ns=None, end_ns=None, steps=None, devices=None
):
    events, skipped = parse_trace(header, rows)
    present = sorted({event["deviceid"] for event in events}, key=str)
    if devices:
        events = [event for event in events if event["deviceid"] in devices]
        if not events:
            raise InputError(
                "No rows for device(s) %s; present: %s" % (devices, present)
            )
    result = {
        "kind": "gpu_trace",
        "devices_present": present,
        "rows": len(events),
        "rows_skipped": skipped,
    }
    scopes = sorted({event["deviceid"] for event in events}, key=str)
    if len(scopes) > 1:
        result["per_device"] = {
            str(device): trace_facts(
                [e for e in events if e["deviceid"] == device],
                start_ns,
                end_ns,
                steps,
                top=5,
            )
            for device in scopes
        }
    else:
        result.update(trace_facts(events, start_ns, end_ns, steps))
        result["device"] = scopes[0] if scopes else None
    return result


def summary_table(header, rows, count_name):
    total_at, total_unit = column(header, "total time")
    count_at, _ = column(header, count_name)
    name_at, _ = column(header, "name")
    average_at, average_unit = column(header, "avg")
    factor = UNITS.get(total_unit or "ns", 1)
    items = []
    for row in rows:
        total = (
            number(row[total_at])
            if total_at is not None and total_at < len(row)
            else None
        )
        if total is None:
            continue
        name = row[name_at] if name_at is not None and name_at < len(row) else ""
        calls = (
            number(row[count_at])
            if count_at is not None and count_at < len(row)
            else None
        )
        average = (
            number(row[average_at])
            if average_at is not None and average_at < len(row)
            else None
        )
        items.append(
            {
                "name": name,
                "total_ns": total * factor,
                "count": int(calls) if calls is not None else None,
                "mean_ns": average * UNITS.get(average_unit or "ns", 1)
                if average is not None
                else None,
            }
        )
    items.sort(key=lambda item: -item["total_ns"])
    return items


def analyze_kernel_summary(header, rows, top=12):
    items = summary_table(header, rows, "instances")
    total = sum(item["total_ns"] for item in items) or 1
    by_family = {}
    for item in items:
        label = families.family(item["name"])
        item["family"] = label
        group = by_family.setdefault(
            label, {"family": label, "summed_ns": 0, "count": 0}
        )
        group["summed_ns"] += item["total_ns"]
        group["count"] += item["count"] or 0
    family_rows = sorted(by_family.values(), key=lambda group: -group["summed_ns"])
    for group in family_rows:
        group["share"] = group["summed_ns"] / total
    return {
        "kind": "kernel_summary",
        "distinct_kernels": len(items),
        "summed_ns": total,
        "families": family_rows,
        "top_kernels": items[:top],
        "family_basis": families.BASIS,
        "note": "Summed kernel time from a summary: no timestamps, so no union, idle time or overlap",
    }


def analyze_api_summary(header, rows, top=10):
    items = summary_table(header, rows, "num calls")
    flagged = [
        item
        for item in items
        if SYNC_API.search(item["name"])
        or COPY_API.search(item["name"])
        or LAUNCH_API.search(item["name"])
    ]
    return {
        "kind": "api_summary",
        "distinct_calls": len(items),
        "top_calls": items[:top],
        "sync_copy_launch_calls": flagged[:10],
        "note": "Host API time includes time blocked waiting for the GPU; it is not CPU busy time",
    }


NCU_KEYS = (
    "Duration",
    "DRAM Throughput",
    "Memory Throughput",
    "Compute (SM) Throughput",
    "Achieved Occupancy",
    "Theoretical Occupancy",
    "Registers Per Thread",
    "Grid Size",
    "Block Size",
    "Waves Per SM",
    "L1/TEX Hit Rate",
    "L2 Hit Rate",
    "SM Frequency",
    "DRAM Frequency",
)


def analyze_ncu(header, rows, top=8):
    lower = [cell.lower() for cell in header]
    at = {
        key: lower.index(key)
        for key in ("id", "kernel name", "metric name", "metric unit", "metric value")
        if key in lower
    }
    kernels = {}
    for row in rows:

        def cell(key):
            position = at.get(key)
            return row[position] if position is not None and position < len(row) else ""

        key = (cell("id"), cell("kernel name"))
        metrics = kernels.setdefault(key, {})
        name = cell("metric name").strip()
        if name in NCU_KEYS:
            metrics[name] = (
                cell("metric value").strip() + " " + cell("metric unit").strip()
            ).strip()
    listed = [
        {"id": key[0], "kernel": key[1], "metrics": metrics}
        for key, metrics in kernels.items()
    ]
    return {
        "kind": "ncu_details",
        "kernels": len(listed),
        "launches": listed[:top],
        "note": "Nsight Compute replays each launch, often with flushed caches and locked clocks: use Systems durations for time shares",
    }


def analyze_path(path, start_ns=None, end_ns=None, steps=None, devices=None):
    data = Path(path).read_bytes()
    preamble, header, rows = read_table(path)
    kind = kind_of(header)
    if kind == "gpu_trace":
        result = analyze_trace(path, header, rows, start_ns, end_ns, steps, devices)
    elif kind == "kernel_summary":
        result = analyze_kernel_summary(header, rows)
    elif kind == "api_summary":
        result = analyze_api_summary(header, rows)
    elif kind == "ncu_details":
        result = analyze_ncu(header, rows)
    else:
        result = {"kind": "table", "columns": header, "rows": len(rows)}
    result["source"] = {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "comment": " ".join(
            line.strip("# ").strip() for line in preamble if line.strip()
        )[:400]
        or None,
    }
    result["limitations"] = LIMITATIONS
    return result


def ms(value):
    return "n/a" if value is None else "%.4g ms" % (value / 1e6)


def short(text, limit=90):
    text = str(text).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def human_trace(result, lines, label=""):
    window = result["window"]
    span = window["duration_ns"] or 1

    def pct(value):
        return "%.1f%%" % (100.0 * value / span)

    counts = result["counts"]
    lines.append(
        "%sWindow: %s from %d to %d ns (%s); completed steps: %s"
        % (
            label,
            ms(span),
            window["start_ns"],
            window["end_ns"],
            window["basis"],
            window["steps"] or "not supplied",
        )
    )
    lines.append(
        "Rows: %d kernels, %d copies, %d memsets; %d distinct kernels; %d streams"
        % (
            counts.get("kernel", 0),
            counts.get("memcpy", 0),
            counts.get("memset", 0),
            result["distinct_kernels"],
            result["stream_count"],
        )
    )
    gaps = ", ".join(
        "%s at +%s" % (ms(g["duration_ns"]), ms(g["offset_ns"]))
        for g in result["largest_gaps"][:3]
    )
    lines.append(
        "GPU busy (union of all rows): %s = %s of the window; idle %s in %d gaps (largest: %s)"
        % (
            ms(result["activity_union_ns"]),
            pct(result["activity_union_ns"]),
            ms(result["inactive_ns"]),
            result["gap_count"],
            gaps or "none",
        )
    )
    lines.append(
        "Kernel time by family (summed; union in parentheses; overlapping kernels count in both):"
    )
    for group in result["families"]:
        extra = ""
        if group.get("collectives"):
            extra = (
                "  ["
                + "; ".join(
                    "%s %s in %d" % (name, ms(sub["summed_ns"]), sub["count"])
                    for name, sub in group["collectives"].items()
                )
                + "]"
            )
        lines.append(
            "  %-13s %10s (%s) %6d rows%s"
            % (
                group["family"],
                ms(group["summed_ns"]),
                ms(group["union_ns"]),
                group["count"],
                extra,
            )
        )
    if result["communication_kernel_count"]:
        lines.append(
            "Communication: union %s, compute-kernel union %s; exposed communication (no compute kernel "
            "running) %s = %s of the window"
            % (
                ms(result["communication_union_ns"]),
                ms(result["compute_union_ns"]),
                ms(result["exposed_communication_ns"]),
                pct(result["exposed_communication_ns"]),
            )
        )
        lines.append(
            "Exposed by collective type (union with no compute kernel / union): "
            + "; ".join(
                "%s %s of %s" % (name, ms(row["exposed_ns"]), ms(row["union_ns"]))
                for name, row in result.get("exposed_by_collective", {}).items()
            )
        )
        lines.append(
            "Collective kernels by overlap with compute (at least 90% hidden / partly / at most 10% overlapped; "
            "median, p90 and largest duration): "
            + "; ".join(
                "%s %d: %d / %d / %d (%s, %s, %s)"
                % (
                    name,
                    row["count"],
                    row["hidden"],
                    row["partly"],
                    row["exposed"],
                    ms(row["median_ns"]),
                    ms(row["p90_ns"]),
                    ms(row["max_ns"]),
                )
                for name, row in result.get("collective_instances", {}).items()
            )
        )
        timeline = result.get("exposure_timeline")
        if timeline:
            lines.append(
                "Exposed communication in %d equal parts of the window (%s each): %s"
                % (
                    timeline["parts"],
                    ms(timeline["part_ns"]),
                    ", ".join(ms(value) for value in timeline["exposed_ns"]),
                )
            )
    if result.get("per_step"):
        step = result["per_step"]
        lines.append(
            "Per completed step: window %s, busy %s, idle %s, exposed communication %s, %.4g kernels"
            % (
                ms(step["window_ns"]),
                ms(step["activity_union_ns"]),
                ms(step["inactive_ns"]),
                ms(step["exposed_communication_ns"]),
                step["kernels"],
            )
        )
    if result["copies"]:
        lines.append(
            "Copies: "
            + "; ".join(
                "%s %d (%s, %.4g MB)"
                % (
                    direction,
                    group["count"],
                    ms(group["summed_ns"]),
                    group["bytes"] / 1e6,
                )
                for direction, group in result["copies"].items()
            )
        )
    if result["small_device_to_host_copies"]:
        lines.append(
            "Device-to-host copies of 64 bytes or less: %d (typical of host reads of scalars or while-loop "
            "predicates; each one waits for the GPU)"
            % result["small_device_to_host_copies"]
        )
    lines.append("Top kernels by summed time:")
    for kernel in result["top_kernels"]:
        lines.append(
            "  %10s %6d x mean %-11s %-13s %s"
            % (
                ms(kernel["summed_ns"]),
                kernel["count"],
                ms(kernel["mean_ns"]),
                kernel["family"],
                short(kernel["name"]),
            )
        )
    lines.append(
        "Streams (union): "
        + "; ".join(
            "%s %s %s" % (row["stream"], ms(row["union_ns"]), row["main_family"])
            for row in result["streams"][:6]
        )
    )


def human(result):
    lines = [
        "Source: %s (sha256 %s...)"
        % (result["source"]["path"], result["source"]["sha256"][:12])
    ]
    if result["source"].get("comment"):
        lines.append("Comment: " + short(result["source"]["comment"], 300))
    kind = result["kind"]
    if kind == "gpu_trace":
        lines[0] += "; Nsight Systems GPU trace, %d rows, devices %s" % (
            result["rows"],
            result["devices_present"],
        )
        if result.get("per_device"):
            lines.append(
                "Several devices: per-device facts (select one with --device for full detail)"
            )
            for device, facts in result["per_device"].items():
                human_trace(facts, lines, label="Device %s. " % device)
        else:
            human_trace(result, lines)
    elif kind == "kernel_summary":
        lines.append(
            "Nsight Systems kernel summary: %d kernels, %s summed (no timestamps: no union or idle time)"
            % (result["distinct_kernels"], ms(result["summed_ns"]))
        )
        for group in result["families"]:
            lines.append(
                "  %-13s %10s %5.1f%% %8d instances"
                % (
                    group["family"],
                    ms(group["summed_ns"]),
                    100 * group["share"],
                    group["count"],
                )
            )
        lines.append("Top kernels:")
        for item in result["top_kernels"]:
            lines.append(
                "  %10s %7s x mean %-11s %-13s %s"
                % (
                    ms(item["total_ns"]),
                    item["count"],
                    ms(item["mean_ns"]),
                    item["family"],
                    short(item["name"]),
                )
            )
    elif kind == "api_summary":
        lines.append("CUDA API summary (host time, includes blocking): top calls")
        for item in result["top_calls"]:
            lines.append(
                "  %10s %7s calls  %s"
                % (ms(item["total_ns"]), item["count"], short(item["name"]))
            )
        if result["sync_copy_launch_calls"]:
            lines.append(
                "Synchronization, copy and launch calls: "
                + "; ".join(
                    "%s %s calls" % (short(item["name"], 40), item["count"])
                    for item in result["sync_copy_launch_calls"]
                )
            )
    elif kind == "ncu_details":
        lines.append(
            "Nsight Compute details: %d profiled launches (replayed; use Systems for time shares)"
            % result["kernels"]
        )
        for launch in result["launches"]:
            lines.append("  [%s] %s" % (launch["id"], short(launch["kernel"], 80)))
            lines.append(
                "    "
                + "; ".join(
                    "%s %s" % (key, value) for key, value in launch["metrics"].items()
                )
            )
    else:
        lines.append(
            "CSV table: %d rows; columns: %s"
            % (result["rows"], ", ".join(result["columns"][:16]))
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", help="nsys stats or ncu CSV export")
    parser.add_argument(
        "--steps", type=int, help="Completed logical steps in the window"
    )
    parser.add_argument("--start-ns", type=int)
    parser.add_argument("--end-ns", type=int)
    parser.add_argument("--device", type=int, action="append", dest="devices")
    parser.add_argument("--output", help="New JSON file with the full result")
    args = parser.parse_args(argv)
    try:
        if (args.start_ns is None) != (args.end_ns is None):
            raise InputError("Supply both --start-ns and --end-ns")
        if args.steps is not None and args.steps < 1:
            raise InputError("--steps must be at least 1")
        result = analyze_path(
            args.csv, args.start_ns, args.end_ns, args.steps, args.devices
        )
        if args.output:
            with open(args.output, "x", encoding="utf-8") as stream:
                stream.write(json.dumps(result, indent=2) + "\n")
        sys.stdout.write(human(result))
    except (InputError, OSError, csv.Error) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
