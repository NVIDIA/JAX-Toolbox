#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize native Nsight Systems SQLite events without running GPU work.

Examples: analyze_systems.py report.sqlite --steps 8 --output timeline.json
          analyze_systems.py report.sqlite --start-ns 0 --end-ns 8000000 --device 0
Times use the export's nanosecond coordinates. Without boundaries, the selected
GPU activity span is used, not the complete capture or application timer.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import heapq
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
import statistics
import sys


ACTIVITY_TABLES = {
    "kernel": ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL"),
    "memcpy": ("CUPTI_ACTIVITY_KIND_MEMCPY",),
    "memset": ("CUPTI_ACTIVITY_KIND_MEMSET",),
}
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
# Collective kernels are recognized by name (NCCL, NVSHMEM and XLA collective names).
COMMUNICATION_KERNEL = re.compile(
    r"nccl|nvshmem|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|send_?recv|collective|cross_device",
    re.IGNORECASE,
)
GPU_FIELDS = (
    "start",
    "end",
    "deviceId",
    "streamId",
    "contextId",
    "globalPid",
    "correlationId",
    "demangledName",
    "shortName",
    "mangledName",
    "name",
    "bytes",
    "copyKind",
    "srcKind",
    "dstKind",
    "graphNodeId",
    "graphId",
)
LIMITATIONS = [
    "Activity unions and gaps describe recorded kernels/copies/memsets, not a dependency critical path or physical GPU utilization.",
    "Collection completeness, uncaptured processes, dropped events and unobserved engines cannot be established from these tables alone.",
    "Kernel counters, queue depth, source/HLO identity, application speedup and irreducible timing floors are not inferred.",
    "A negative GPU-start-minus-API-return interval describes overlap, not an empty queue or host starvation.",
    "NVTX enclosures label the correlated host API; they do not assign GPU time to individual source operations.",
    "Per-process activity unions can overlap and must not be added to obtain a device union; simultaneous recorded processes do not by themselves establish contention.",
    "Communication kernels are classified by name (classification.communication_kernel_pattern). Exposed communication is communication-kernel time with no other kernel recorded in the same scope; a collective overlapped only by another collective counts as exposed, and it is not a critical-path assignment.",
]


class InputError(ValueError):
    pass


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def ident(name):
    return '"' + name.replace('"', '""') + '"'


def integer(value, label, minimum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or (minimum is not None and value < minimum)
    ):
        suffix = "" if minimum is None else f" >= {minimum}"
        raise InputError(f"{label} must be an integer{suffix}")
    return value


def distribution(values):
    values = sorted(values)
    if not values:
        return {
            "n": 0,
            "min_ns": None,
            "median_ns": None,
            "p90_ns": None,
            "max_ns": None,
        }
    return {
        "n": len(values),
        "min_ns": values[0],
        "median_ns": statistics.median(values),
        "p90_ns": values[min(len(values) - 1, (9 * len(values) + 9) // 10 - 1)],
        "max_ns": values[-1],
    }


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def activity(intervals, start, end):
    merged = union(
        (max(a, start), min(b, end)) for a, b in intervals if b > start and a < end
    )
    gaps = []
    cursor = start
    for a, b in merged:
        if a > cursor:
            gaps.append(a - cursor)
        cursor = max(cursor, b)
    if cursor < end:
        gaps.append(end - cursor)
    busy = sum(b - a for a, b in merged)
    return {
        "activity_union_ns": busy,
        "inactive_ns": end - start - busy,
        "activity_fraction": busy / (end - start),
        "inactive_intervals": distribution(gaps),
    }, merged


def bounded_intervals(intervals, limit=32):
    """Scalar populations stay complete; retain earliest interval witnesses only."""
    examples, count = [], 0
    for a, b in intervals:
        count += 1
        if len(examples) < limit:
            examples.append([a, b])
    return {
        "intervals_ns": examples,
        "total_intervals": count,
        "returned_intervals": len(examples),
        "truncated": count > len(examples),
        "basis": "Earliest merged half-open intervals by start; scalar unions/counts use the complete selected population",
    }


def kind_union_facts(events, start, end, examples=None):
    """Clipped interval-set facts only; no dependency, utilization or causal claim."""
    by_kind = {
        kind: union(
            (max(start, event["start"]), min(end, event["end"]))
            for event in events
            if event["kind"] == kind and event["start"] < end and event["end"] > start
        )
        for kind in ACTIVITY_TABLES
    }
    lengths = {
        kind: sum(b - a for a, b in intervals) for kind, intervals in by_kind.items()
    }
    if examples is not None:
        examples["by_kind"] = {
            kind: bounded_intervals(intervals) for kind, intervals in by_kind.items()
        }

    def intersection(left, right):
        i = j = total = 0
        while i < len(left) and j < len(right):
            a, b = left[i]
            c, d = right[j]
            total += max(0, min(b, d) - max(a, c))
            if b <= d:
                i += 1
            else:
                j += 1
        return total

    def is_communication(event):
        return bool(COMMUNICATION_KERNEL.search(str(event.get("name") or "")))

    kernels = [
        event
        for event in events
        if event["kind"] == "kernel" and event["start"] < end and event["end"] > start
    ]
    communication = union(
        (max(start, e["start"]), min(end, e["end"]))
        for e in kernels
        if is_communication(e)
    )
    compute = union(
        (max(start, e["start"]), min(end, e["end"]))
        for e in kernels
        if not is_communication(e)
    )
    communication_ns = sum(b - a for a, b in communication)

    return {
        "kernel_union_ns": lengths["kernel"],
        "copy_union_ns": lengths["memcpy"],
        "memset_union_ns": lengths["memset"],
        "communication_kernel_count": sum(is_communication(e) for e in kernels),
        "summed_communication_duration_ns": sum(
            min(end, e["end"]) - max(start, e["start"])
            for e in kernels
            if is_communication(e)
        ),
        "communication_kernel_union_ns": communication_ns,
        "compute_kernel_union_ns": sum(b - a for a, b in compute),
        "exposed_communication_ns": communication_ns
        - intersection(communication, compute),
        "kernel_copy_overlap_ns": intersection(by_kind["kernel"], by_kind["memcpy"]),
        "kernel_memset_overlap_ns": intersection(by_kind["kernel"], by_kind["memset"]),
        "copy_memset_overlap_ns": intersection(by_kind["memcpy"], by_kind["memset"]),
    }


def normalized_totals(totals, start, end, steps):
    """Every group uses the caller's selected-workload count, never its own steps."""
    if steps is None:
        return None
    counts = totals["event_counts"]
    values = {
        "kernel_count": counts.get("kernel", 0),
        "copy_count": counts.get("memcpy", 0),
        "memset_count": counts.get("memset", 0),
        "window_ns": end - start,
    }
    values.update(
        {
            key: totals[key]
            for key in (
                "summed_kernel_duration_ns",
                "summed_copy_duration_ns",
                "summed_memset_duration_ns",
                "activity_union_ns",
                "inactive_ns",
                "kernel_union_ns",
                "copy_union_ns",
                "memset_union_ns",
                "kernel_copy_overlap_ns",
                "kernel_memset_overlap_ns",
                "copy_memset_overlap_ns",
                "communication_kernel_count",
                "summed_communication_duration_ns",
                "communication_kernel_union_ns",
                "compute_kernel_union_ns",
                "exposed_communication_ns",
            )
        }
    )
    return {key: value / steps for key, value in values.items()}


def gpu_totals(events, start, end, steps=None):
    """Window-clipped facts, with one union across every supplied GPU event."""
    events = [
        event for event in events if event["end"] > start and event["start"] < end
    ]
    counts, durations = Counter(), Counter()
    for event in events:
        counts[event["kind"]] += 1
        durations[event["kind"]] += min(event["end"], end) - max(event["start"], start)
    active, _ = activity(
        [(event["start"], event["end"]) for event in events], start, end
    )
    result = dict(
        active,
        event_counts={kind: counts[kind] for kind in ACTIVITY_TABLES},
        intersecting_rows=len(events),
        partially_clipped_rows=sum(
            event["start"] < start or event["end"] > end for event in events
        ),
        summed_kernel_duration_ns=durations["kernel"],
        summed_copy_duration_ns=durations["memcpy"],
        summed_memset_duration_ns=durations["memset"],
        **kind_union_facts(events, start, end),
    )
    result["per_step"] = normalized_totals(result, start, end, steps)
    return result


def device_inventory(
    events,
    devices,
    processes,
    strings,
    pids,
    selected_global_pids,
    start,
    end,
    steps=None,
):
    """Keep exact native process namespaces; unknown IDs are never decoded/guessed."""
    by_device = defaultdict(list)
    for event in events:
        by_device[event["deviceid"]].append(event)
    results = []
    for device in devices:
        by_process = defaultdict(list)
        for event in by_device[device]:
            by_process[event.get("globalpid")].append(event)
        inventory = []
        for global_pid, these in sorted(
            by_process.items(), key=lambda pair: (pair[0] is None, str(pair[0]))
        ):
            metadata = processes.get(global_pid, {})
            native_name = metadata.get("name")
            name = (
                native_name
                if isinstance(native_name, str)
                else strings.get(native_name)
            )
            inventory.append(
                {
                    "global_pid": str(global_pid) if global_pid is not None else None,
                    "pid": metadata.get("pid"),
                    "name": name,
                    "native_name": native_name,
                    "identity_status": "exported_process"
                    if metadata
                    else (
                        "global_pid_without_process_metadata"
                        if global_pid is not None
                        else "unknown_global_pid"
                    ),
                    "selected": not pids or global_pid in selected_global_pids,
                    **gpu_totals(these, start, end, steps),
                }
            )
        results.append(
            {
                "device": device,
                "scope": "All captured processes and streams on this selected device",
                **gpu_totals(by_device[device], start, end, steps),
                "process_inventory_scope": "Exact globalPid groups recorded on this device anywhere in the export; null groups unattributed events that may come from multiple processes. Counts and durations use the selected window",
                "processes": inventory,
            }
        )
    return results


class Export:
    def __init__(self, connection):
        self.connection = connection
        self.tables = {
            r[0].lower(): r[0]
            for r in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        self.used = {}

    def columns(self, name):
        actual = self.tables.get(name.lower())
        if actual is None:
            return {}
        return {
            r[1].lower(): r[1]
            for r in self.connection.execute("PRAGMA table_info(" + ident(actual) + ")")
        }

    def rows(self, name, fields=None):
        columns = self.columns(name)
        if not columns:
            return []
        actual = self.tables[name.lower()]
        self.used[actual] = list(columns.values())
        selected = (
            list(columns)
            if fields is None
            else [f.lower() for f in fields if f.lower() in columns]
        )
        if not selected:
            return []
        # Identifiers come from schema introspection and ident() escapes quotes.
        query = (
            "SELECT "  # nosec B608
            + ",".join(ident(columns[f]) for f in selected)
            + " FROM "
            + ident(actual)
        )
        return [
            dict(zip(selected, row), native_row=i + 1)
            for i, row in enumerate(self.connection.execute(query))
        ]


def label(value, strings):
    if isinstance(value, str):
        return value
    return (
        strings.get(value, f"<unresolved string id {value}>")
        if value is not None
        else "<unnamed>"
    )


def process_table(export):
    return {
        r["globalpid"]: {
            "global_pid": str(r["globalpid"]),
            "pid": r.get("pid"),
            "name": r.get("name"),
        }
        for r in export.rows("PROCESSES")
        if isinstance(r.get("globalpid"), int)
    }


def gpu_events(export, strings, warnings):
    events = []
    found = False
    for kind, alternatives in ACTIVITY_TABLES.items():
        populated = []
        for table in alternatives:
            columns = export.columns(table)
            if not columns:
                continue
            found = True
            if not {"start", "end", "deviceid"}.issubset(columns):
                raise InputError(
                    f"Unsupported {table} schema: expected nanosecond start/end and deviceId"
                )
            rows = export.rows(table, GPU_FIELDS)
            if rows:
                populated.append((table, rows))
        if len(populated) > 1:
            raise InputError(
                "Multiple populated kernel-table alternatives; select a native export with one unambiguous activity schema"
            )
        for table, rows in populated:
            bad = 0
            for row in rows:
                if (
                    not isinstance(row.get("start"), int)
                    or not isinstance(row.get("end"), int)
                    or row["end"] <= row["start"]
                    or not isinstance(row.get("deviceid"), int)
                ):
                    bad += 1
                    continue
                names = [
                    row[k]
                    for k in ("demangledname", "shortname", "mangledname", "name")
                    if row.get(k) is not None
                ]
                name = next(
                    (n for n in names if isinstance(n, str) or n in strings),
                    names[0] if names else None,
                )
                row.update(
                    kind=kind,
                    table=table,
                    name=label(name, strings) if kind == "kernel" else kind,
                )
                events.append(row)
            if bad:
                warnings.append(
                    f"{table}: {bad} invalid/zero-duration activity rows omitted; inspect native diagnostics"
                )
    if not found:
        raise InputError(
            "No supported CUDA kernel/memcpy/memset activity tables found; export a CUDA-enabled Nsight Systems trace to SQLite"
        )
    return events


def native_identity(event):
    return {
        "table": event["table"],
        "row_ordinal": event["native_row"],
        **{
            name: str(event[key]) if event.get(key) is not None else None
            for name, key in (
                ("global_pid", "globalpid"),
                ("context_id", "contextid"),
                ("stream_id", "streamid"),
                ("correlation_id", "correlationid"),
                ("graph_node_id", "graphnodeid"),
                ("graph_id", "graphid"),
            )
        },
    }


def api_identity(api):
    return {
        "table": api["table"],
        "row_ordinal": api["native_row"],
        "name": api["name"],
        "start_ns": api["start"],
        "end_ns": api["end"],
        "global_tid": str(api["globaltid"])
        if api.get("globaltid") is not None
        else None,
    }


def annotation_marker(row):
    """Identify label families, preserving native fields rather than parsing HLO."""
    if not isinstance(row["label"], str):
        return None
    value = row["label"].strip()
    for prefix in ("TSL:", "TSL/", "[TSL] ", "TSL "):
        if value.startswith(prefix):
            value = value[len(prefix) :].lstrip()
            break
    kind = (
        "module"
        if value.startswith("XlaModule:")
        else "thunk"
        if value.startswith("Thunk:")
        else None
    )
    if kind is None:
        return None
    return (
        kind,
        value,
        str(row["domainid"]) if row.get("domainid") is not None else None,
        row.get("domain_name"),
        row.get("eventtype"),
    )


def native_enclosure(row):
    result = {
        "text": row["label"],
        "native_row": row["native_row"],
        "start_ns": row["start"],
        "end_ns": row["end"],
        "global_tid": str(row["globaltid"]),
        "event_type": row.get("eventtype"),
        "domain_name": row.get("domain_name"),
        "domain_registration_native_rows": row.get(
            "domain_registration_native_rows", []
        ),
    }
    for source, destination in (
        ("domainid", "domain_id"),
        ("endglobaltid", "end_global_tid"),
    ):
        if row.get(source) is not None:
            result[destination] = str(row[source])
    return result


def api_enclosures(apis, ranges):
    """Sweep each thread once; nested API endpoints must not expire ranges."""
    threads = defaultdict(list)
    for api in apis.values():
        if isinstance(api.get("globaltid"), int) and api["globaltid"] >= 0:
            threads[api["globaltid"]].append(api)
    result = {}
    for thread, entries in threads.items():
        ordered = sorted(
            ranges.get(thread, []), key=lambda row: (row["start"], row["native_row"])
        )
        cursor, active, endings = 0, {}, []
        for api in sorted(
            entries,
            key=lambda row: (row["start"], row["end"], row["table"], row["native_row"]),
        ):
            while cursor < len(ordered) and ordered[cursor]["start"] <= api["start"]:
                row = ordered[cursor]
                cursor += 1
                active[row["native_row"]] = row
                heapq.heappush(endings, (row["end"], row["native_row"]))
            while endings and endings[0][0] < api["start"]:
                _, ordinal = heapq.heappop(endings)
                active.pop(ordinal, None)
            result[api["table"], api["native_row"]] = sorted(
                (row for row in active.values() if row["end"] >= api["end"]),
                key=lambda row: (row["end"] - row["start"], row["native_row"]),
            )
    return result


def launch_facts(
    export, selected, observed, start, end, strings, processes, max_examples
):
    correlations = defaultdict(list)
    process_ids = {
        e.get("globalpid") for e in observed if e.get("globalpid") is not None
    }
    # Nsight globalTid has 24 thread-ID bits beneath its process identity, including
    # any VM prefix. Validate the resulting exact ID against exported GPU/process IDs.
    known_processes = process_ids | set(processes)
    for table in API_TABLES:
        for row in export.rows(
            table,
            (
                "start",
                "end",
                "globalTid",
                "globalPid",
                "correlationId",
                "nameId",
                "name",
            ),
        ):
            if not all(
                isinstance(row.get(k), int) for k in ("start", "end", "correlationid")
            ):
                continue
            if row["start"] > end or row["end"] < row["start"]:
                continue
            gpid = row.get("globalpid")
            if gpid is None and isinstance(row.get("globaltid"), int):
                candidate = row["globaltid"] & ~((1 << 24) - 1)
                if candidate in known_processes:
                    gpid = candidate
            row.update(
                table=table,
                name=label(row.get("nameid", row.get("name")), strings),
                globalpid=gpid,
            )
            if gpid is not None:
                correlations[gpid, row["correlationid"]].append(row)
    correlation_index = {}
    for key, rows in correlations.items():
        ordered = sorted(rows, key=lambda row: row["start"])
        correlation_index[key] = ([row["start"] for row in ordered], ordered)
    ranges = defaultdict(list)
    nvtx_rows = export.rows(
        "NVTX_EVENTS",
        (
            "start",
            "end",
            "globalTid",
            "globalPid",
            "endGlobalTid",
            "text",
            "textId",
            "eventType",
            "domainId",
        ),
    )

    def nvtx_process(row):
        explicit = row.get("globalpid")
        if isinstance(row.get("globaltid"), int):
            candidate = row["globaltid"] & ~((1 << 24) - 1)
            if candidate in known_processes and (
                explicit is None or explicit == candidate
            ):
                return candidate
            return None
        return explicit if explicit in known_processes else None

    domains = defaultdict(list)
    for row in nvtx_rows:
        # Nsight's native DomainCreate registration is event type 75. Names are
        # scoped by the same verified process identity used for API correlation.
        if row.get("eventtype") != 75 or row.get("domainid") is None:
            continue
        gpid = nvtx_process(row)
        name = (
            row.get("text")
            if row.get("text") is not None
            else strings.get(row.get("textid"))
        )
        if gpid in known_processes and isinstance(name, str) and name:
            domains[gpid, row["domainid"]].append((name, row["native_row"]))
    open_ranges = invalid_ranges = cross_thread_ranges = 0
    for row in nvtx_rows:
        if row.get("eventtype") == 75:
            continue
        if not isinstance(row.get("end"), int):
            open_ranges += 1
            continue
        if (
            not isinstance(row.get("start"), int)
            or row["start"] < 0
            or row["end"] < 0
            or row["end"] <= row["start"]
        ):
            invalid_ranges += 1
            continue
        if row.get("endglobaltid") is not None and row["endglobaltid"] != row.get(
            "globaltid"
        ):
            cross_thread_ranges += 1
            continue
        row["label"] = (
            row.get("text")
            if row.get("text") is not None
            else label(row.get("textid"), strings)
        )
        gpid = nvtx_process(row)
        registrations = domains.get((gpid, row.get("domainid")), [])
        names = {name for name, _ in registrations}
        row["domain_name"] = next(iter(names)) if len(names) == 1 else None
        row["domain_registration_native_rows"] = [
            ordinal for _, ordinal in registrations
        ]
        row["marker"] = annotation_marker(row)
        ranges[row.get("globaltid")].append(row)
    stream_events = defaultdict(list)
    for event in observed:
        key = tuple(
            event.get(k) for k in ("globalpid", "deviceid", "contextid", "streamid")
        )
        if all(value is not None for value in key):
            stream_events[key].append(event)
    previous = {}
    for events in stream_events.values():
        latest = None
        for event in sorted(events, key=lambda e: (e["start"], e["end"])):
            previous[id(event)] = latest
            latest = event["end"] if latest is None else max(latest, event["end"])
    # Keep the whole captured device span: the correlated API can precede the
    # selected GPU window. Merge overlapping streams/processes once, then look up
    # each API entry in logarithmic time rather than rescanning GPU events.
    device_intervals = defaultdict(list)
    for event in observed:
        device_intervals[event["deviceid"]].append((event["start"], event["end"]))
    device_index = {}
    for device, intervals in device_intervals.items():
        merged = union(intervals)
        device_index[device] = ([interval[0] for interval in merged], merged)

    def device_active(device, instant):
        starts, intervals = device_index.get(device, ([], []))
        position = bisect_right(starts, instant) - 1
        return position >= 0 and instant < intervals[position][1]

    delays, counts, examples = [], Counter(), []
    linked, unique_apis = [], {}
    coverage = Counter()
    for event in selected:
        if event["kind"] != "kernel":
            continue
        duration = min(end, event["end"]) - max(start, event["start"])
        coverage["summed_clipped_kernel_duration_ns"] += duration
        counts["kernel_events"] += 1
        api_starts, candidates = correlation_index.get(
            (event.get("globalpid"), event.get("correlationid")), ([], [])
        )
        candidate_count = bisect_right(api_starts, event["end"])
        if candidate_count != 1:
            status = (
                "without_api_link" if not candidate_count else "ambiguous_api_links"
            )
            counts[status] += 1
            coverage[status + "_summed_clipped_duration_ns"] += duration
            continue
        api = candidates[0]
        linked.append((event, api))
        unique_apis[api["table"], api["native_row"]] = api
    enclosures = api_enclosures(unique_apis, ranges)
    annotation_groups = {}
    entry_counts, unique_entries, device_entry_counts = (
        Counter(),
        {},
        defaultdict(Counter),
    )
    entry_delays = {"recorded_activity": [], "no_recorded_activity": []}
    sampled_names = set()
    for event, api in linked:
        enclosing = enclosures.get((api["table"], api["native_row"]), [])
        markers = tuple(
            sorted(
                {row["marker"] for row in enclosing if row["marker"]},
                key=lambda marker: (
                    marker[0],
                    marker[1],
                    marker[2] or "",
                    marker[3] or "",
                    str(marker[4]),
                ),
            )
        )
        nesting, prior_range = [], None
        marker_positions = {marker: index for index, marker in enumerate(markers)}
        for row in sorted(
            (row for row in enclosing if row["marker"]),
            key=lambda row: (row["start"], -row["end"], row["native_row"]),
        ):
            relation = (
                "outermost"
                if prior_range is None
                else "coincident"
                if (row["start"], row["end"])
                == (prior_range["start"], prior_range["end"])
                else "nested"
                if row["end"] <= prior_range["end"]
                else "overlapping"
            )
            nesting.append((marker_positions[row["marker"]], relation))
            prior_range = row
        key = (
            event["name"],
            event["deviceid"],
            event.get("globalpid"),
            event.get("contextid"),
            event.get("streamid"),
            markers,
            tuple(nesting),
        )
        if key not in annotation_groups:
            annotation_groups[key] = {
                "kernel": event["name"],
                "device": event["deviceid"],
                **{
                    name: str(event[source]) if event.get(source) is not None else None
                    for name, source in (
                        ("global_pid", "globalpid"),
                        ("context", "contextid"),
                        ("stream", "streamid"),
                    )
                },
                "event_count": 0,
                "summed_clipped_duration_ns": 0,
                "grouping_contexts": [
                    {
                        "kind": marker[0],
                        "text": marker[1],
                        "domain_name": marker[3],
                        "event_type": marker[4],
                        **({"domain_id": marker[2]} if marker[2] is not None else {}),
                    }
                    for marker in markers
                ],
                "context_nesting": [
                    {"marker_index": index, "relation_to_previous": relation}
                    for index, relation in nesting
                ],
                "nvtx_enclosures": [],
                "example_native_events": [],
                "_range_rows": set(),
                "_marker_examples": Counter(),
            }
        group = annotation_groups[key]
        group["event_count"] += 1
        duration = min(end, event["end"]) - max(start, event["start"])
        group["summed_clipped_duration_ns"] += duration
        kinds = {marker[0] for marker in markers}
        category = (
            "module_and_thunk"
            if kinds == {"module", "thunk"}
            else "module_only"
            if kinds == {"module"}
            else "thunk_only"
            if kinds
            else "without_recognized_annotation"
        )
        coverage[category + "_kernel_events"] += 1
        for row in enclosing:
            if row["marker"] is None or row["native_row"] in group["_range_rows"]:
                continue
            group["_range_rows"].add(row["native_row"])
            if group["_marker_examples"][row["marker"]] < 3:
                group["nvtx_enclosures"].append(native_enclosure(row))
                group["_marker_examples"][row["marker"]] += 1
        if len(group["example_native_events"]) < min(3, max_examples):
            group["example_native_events"].append(
                {
                    "native": native_identity(event),
                    "gpu_start_ns": event["start"],
                    "gpu_end_ns": event["end"],
                    "api": api_identity(api),
                }
            )
        delta = event["start"] - api["end"]
        delays.append(delta)
        counts["unique_api_links"] += 1
        busy_at_api = device_active(event["deviceid"], api["start"])
        entry_status = "recorded_activity" if busy_at_api else "no_recorded_activity"
        entry_counts[entry_status] += 1
        device_entry_counts[event["deviceid"]][entry_status] += 1
        entry_delays[entry_status].append(delta)
        unique_entries[(event["deviceid"], api["table"], api["native_row"])] = (
            busy_at_api
        )
        if len(examples) >= max_examples or event["name"] in sampled_names:
            continue
        sampled_names.add(event["name"])
        prior = previous.get(id(event))
        examples.append(
            {
                "kernel": event["name"],
                "gpu_start_ns": event["start"],
                "gpu_end_ns": event["end"],
                "native": native_identity(event),
                "api": api_identity(api),
                "gpu_start_minus_api_return_ns": delta,
                "previous_same_stream_end_ns": prior,
                "gap_after_previous_same_stream_ns": None
                if prior is None
                else event["start"] - prior,
                "recorded_device_activity_at_api_start": busy_at_api,
                "recorded_device_activity_at_api_entry": busy_at_api,
                "queue_state": "not_observed",
                "enclosing_host_nvtx": [
                    {
                        "row_ordinal": n["native_row"],
                        "start_ns": n["start"],
                        "end_ns": n["end"],
                        "text": n["label"],
                    }
                    for n in enclosing[:4]
                ],
            }
        )
    graph_keys = {
        (e.get("globalpid"), e.get("graphnodeid"))
        for e in selected
        if e.get("globalpid") is not None and e.get("graphnodeid") is not None
    }
    graph_links = []
    for row in export.rows(
        "CUDA_GRAPH_NODE_EVENTS",
        (
            "start",
            "end",
            "globalTid",
            "globalPid",
            "graphNodeId",
            "originalGraphNodeId",
        ),
    ):
        gpid = row.get("globalpid")
        if gpid is None and isinstance(row.get("globaltid"), int):
            candidate = row["globaltid"] & ~((1 << 24) - 1)
            if candidate in known_processes:
                gpid = candidate
        if (gpid, row.get("graphnodeid")) in graph_keys and row.get(
            "originalgraphnodeid"
        ) is not None:
            graph_links.append(dict(row, globalpid=gpid))
    signed_return = dict(
        distribution(delays),
        negative_count=sum(value < 0 for value in delays),
        zero_count=sum(value == 0 for value in delays),
        positive_count=sum(value > 0 for value in delays),
        queue_state="not_observed",
        interpretation="Signed endpoint difference only: a negative value means GPU start preceded correlated API return. This can reflect host/device overlap; neither sign observes queue occupancy or measures submission-to-GPU-start latency.",
    )
    entry_activity = {
        "population": "All selected kernel events with exactly one scoped native API link; shared graph API entries repeat per linked kernel",
        "kernel_links_evaluated": sum(entry_counts.values()),
        "kernel_links_recorded_activity_at_api_entry": entry_counts[
            "recorded_activity"
        ],
        "kernel_links_no_recorded_activity_at_api_entry": entry_counts[
            "no_recorded_activity"
        ],
        "unique_api_device_entries": len(unique_entries),
        "unique_api_device_entries_recorded_activity": sum(unique_entries.values()),
        "unique_api_device_entries_no_recorded_activity": sum(
            not value for value in unique_entries.values()
        ),
        "by_device": [
            {
                "device": device,
                "kernel_links_evaluated": sum(values.values()),
                "kernel_links_recorded_activity_at_api_entry": values[
                    "recorded_activity"
                ],
                "kernel_links_no_recorded_activity_at_api_entry": values[
                    "no_recorded_activity"
                ],
            }
            for device, values in sorted(device_entry_counts.items())
        ],
        "signed_return_difference_ns_by_entry_activity": {
            key: distribution(values) for key, values in entry_delays.items()
        },
        "scope": "Recorded kernels, copies and memsets across all captured processes/streams on the kernel's device at the correlated API entry; includes retained activity before the selected GPU window",
        "queue_state": "not_observed",
        "interpretation": "No recorded activity at API entry means no retained CUDA activity interval covers that instant. It does not establish an empty GPU queue, physical inactivity, or a causal host bottleneck; capture completeness is not established.",
    }
    groups = []
    for group in annotation_groups.values():
        group["nvtx_enclosure_row_count"] = len(group.pop("_range_rows"))
        group["enclosure_row_examples_truncated"] = group[
            "nvtx_enclosure_row_count"
        ] > len(group["nvtx_enclosures"])
        group["native_event_examples_truncated"] = group["event_count"] > len(
            group["example_native_events"]
        )
        del group["_marker_examples"]
        groups.append(group)
    groups.sort(
        key=lambda group: (
            -group["summed_clipped_duration_ns"],
            group["kernel"],
            group["device"],
            group["global_pid"] or "",
            group["context"] or "",
            group["stream"] or "",
            json.dumps(group["grouping_contexts"], sort_keys=True),
        )
    )
    coverage.update(
        {
            name: counts[name]
            for name in (
                "kernel_events",
                "unique_api_links",
                "without_api_link",
                "ambiguous_api_links",
            )
        }
    )
    annotation_coverage = {
        name: coverage[name]
        for name in (
            "kernel_events",
            "unique_api_links",
            "without_api_link",
            "ambiguous_api_links",
            "summed_clipped_kernel_duration_ns",
            "without_api_link_summed_clipped_duration_ns",
            "ambiguous_api_links_summed_clipped_duration_ns",
            "module_and_thunk_kernel_events",
            "module_only_kernel_events",
            "thunk_only_kernel_events",
            "without_recognized_annotation_kernel_events",
        )
    }
    annotation_coverage.update(
        grouped_kernel_events=sum(group["event_count"] for group in groups),
        grouped_summed_clipped_duration_ns=sum(
            group["summed_clipped_duration_ns"] for group in groups
        ),
        unique_host_api_rows=len(unique_apis),
        annotation_groups=len(groups),
        truncated=False,
        proof_examples_per_marker=3,
        native_event_examples_per_group=min(3, max_examples),
        scope="All selected kernel events are counted before proof-example caps. Groups require exactly one scoped native API link; recognized XlaModule/Thunk labels enclose the complete API interval on the same CPU thread, not GPU time. Label/domain/event-type/nesting signatures are distinct; other NVTX labels do not define grouping. Native event types are retained without assuming push/pop semantics. Summed clipped durations overlap and are not a critical path; graph node/source associations are not invented.",
    )
    return {
        "counts": dict(counts),
        "gpu_start_minus_api_return_ns": signed_return,
        "linked_api_duration_ns": dict(
            distribution([api["end"] - api["start"] for api in unique_apis.values()]),
            population="Distinct scoped host API rows linked to selected kernels; original API intervals are not clipped to the GPU window and are not CPU execution time",
        ),
        "annotation_groups": groups,
        "annotation_group_coverage": annotation_coverage,
        "api_entry_device_activity": entry_activity,
        "queue_state": "not_observed",
        "examples": examples,
        "example_limit": max_examples,
        "process_link_adapter": "Exact GPU/PROCESSES globalPid matched to globalTid with low 24 thread bits cleared; VM prefix retained. Unmatched IDs are not linked.",
        "graph_node_mappings": [
            {
                "global_pid": str(r["globalpid"]),
                "graph_node_id": str(r["graphnodeid"]),
                "original_graph_node_id": str(r["originalgraphnodeid"]),
                "native_table": "CUDA_GRAPH_NODE_EVENTS",
                "row_ordinal": r["native_row"],
            }
            for r in graph_links[:max_examples]
        ],
        "graph_node_mapping_count": len(graph_links),
    }, {
        "complete_host_ranges": sum(map(len, ranges.values())),
        "nonrange_or_open_rows": open_ranges,
        "invalid_range_rows": invalid_ranges,
        "cross_thread_range_rows": cross_thread_ranges,
        "domain_registration_rows": sum(
            row.get("eventtype") == 75 for row in nvtx_rows
        ),
        "scoped_registered_domains": len(domains),
        "ambiguous_registered_domains": sum(
            len({name for name, _ in entries}) > 1 for entries in domains.values()
        ),
        "source_mapping_established": False,
    }


def event_sequence(selected, enums, processes, start, end, limit):
    """A bounded chronological sample from already loaded native GPU events."""
    first = heapq.nsmallest(
        limit,
        selected,
        key=lambda event: (
            event["start"],
            event["end"],
            event["deviceid"],
            event["table"],
            event["native_row"],
        ),
    )
    events = []
    for event in first:
        record = {
            "kind": event["kind"],
            "name": event["name"],
            "start_ns": event["start"],
            "end_ns": event["end"],
            "clipped_start_ns": max(start, event["start"]),
            "clipped_end_ns": min(end, event["end"]),
            "device": event["deviceid"],
            "global_pid": str(event["globalpid"])
            if event.get("globalpid") is not None
            else None,
            "pid": processes.get(event.get("globalpid"), {}).get("pid"),
            "context": str(event["contextid"])
            if event.get("contextid") is not None
            else None,
            "stream": str(event["streamid"])
            if event.get("streamid") is not None
            else None,
            "native": native_identity(event),
        }
        if event["kind"] in ("memcpy", "memset"):
            record["bytes"] = (
                event["bytes"]
                if isinstance(event.get("bytes"), int) and event["bytes"] >= 0
                else None
            )
        if event["kind"] == "memcpy":
            record.update(
                native_copy_kind=event.get("copykind"),
                direction=enums.get(
                    event.get("copykind"),
                    f"unknown native kind {event.get('copykind')}",
                ),
            )
        events.append(record)
    return {
        "total_selected_events": len(selected),
        "returned_events": len(events),
        "limit": limit,
        "truncated": len(events) < len(selected),
        "events": events,
        "scope": "First selected GPU events by native start timestamp; ties use end/device/table/row. Overlaps are preserved; this is not a dependency or causal chain and does not establish a repeated pattern. Byte counts describe full native events, including events clipped by the selected window.",
    }


def _families():
    spec = importlib.util.spec_from_file_location(
        "_jax_nsight_families", Path(__file__).with_name("families.py")
    )
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def analyze(
    path,
    *,
    start_ns=None,
    end_ns=None,
    steps=None,
    devices=None,
    pids=None,
    source_manifest=None,
    max_examples=12,
    host_threads=None,
    max_host_threads=8,
):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise InputError("SQLite export is missing: " + str(path))
    if (start_ns is None) != (end_ns is None):
        raise InputError("Supply both --start-ns and --end-ns")
    if start_ns is not None:
        integer(start_ns, "start_ns")
        integer(end_ns, "end_ns")
        if end_ns <= start_ns:
            raise InputError("end_ns must exceed start_ns")
    if steps is not None:
        integer(steps, "steps", 1)
    integer(max_examples, "max_examples", 0)
    integer(max_host_threads, "max_host_threads", 1)
    if host_threads is not None:
        for value in host_threads:
            integer(value, "host thread selector", 0)
    devices = set(devices or [])
    pids = set(pids or [])
    for value in devices | pids:
        integer(value, "device/PID selector", 0)
    before = path.stat()
    fingerprint = digest(path)
    warnings = []
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        export = Export(connection)
        string_columns = export.columns("StringIds")
        if string_columns and not {"id", "value"}.issubset(string_columns):
            raise InputError("Unsupported StringIds schema: expected id and value")
        string_rows = export.rows("StringIds")
        if any(
            not isinstance(r["id"], int) or not isinstance(r["value"], str)
            for r in string_rows
        ):
            raise InputError(
                "Unsupported StringIds values: expected integer id and text value"
            )
        strings = {r["id"]: r["value"] for r in string_rows}
        processes = process_table(export)
        all_events = gpu_events(export, strings, warnings)
        device_events = [
            e for e in all_events if not devices or e["deviceid"] in devices
        ]
        scoped_devices = sorted({e["deviceid"] for e in device_events})
        if devices - {e["deviceid"] for e in all_events}:
            raise InputError("A selected device has no recorded GPU activity")
        global_pids = {key for key, value in processes.items() if value["pid"] in pids}
        if pids and pids - {value["pid"] for value in processes.values()}:
            raise InputError(
                "PID selector is unavailable in the exported PROCESSES table"
            )
        selected = [
            e for e in device_events if not pids or e.get("globalpid") in global_pids
        ]
        if not selected:
            raise InputError("No recorded GPU activity matches the selection")
        inferred = start_ns is None
        if inferred:
            start_ns = min(e["start"] for e in selected)
            end_ns = max(e["end"] for e in selected)
            warnings.append(
                "Window inferred from first/last selected GPU activity; excludes unknown capture-edge and host completion time"
            )
        selected = [e for e in selected if e["end"] > start_ns and e["start"] < end_ns]
        if not selected:
            raise InputError("No selected GPU activity overlaps the requested window")
        duration = end_ns - start_ns
        summary, selected_intervals = activity(
            [(e["start"], e["end"]) for e in selected], start_ns, end_ns
        )
        interval_examples = {}
        selected_kind_facts = kind_union_facts(
            selected, start_ns, end_ns, interval_examples
        )

        def selected_gaps():
            cursor = start_ns
            for a, b in selected_intervals:
                if a > cursor:
                    yield cursor, a
                cursor = b
            if cursor < end_ns:
                yield cursor, end_ns

        interval_examples.update(
            activity=bounded_intervals(selected_intervals),
            inactive=bounded_intervals(selected_gaps()),
            scope="All selected GPU kernels, copies and memsets clipped to the selected window; interval sets are not dependencies or a critical path",
            scalar_totals_complete=True,
            example_limit=32,
        )
        partial = sum(e["start"] < start_ns or e["end"] > end_ns for e in selected)
        if partial:
            warnings.append(
                f"{partial} selected activity rows cross a window boundary: durations clipped, byte totals include only fully contained copies"
            )
        kernel_groups = defaultdict(list)
        copies = defaultdict(list)
        counts = Counter()
        for event in selected:
            counts[event["kind"]] += 1
            if event["kind"] == "kernel":
                kernel_groups[event["deviceid"], event["name"]].append(event)
            elif event["kind"] == "memcpy":
                copies[event["deviceid"], event.get("copykind")].append(event)
        enum_columns = export.columns("ENUM_CUDA_MEMCPY_OPER")
        if enum_columns and (
            "id" not in enum_columns or not {"label", "name"}.intersection(enum_columns)
        ):
            raise InputError(
                "Unsupported ENUM_CUDA_MEMCPY_OPER schema: expected id and label/name"
            )
        enums = {
            r["id"]: r.get("label") or r.get("name") or f"unknown native kind {r['id']}"
            for r in export.rows("ENUM_CUDA_MEMCPY_OPER")
        }
        kernels = []
        for (device, name), events in kernel_groups.items():
            durations = [
                min(e["end"], end_ns) - max(e["start"], start_ns) for e in events
            ]
            kernels.append(
                {
                    "device": device,
                    "name": name,
                    "count": len(events),
                    "count_per_step": len(events) / steps if steps else None,
                    "summed_duration_ns": sum(durations),
                    "duration_ns": distribution(durations),
                    "example_native": native_identity(events[0]),
                }
            )
        copy_groups = []
        for (device, kind), events in copies.items():
            full = [e for e in events if e["start"] >= start_ns and e["end"] <= end_ns]
            known = [
                e["bytes"]
                for e in full
                if isinstance(e.get("bytes"), int) and e["bytes"] >= 0
            ]
            copy_groups.append(
                {
                    "device": device,
                    "native_copy_kind": kind,
                    "direction": enums.get(kind, f"unknown native kind {kind}"),
                    "count": len(events),
                    "fully_contained_count": len(full),
                    "count_per_step": len(events) / steps if steps else None,
                    "bytes_fully_contained": sum(known),
                    "bytes_unknown_count": len(full) - len(known),
                    "bytes_per_step": sum(known) / steps if steps else None,
                    "summed_duration_ns": sum(
                        min(e["end"], end_ns) - max(e["start"], start_ns)
                        for e in events
                    ),
                }
            )
        device_results = device_inventory(
            device_events,
            scoped_devices,
            processes,
            strings,
            pids,
            global_pids,
            start_ns,
            end_ns,
            steps,
        )
        # APIs can precede the selected GPU window. Preserve earlier device work
        # when describing activity at API entry or a previous same-stream event.
        launch, nvtx = launch_facts(
            export,
            selected,
            device_events,
            start_ns,
            end_ns,
            strings,
            processes,
            max_examples,
        )
        gpu_info = []
        for row in export.rows(
            "TARGET_INFO_GPU",
            (
                "id",
                "name",
                "totalMemory",
                "l2CacheSize",
                "smCount",
                "computeMajor",
                "computeMinor",
            ),
        ):
            if row.get("id") in scoped_devices:
                row.pop("native_row", None)
                gpu_info.append(row)
        unknown_gpu_tables = [
            t
            for t in export.tables.values()
            if t.startswith("CUPTI_ACTIVITY_KIND_")
            and any(k in t for k in ("KERNEL", "MEMCPY", "MEMSET"))
            and not any(t in names for names in ACTIVITY_TABLES.values())
        ]
        if unknown_gpu_tables:
            warnings.append(
                "Unrecognized possible GPU activity tables: "
                + ", ".join(unknown_gpu_tables)
            )
        present_tables = set(export.tables.values())
        absent_kinds = [
            kind
            for kind, names in ACTIVITY_TABLES.items()
            if not present_tables.intersection(names)
        ]
        if absent_kinds:
            warnings.append(
                "No native activity table for: "
                + ", ".join(absent_kinds)
                + "; their zero counts and durations mean none recorded, not measured absence"
            )
        spec = importlib.util.spec_from_file_location(
            "_jax_nsight_host_activity", Path(__file__).with_name("host_activity.py")
        )
        host_module = importlib.util.module_from_spec(spec)
        previous_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec.loader.exec_module(host_module)
        finally:
            sys.dont_write_bytecode = previous_bytecode
        host = host_module.analyze(
            connection,
            start_ns,
            end_ns,
            global_pids={
                e["globalpid"] for e in selected if e.get("globalpid") is not None
            },
            global_tids=host_threads,
            max_threads=max_host_threads,
            max_examples=max_examples,
        )
        result = {
            "schema_version": 1,
            "source": {
                "sqlite": str(path),
                "sha256": fingerprint,
                "bytes": before.st_size,
                "adapter": "Nsight Systems native CUPTI activity SQLite tables (nanosecond start/end)",
                "tables_used": export.used,
            },
            "scope": {
                "devices": scoped_devices,
                "requested_devices": sorted(devices),
                "requested_pids": sorted(pids),
                "selected_processes": [
                    processes.get(g, {"global_pid": str(g), "pid": None})
                    for g in sorted(
                        {
                            e["globalpid"]
                            for e in selected
                            if e.get("globalpid") is not None
                        }
                    )
                ],
                "selected_streams": [
                    {
                        "device": d,
                        "global_pid": str(p) if p is not None else None,
                        "context": str(c),
                        "stream": str(s),
                    }
                    for d, p, c, s in sorted(
                        {
                            (
                                e["deviceid"],
                                e.get("globalpid"),
                                e.get("contextid"),
                                e.get("streamid"),
                            )
                            for e in selected
                        },
                        key=str,
                    )
                ],
                "collection_completeness": "not established",
                "gpu_info": gpu_info,
            },
            "window": {
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_ns": duration,
                "basis": "first-to-last selected GPU activity"
                if inferred
                else "caller-supplied boundaries",
                "inferred": inferred,
                "logical_steps": steps,
                "step_count_provenance": "caller declared" if steps else None,
                "normalization_basis": "Selected-window aggregates divided by declared completed logical steps; individual step boundaries are not inferred"
                if steps
                else None,
                "intersecting_rows": len(selected),
                "partially_clipped_rows": partial,
            },
            "totals": dict(
                summary,
                event_counts=dict(counts),
                summed_kernel_duration_ns=sum(k["summed_duration_ns"] for k in kernels),
                summed_copy_duration_ns=sum(
                    c["summed_duration_ns"] for c in copy_groups
                ),
                summed_memset_duration_ns=sum(
                    min(e["end"], end_ns) - max(e["start"], start_ns)
                    for e in selected
                    if e["kind"] == "memset"
                ),
                per_step=None,
                **selected_kind_facts,
            ),
            "devices": device_results,
            "kernels": sorted(
                kernels, key=lambda k: k["summed_duration_ns"], reverse=True
            ),
            "copies": sorted(
                copy_groups, key=lambda c: c["summed_duration_ns"], reverse=True
            ),
            "launches": launch,
            "nvtx": nvtx,
            "host_activity": host,
            "event_sequence": event_sequence(
                selected, enums, processes, start_ns, end_ns, min(12, max_examples)
            ),
            "selected_gpu_intervals": interval_examples,
            "normalization": {
                "logical_steps": steps,
                "denominator": "Caller-declared completed logical work of the selected workload in this window",
                "scope": "Every per_step object, including all-device and other-process groups, divides window totals by this same selected-workload count; it is not the other process's own step mean. Unknown count leaves every per_step object null; no individual step boundaries are inferred.",
            },
            "classification": {
                "communication_kernel_pattern": COMMUNICATION_KERNEL.pattern,
                "basis": "Kernel name match, case-insensitive; every other kernel counts as compute",
            },
            "families": _families().breakdown(selected, start_ns, end_ns),
            "exposed_by_collective": _families().exposed_by_collective(
                selected, start_ns, end_ns
            ),
            "warnings": warnings,
            "limitations": LIMITATIONS,
        }
        result["totals"]["per_step"] = normalized_totals(
            result["totals"], start_ns, end_ns, steps
        )
        if source_manifest:
            manifest_path = Path(source_manifest).expanduser().resolve()
            manifest = json.loads(manifest_path.read_text())
            if not isinstance(manifest, dict):
                raise InputError("source manifest must be a JSON object")
            status = manifest.get("status")
            normalized = (
                status.strip().casefold().replace("-", "_").replace(" ", "_")
                if isinstance(status, str)
                else None
            )
            success = normalized in ("succeeded", "success", "completed", "complete")
            noncompletion = normalized in (
                "failed",
                "failure",
                "error",
                "incomplete",
                "cancelled",
                "canceled",
                "interrupted",
                "timeout",
                "timed_out",
                "aborted",
                "not_started",
                "running",
                "pending",
                "prepared",
            )
            result["source"]["supplied_manifest"] = {
                "path": str(manifest_path),
                "sha256": digest(manifest_path),
                "action": manifest.get("action"),
                "status": status,
                "completion_assessment": "declared_success"
                if success
                else "declared_noncompletion"
                if noncompletion
                else "not_established",
                "association": "Caller-supplied provenance; no executable/event association inferred",
            }
            if noncompletion:
                warnings.append(
                    "Supplied manifest explicitly does not declare successful completion; inspect its diagnostics"
                )
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise InputError(
                "SQLite export changed during analysis; analyze a completed export"
            )
        return result
    finally:
        connection.close()


def gpu_summary(result, full_path, full_sha256, *, kernel_limit=8, process_limit=16):
    """Bounded projection of computed interval and native host/API observations."""
    integer(kernel_limit, "kernel_limit", 0)
    integer(process_limit, "process_limit", 1)
    total_fields = (
        "event_counts",
        "intersecting_rows",
        "partially_clipped_rows",
        "summed_kernel_duration_ns",
        "summed_copy_duration_ns",
        "summed_memset_duration_ns",
        "activity_union_ns",
        "inactive_ns",
        "activity_fraction",
        "per_step",
        "kernel_union_ns",
        "copy_union_ns",
        "memset_union_ns",
        "kernel_copy_overlap_ns",
        "kernel_memset_overlap_ns",
        "copy_memset_overlap_ns",
        "communication_kernel_count",
        "summed_communication_duration_ns",
        "communication_kernel_union_ns",
        "compute_kernel_union_ns",
        "exposed_communication_ns",
    )
    devices = []

    def bounded_name(entry):
        if isinstance(entry.get("name"), str) and len(entry["name"]) > 256:
            name = entry["name"]
            entry.update(
                name=name[:256],
                name_truncated=True,
                full_name_sha256=hashlib.sha256(name.encode()).hexdigest(),
            )
        return entry

    def inventory(rows, returned, pointer, *, total=...):
        total = len(rows) if total is ... else total
        return {
            "total": total,
            "retained_in_full": len(rows),
            "returned": len(returned),
            "truncated": None if total is None else total > len(returned),
            "full_json_pointer": pointer,
        }

    def intervals(record, pointer):
        rows = record["intervals_ns"]
        kept = rows[:kernel_limit]
        return dict(
            intervals_ns=kept,
            total_intervals=record["total_intervals"],
            returned_intervals=len(kept),
            truncated=record["total_intervals"] > len(kept),
            full_json_pointer=pointer,
        )

    for device in result["devices"]:
        entry = {key: device[key] for key in ("device", *total_fields)}
        ordered = sorted(
            device["processes"],
            key=lambda p: (
                not p["selected"],
                -p["activity_union_ns"],
                p["global_pid"] is None,
                p["global_pid"] or "",
            ),
        )
        returned = ordered[:process_limit]
        entry["processes"] = [
            bounded_name(
                {
                    key: process[key]
                    for key in (
                        "global_pid",
                        "pid",
                        "name",
                        "identity_status",
                        "selected",
                        *total_fields,
                    )
                }
            )
            for process in returned
        ]
        entry["process_inventory"] = {
            "total_processes": len(ordered),
            "returned_processes": len(returned),
            "selected_processes": sum(p["selected"] for p in ordered),
            "returned_selected_processes": sum(p["selected"] for p in returned),
            "unknown_identity_groups": sum(p["global_pid"] is None for p in ordered),
            "truncated": len(returned) < len(ordered),
        }
        devices.append(entry)
    kernels = []
    for index, kernel in enumerate(result["kernels"][:kernel_limit]):
        entry = dict(kernel, full_record_index=index)
        if len(entry["name"]) > 256:
            entry.update(
                name=entry["name"][:256],
                name_truncated=True,
                full_name_sha256=hashlib.sha256(kernel["name"].encode()).hexdigest(),
            )
        kernels.append(entry)
    copies = []
    for copy in result["copies"][:kernel_limit]:
        row = dict(copy)
        if len(row["direction"]) > 256:
            row.update(
                direction=row["direction"][:256],
                direction_truncated=True,
                full_direction_sha256=hashlib.sha256(
                    copy["direction"].encode()
                ).hexdigest(),
            )
        copies.append(row)
    scope = {
        key: result["scope"][key]
        for key in (
            "devices",
            "requested_devices",
            "requested_pids",
            "collection_completeness",
            "gpu_info",
        )
    }
    selected_processes = result["scope"]["selected_processes"]
    scope["selected_processes"] = [
        bounded_name(dict(p)) for p in selected_processes[:process_limit]
    ]
    scope["selected_process_inventory"] = {
        "total_processes": len(selected_processes),
        "returned_processes": len(scope["selected_processes"]),
        "truncated": len(selected_processes) > process_limit,
    }
    scope["selected_stream_count"] = len(result["scope"]["selected_streams"])
    interval_source = result["selected_gpu_intervals"]
    interval_facts = {
        key: interval_source[key]
        for key in ("scope", "scalar_totals_complete", "example_limit")
    }
    interval_facts.update(
        example_limit=kernel_limit,
        retained_full_example_limit=interval_source["example_limit"],
        basis="Earliest merged half-open interval witnesses; full JSON also has a fixed witness cap. Scalar totals/counts remain complete; source.sqlite/source.sha256 identify the population for further queries.",
    )
    for key in ("activity", "inactive"):
        interval_facts[key] = intervals(
            interval_source[key], f"/selected_gpu_intervals/{key}/intervals_ns"
        )
    interval_facts["by_kind"] = {
        key: intervals(value, f"/selected_gpu_intervals/by_kind/{key}/intervals_ns")
        for key, value in interval_source["by_kind"].items()
    }
    launch_source = result["launches"]
    launches = {
        key: launch_source[key]
        for key in (
            "counts",
            "linked_api_duration_ns",
            "gpu_start_minus_api_return_ns",
            "annotation_group_coverage",
            "queue_state",
            "process_link_adapter",
        )
    }
    launches["annotation_group_coverage"] = {
        key: value
        for key, value in launches["annotation_group_coverage"].items()
        if key != "scope"
    }
    launches["coverage_full_json_pointer"] = "/launches/annotation_group_coverage"
    entry = dict(launch_source["api_entry_device_activity"])
    entry["by_device"] = entry["by_device"][:kernel_limit]
    entry["device_inventory"] = inventory(
        launch_source["api_entry_device_activity"]["by_device"],
        entry["by_device"],
        "/launches/api_entry_device_activity/by_device",
    )
    launches["api_entry_device_activity"] = entry
    launches["examples"] = []
    for example in launch_source["examples"][:kernel_limit]:
        row = {
            key: value for key, value in example.items() if key != "enclosing_host_nvtx"
        }
        symbol = bounded_name({"name": row["kernel"]})
        row["kernel"] = symbol.pop("name")
        row.update({"kernel_" + key: value for key, value in symbol.items()})
        row["api"] = bounded_name(dict(row["api"]))
        launches["examples"].append(row)
    launches["example_inventory"] = inventory(
        launch_source["examples"],
        launches["examples"],
        "/launches/examples",
        total=launch_source["counts"].get("unique_api_links", 0),
    )
    launches["example_inventory"]["basis"] = (
        "Retained native examples sample distinct kernel names; counts and endpoint distributions cover all linked selected kernels"
    )
    host_source = result["host_activity"]
    host = {
        key: host_source[key]
        for key in (
            "window",
            "capabilities",
            "thread_count_total",
            "excluded_rows",
            "warnings",
        )
    }
    host["limitations"] = [
        "CUDA/OSRT intervals can overlap or include waits; unions are not CPU execution or a critical path.",
        "Sample counts, unclassified remainder and missing capabilities do not establish Python time or the cause of GPU gaps.",
        "Full host JSON retains range/callchain detail and its own row/thread limits; omitted evidence is not repaired here.",
    ]
    host["scope"] = dict(host_source["scope"])
    host["selector_inventories"] = {}
    for key in ("requested_global_pids", "requested_global_tids"):
        values = host["scope"][key]
        if values is not None:
            host["scope"][key] = values[:process_limit]
            host["selector_inventories"][key] = inventory(
                values, values[:process_limit], f"/host_activity/scope/{key}"
            )
    host["threads"] = []
    for index, thread in enumerate(host_source["threads"][:process_limit]):
        row = {
            key: thread[key]
            for key in (
                "global_tid",
                "global_pid",
                "pid",
                "process_mapping",
                "recorded_host_interval_union_ns",
                "cpu_busy_time_ns",
                "unattributed_host_interval",
            )
        }
        row["thread_names"] = [
            name[:256] for name in thread["thread_names"][:kernel_limit]
        ]
        row["thread_name_inventory"] = inventory(
            thread["thread_names"],
            row["thread_names"],
            f"/host_activity/threads/{index}/thread_names",
        )
        row["thread_name_inventory"]["characters_truncated"] = any(
            len(name) > 256 for name in thread["thread_names"][:kernel_limit]
        )
        for category in ("cuda_api", "osrt"):
            original = thread[category]
            group = {
                key: value for key, value in original.items() if key != "top_calls"
            }
            group["top_calls"] = [
                bounded_name(dict(call))
                for call in original["top_calls"][:kernel_limit]
            ]
            group["truncated"] = original["truncated"] or len(group["top_calls"]) < len(
                original["top_calls"]
            )
            group["lookup"] = inventory(
                original["top_calls"],
                group["top_calls"],
                f"/host_activity/threads/{index}/{category}/top_calls",
                total=original["group_count"],
            )
            row[category] = group
        samples = thread["cpu_samples"]
        sample_lists = (
            "any_frame_module_samples",
            "lowest_depth_module_samples",
            "lowest_depth_symbol_samples",
        )
        row["cpu_samples"] = {
            key: value for key, value in samples.items() if key not in sample_lists
        }
        for key in sample_lists:
            row["cpu_samples"][key] = [
                bounded_name(dict(item)) for item in samples[key][:kernel_limit]
            ]
        row["cpu_samples"]["truncated"] = samples["truncated"] or any(
            len(samples[key]) > kernel_limit for key in sample_lists
        )
        row["cpu_samples"]["inventories"] = {
            key: inventory(
                samples[key],
                row["cpu_samples"][key],
                f"/host_activity/threads/{index}/cpu_samples/{key}",
                total=(
                    samples["module_group_count"]
                    if key == "any_frame_module_samples"
                    else samples["lowest_depth_module_group_count"]
                    if key == "lowest_depth_module_samples"
                    else samples["symbol_group_count"]
                ),
            )
            for key in sample_lists
        }
        row["cpu_samples"]["full_json_pointer"] = (
            f"/host_activity/threads/{index}/cpu_samples"
        )
        host["threads"].append(row)
    host["thread_inventory"] = inventory(
        host_source["threads"],
        host["threads"],
        "/host_activity/threads",
        total=host_source["thread_count_total"],
    )
    host["threads_returned"] = len(host["threads"])
    host["threads_truncated"] = host["thread_inventory"]["truncated"]
    host["cpu_execution_time_ns"] = None
    host["cpu_execution_time_status"] = (
        "Not measured by API/OSRT intervals, uncovered time or sample counts"
    )
    return {
        "schema_version": 1,
        "facts_revision": 3,
        "artifact_type": "nsight_systems_gpu_facts",
        "units": {
            "time": "ns",
            "bytes": "bytes",
            "counts": "intersecting native event rows",
            "activity_fraction": "dimensionless; recorded activity, not physical utilization",
        },
        "source": {
            key: value
            for key, value in result["source"].items()
            if key not in ("tables_used", "adapter")
        },
        "scope": scope,
        "window": result["window"],
        "normalization": result["normalization"],
        "totals": result["totals"],
        "devices": devices,
        "selected_gpu_intervals": interval_facts,
        "launches": launches,
        "host_activity": host,
        "process_inventory_scope": "Exact globalPid groups seen anywhere on selected devices; null is an unattributed bucket that may contain multiple processes. Facts use the selected window. Selected groups rank first, then union duration. Truncation is explicit; totals stay complete; process unions are not additive.",
        "copies": copies,
        "copy_inventory": {
            "total_groups": len(result["copies"]),
            "returned_groups": len(copies),
            "truncated": len(copies) < len(result["copies"]),
            "full_json_pointer": "/copies",
            "basis": "Selected copy groups by clipped summed duration; copy totals remain complete",
        },
        "copy_bytes_scope": "Known native-event bytes from fully contained copies only; intersecting copy counts/durations include boundary-clipped events, whose bytes are not apportioned. Unknown fully contained byte counts are reported separately.",
        "kernels": kernels,
        "kernel_ranking": {
            "basis": "Selected clipped summed kernel durations, descending; overlaps remain",
            "total_groups": len(result["kernels"]),
            "returned_groups": len(kernels),
            "truncated": len(kernels) < len(result["kernels"]),
        },
        "classification": result["classification"],
        "warnings": result["warnings"],
        "limitations": result["limitations"],
        "full_artifact": {
            "path": str(Path(full_path).expanduser().resolve()),
            "sha256": full_sha256,
            "json_pointers": {
                "kernels": "/kernels",
                "copies": "/copies",
                "selected_processes": "/scope/selected_processes",
                "selected_streams": "/scope/selected_streams",
                "launch_examples": "/launches/examples",
                "annotation_groups": "/launches/annotation_groups",
                "host_threads": "/host_activity/threads",
                "gpu_event_examples": "/event_sequence/events",
                "device_processes": [
                    {
                        "device": device["device"],
                        "pointer": f"/devices/{index}/processes",
                    }
                    for index, device in enumerate(result["devices"])
                ],
            },
            "details": "Complete scalar aggregates and symbols; interval, native-event and host proof lists retain their own bounds/omission counts. Query the fingerprinted SQLite for population detail beyond retained witnesses.",
        },
    }


def new_outputs(output, summary_output, inputs):
    """Validate every destination before writing either requested artifact."""
    if summary_output and not output:
        raise InputError(
            "--summary-output requires --output for the linked full artifact"
        )
    paths = [
        Path(value).expanduser().absolute()
        for value in (output, summary_output)
        if value
    ]
    resolved = [path.resolve() for path in paths]
    protected = {Path(value).expanduser().resolve() for value in inputs if value}
    if len(set(resolved)) != len(resolved) or protected.intersection(resolved):
        raise InputError(
            "Output paths must be distinct from one another and from input files"
        )
    for path in paths:
        if path.exists() or path.is_symlink():
            raise InputError("Output already exists: " + str(path))
        if not path.parent.is_dir():
            raise InputError("Output parent directory is missing: " + str(path.parent))
    return paths


def human_summary(result):
    window = result["window"]
    total = result["totals"]

    def short(value, limit=120):
        value = str(value).replace("\n", " ").replace("\r", " ")
        return value if len(value) <= limit else value[: limit - 3] + "..."

    def brief(values):
        return (
            ", ".join(map(str, values[:4]))
            + (f" (+{len(values)-4} more)" if len(values) > 4 else "")
            or "unresolved"
        )

    gpu_names = {g.get("id"): g.get("name") for g in result["scope"]["gpu_info"]}
    devices = [
        str(d) + (f" ({short(gpu_names[d],48)})" if gpu_names.get(d) else "")
        for d in result["scope"]["devices"]
    ]
    pids = [
        p["pid"] if p.get("pid") is not None else "globalPid=" + p["global_pid"]
        for p in result["scope"]["selected_processes"]
    ]
    lines = [
        f"GPU scope: {brief(devices)}; selected PIDs: {brief(pids)}; streams: {len(result['scope']['selected_streams'])}",
        f"Window: [{window['start_ns']}, {window['end_ns']}) ns; {window['duration_ns']/1e6:.6g} ms ({window['basis']}); steps: {window['logical_steps'] or 'not supplied'}",
        f"Selected activity: kernels={total['event_counts'].get('kernel',0)}, copies={total['event_counts'].get('memcpy',0)}, union={total['activity_union_ns']/1e6:.6g} ms; summed kernels={total['summed_kernel_duration_ns']/1e6:.6g} ms",
        f"Communication kernels: {total['communication_kernel_count']}, union={total['communication_kernel_union_ns']/1e6:.6g} ms, exposed (no other kernel running)={total['exposed_communication_ns']/1e6:.6g} ms",
    ]
    means = total.get("per_step")
    if means:
        lines.extend(
            [
                f"Mean per declared completed step: kernels={means['kernel_count']:.6g}, copies={means['copy_count']:.6g}; summed kernels={means['summed_kernel_duration_ns']/1e6:.6g} ms, summed copies={means['summed_copy_duration_ns']/1e6:.6g} ms; selected union={means['activity_union_ns']/1e6:.6g} ms, selected inactive={means['inactive_ns']/1e6:.6g} ms, window={means['window_ns']/1e6:.6g} ms.",
                "Normalization uses selected-window aggregates; individual step boundaries are not inferred.",
            ]
        )
    lines.append(
        "Device | activity % (all captured processes) | recorded inactive ms | inactive gaps | median gap us"
    )
    for device in result["devices"][:4]:
        gaps = device["inactive_intervals"]
        median = "n/a" if gaps["median_ns"] is None else f"{gaps['median_ns']/1e3:.6g}"
        lines.append(
            f"{device['device']} | {100*device['activity_fraction']:.3g} | {device['inactive_ns']/1e6:.6g} | {gaps['n']} | {median}"
        )
    if len(result["devices"]) > 4:
        lines.append(f"{len(result['devices'])-4} more devices in JSON")
    lines.append(
        "Device / globalPID / PID | kernels / copies / memsets | process union ms / inactive ms"
    )
    for device in result["devices"][:4]:
        for process in device["processes"][:4]:
            counts = process["event_counts"]
            lines.append(
                f"{device['device']} / {process['global_pid']} / {process['pid']} | {counts['kernel']} / {counts['memcpy']} / {counts['memset']} | {process['activity_union_ns']/1e6:.6g} / {process['inactive_ns']/1e6:.6g}"
            )
        if len(device["processes"]) > 4:
            lines.append(
                f"{len(device['processes'])-4} more processes on device {device['device']} in JSON"
            )
    lines.append(
        "Process unions can overlap; use the device union for all captured work."
    )
    lines.append(
        "Process inventory can include work recorded elsewhere in the export; zero counts mean no overlap with this window."
    )
    if result["copies"]:
        lines.append(
            "Device | copy direction | count | count/step | known contained bytes | bytes/step"
        )
        for copy in result["copies"][:3]:
            per_step = (
                "n/a"
                if copy["count_per_step"] is None
                else f"{copy['count_per_step']:.6g}"
            )
            byte_step = (
                "n/a"
                if copy["bytes_per_step"] is None
                else f"{copy['bytes_per_step']:.12g}"
            )
            lines.append(
                f"{copy['device']} | {short(copy['direction'],48)} | {copy['count']} | {per_step} | {copy['bytes_fully_contained']} | {byte_step}"
            )
        if len(result["copies"]) > 3:
            lines.append(f"{len(result['copies'])-3} more copy groups in JSON")
    if result.get("families"):
        lines.append(
            "Family | rows | summed ms | union ms (name-based families; overlapping kernels count in both)"
        )
        for group in result["families"][:8]:
            extra = ""
            if group.get("collectives"):
                extra = (
                    " ["
                    + "; ".join(
                        f"{name} {sub['summed_ns']/1e6:.6g} ms in {sub['count']}"
                        for name, sub in group["collectives"].items()
                    )
                    + "]"
                )
            lines.append(
                f"{group['family']} | {group['count']} | {group['summed_ns']/1e6:.6g} | {group['union_ns']/1e6:.6g}{extra}"
            )
    if result.get("exposed_by_collective"):
        lines.append(
            "Exposed by collective type (union with no compute kernel / union): "
            + "; ".join(
                f"{name} {row['exposed_ns']/1e6:.6g} of {row['union_ns']/1e6:.6g} ms"
                for name, row in result["exposed_by_collective"].items()
            )
        )
    lines.append("Kernel | count | summed us (overlap not removed)")
    for kernel in result["kernels"][:10]:
        lines.append(
            f"{short(kernel['name'])} | {kernel['count']} | {kernel['summed_duration_ns']/1e3:.6g}"
        )
    sequence = result.get("event_sequence", {})
    if sequence.get("events"):
        lines.append(
            f"GPU event sequence: first {sequence['returned_events']}/{sequence['total_selected_events']} by start timestamp; truncated={sequence['truncated']}; overlaps are not dependencies; bytes are full native-event counts."
        )
        lines.append(
            "Native start..end ns | kind / name or direction | device/globalPID/context/stream | bytes | native table:row"
        )
        for event in sequence["events"]:
            description = event.get("direction", event["name"])
            scope = "/".join(
                str(event[key]) for key in ("device", "global_pid", "context", "stream")
            )
            lines.append(
                f"{event['start_ns']}..{event['end_ns']} | {event['kind']} / {short(description,72)} | {scope} | {event.get('bytes','—')} | {event['native']['table']}:{event['native']['row_ordinal']}"
            )
    launches = result.get("launches", {})
    annotation = launches.get("annotation_group_coverage")
    if annotation:
        lines.append(
            f"Native host annotation groups: {annotation['annotation_groups']}; linked kernels {annotation['grouped_kernel_events']}/{annotation['kernel_events']}, distinct APIs {annotation['unique_host_api_rows']}; module+Thunk {annotation['module_and_thunk_kernel_events']}, module-only {annotation['module_only_kernel_events']} (full counts/proof in JSON)."
        )
    entry = launches.get("api_entry_device_activity")
    if entry:
        lines.append(
            f"At correlated API entry: no recorded device activity for {entry['kernel_links_no_recorded_activity_at_api_entry']}/{entry['kernel_links_evaluated']} linked kernels ({entry['unique_api_device_entries_no_recorded_activity']}/{entry['unique_api_device_entries']} unique API/device entries); queue state: unknown (not observed)."
        )
        signed = launches["gpu_start_minus_api_return_ns"]
        lines.append(
            f"GPU start precedes API return for {signed['negative_count']}/{signed['n']} links: endpoint ordering/overlap only, not queue occupancy or submission latency."
        )
    host = result.get("host_activity", {})
    if host.get("threads"):

        def milliseconds(value):
            return "unavailable" if value is None else f"{value/1e6:.6g}"

        lines.append(
            "Host thread | CUDA API union ms | OSRT call union ms | CPU samples (counts) | CPU busy time"
        )
        for thread in host["threads"][:3]:
            lines.append(
                f"{thread['global_tid']} | {milliseconds(thread['cuda_api']['union_ns'])} | {milliseconds(thread['osrt']['union_ns'])} | {thread['cpu_samples']['sample_count']} | not measured"
            )
            calls = thread["osrt"].get("top_calls", [])
            if calls:
                lines.append(
                    "  OSRT: "
                    + short(calls[0]["name"], 80)
                    + "; call intervals can include blocked time"
                )
        lines.append(
            "Host categories can overlap; call intervals and sample counts do not measure CPU utilization. Full thread inventory/scopes are in host_activity JSON."
        )
    lines.extend("Warning: " + warning for warning in result["warnings"])
    lines.append(
        "Recorded activity is not a dependency critical path, application timing, or a hardware-bottleneck classification. Full scope/limits and native identities are in JSON."
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sqlite", help="Completed native Nsight Systems SQLite export")
    parser.add_argument(
        "--output",
        help="New full-analysis JSON file. Stdout then shows a compact text summary",
    )
    parser.add_argument(
        "--summary-output",
        help="New bounded GPU/host facts JSON linked to full --output",
    )
    parser.add_argument(
        "--summary-limit",
        type=int,
        default=8,
        help="Maximum displayed groups/examples per bounded facts inventory (default 8); scalar totals stay complete",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="Declared number of completed logical steps in the window",
    )
    parser.add_argument("--start-ns", type=int)
    parser.add_argument("--end-ns", type=int)
    parser.add_argument(
        "--device",
        type=int,
        action="append",
        dest="devices",
        help="Select device ID; repeatable, default all recorded",
    )
    parser.add_argument(
        "--pid",
        type=int,
        action="append",
        dest="pids",
        help="Select captured OS PID via PROCESSES; repeatable",
    )
    parser.add_argument(
        "--source-manifest",
        help="Retain a supplied capture/export manifest fingerprint",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=12,
        help="Maximum detailed native API/NVTX examples (default 12)",
    )
    parser.add_argument(
        "--host-thread",
        type=int,
        action="append",
        dest="host_threads",
        help="Exact native globalTid for host inventory; repeatable, within selected GPU processes",
    )
    parser.add_argument(
        "--max-host-threads",
        type=int,
        default=8,
        help="Maximum host thread records (default 8); full count/truncation retained",
    )
    args = parser.parse_args(argv)
    try:
        paths = new_outputs(
            args.output, args.summary_output, (args.sqlite, args.source_manifest)
        )
        integer(args.summary_limit, "summary_limit", 1)
        result = analyze(
            args.sqlite,
            start_ns=args.start_ns,
            end_ns=args.end_ns,
            steps=args.steps,
            devices=args.devices,
            pids=args.pids,
            source_manifest=args.source_manifest,
            max_examples=args.max_examples,
            host_threads=args.host_threads,
            max_host_threads=args.max_host_threads,
        )
        serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            with paths[0].open("x", encoding="utf-8") as stream:
                stream.write(serialized)
            if args.summary_output:
                compact = gpu_summary(
                    result,
                    paths[0],
                    digest(paths[0]),
                    kernel_limit=args.summary_limit,
                    process_limit=args.summary_limit,
                )
                compact_text = (
                    json.dumps(compact, allow_nan=False, separators=(",", ":")) + "\n"
                )
                with paths[1].open("x", encoding="utf-8") as stream:
                    stream.write(compact_text)
            print(human_summary(result), end="")
        else:
            print(serialized, end="")
    except (InputError, OSError, sqlite3.Error, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
