#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded native host-thread observations within a selected GPU time window."""

from collections import Counter, defaultdict


TABLES = {
    "cuda_runtime": "CUPTI_ACTIVITY_KIND_RUNTIME",
    "cuda_driver": "CUPTI_ACTIVITY_KIND_DRIVER",
    "osrt": "OSRT_API",
    "nvtx": "NVTX_EVENTS",
    "cpu_samples": "COMPOSITE_EVENTS",
    "sample_callchains": "SAMPLING_CALLCHAINS",
}


def _is_int(value):
    """True for an int that is not a bool (bool subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def ident(value):
    return '"' + value.replace('"', '""') + '"'


def number(value):
    if _is_int(value):
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def identities(values, name):
    if values is None:
        return None
    result = set()
    for value in values:
        parsed = number(value)
        if parsed is None or parsed < 0:
            raise ValueError(
                name + " must contain exact nonnegative native integer identities"
            )
        result.add(parsed)
    return result


def union_ns(intervals):
    total, left, right = 0, None, None
    for start, end in sorted(intervals):
        if left is None:
            left, right = start, end
        elif start > right:
            total += right - left
            left, right = start, end
        else:
            right = max(right, end)
    return total + (right - left if left is not None else 0)


class Native:
    def __init__(self, connection):
        self.connection = connection
        self.tables = {
            row[0].lower(): row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        self.cache = {}

    def columns(self, table):
        if table not in self.cache:
            actual = self.tables.get(table.lower())
            self.cache[table] = (
                {
                    row[1].lower(): row[1]
                    for row in self.connection.execute(
                        "PRAGMA table_info(" + ident(actual) + ")"
                    )
                }
                if actual
                else {}
            )
        return self.cache[table]

    def rows(self, table, fields, *, window=None, point=False, distinct=False):
        columns = self.columns(table)
        selected = [key.lower() for key in fields if key.lower() in columns]
        if not selected:
            return []
        sql = ("SELECT DISTINCT " if distinct else "SELECT ") + ",".join(
            ident(columns[key]) for key in selected
        )
        sql += " FROM " + ident(self.tables[table.lower()])
        args = ()
        if window:
            sql += (
                " WHERE "
                + ident(columns["start"])
                + (">=? AND " if point else "<? AND ")
            )
            sql += ident(columns["start" if point else "end"]) + (
                "<?" if point else ">?"
            )
            args = window if point else (window[1], window[0])
        return [dict(zip(selected, row)) for row in self.connection.execute(sql, args)]


def capability(native, table, required):
    columns = native.columns(table)
    missing = sorted(set(required) - set(columns))
    return {
        "available": not missing,
        "table": native.tables.get(table.lower()),
        "reason": (
            "table absent" if not columns else "missing columns: " + ", ".join(missing)
        )
        if missing
        else None,
    }


def grouped(rows, available, max_examples, key="top_calls"):
    if not available:
        return {
            "available": False,
            "event_count": None,
            "union_ns": None,
            key: [],
            "group_count": None,
            "truncated": False,
        }
    groups = defaultdict(list)
    for row in rows:
        groups[row[2]].append(row[:2])
    summary = [
        {
            "name": name,
            "event_count": len(intervals),
            "summed_clipped_ns": sum(end - start for start, end in intervals),
            "union_ns": union_ns(intervals),
        }
        for name, intervals in groups.items()
    ]
    summary.sort(key=lambda row: (-row["union_ns"], -row["event_count"], row["name"]))
    return {
        "available": True,
        "event_count": len(rows),
        "union_ns": union_ns([row[:2] for row in rows]),
        "interval_semantics": "observed API/range intervals; can include waiting and overlapping scopes, not measured CPU execution",
        key: summary[:max_examples],
        "group_count": len(summary),
        "truncated": len(summary) > max_examples,
    }


def analyze(
    connection,
    start_ns,
    end_ns,
    *,
    global_pids=None,
    global_tids=None,
    max_threads=8,
    max_examples=8,
):
    """Read only the selected window; never infer CPU work from API/range time.

    Process/thread filters contain full exported global identities. None means no
    filter; an empty collection selects no threads. Packed thread-to-process
    identities are accepted only after matching an exported full process ID.
    """
    if not _is_int(start_ns) or not _is_int(end_ns) or end_ns <= start_ns:
        raise ValueError("Host activity needs an increasing integer nanosecond window")
    if not _is_int(max_threads) or not 1 <= max_threads <= 1000:
        raise ValueError("max_threads must be between 1 and 1000")
    if not _is_int(max_examples) or not 0 <= max_examples <= 1000:
        raise ValueError("max_examples must be between 0 and 1000")
    selected_pids, selected_tids = (
        identities(global_pids, "global_pids"),
        identities(global_tids, "global_tids"),
    )
    native = Native(connection)
    strings = {
        row["id"]: row["value"]
        for row in native.rows("StringIds", ("id", "value"))
        if "id" in row and "value" in row
    }

    def label(value):
        if isinstance(value, str):
            return value
        return str(strings.get(value, f"<unresolved string id {value}>"))

    processes = {
        number(row.get("globalpid")): row
        for row in native.rows("PROCESSES", ("globalPid", "pid", "name"))
        if number(row.get("globalpid")) is not None
    }
    known_pids = set(processes)
    for table in (
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET",
    ):
        known_pids.update(
            value
            for row in native.rows(table, ("globalPid",), distinct=True)
            if (value := number(row.get("globalpid"))) is not None
        )
    names = defaultdict(set)
    for row in native.rows("ThreadNames", ("globalTid", "nameId", "name")):
        tid = number(row.get("globaltid"))
        if tid is not None:
            names[tid].add(label(row.get("nameid", row.get("name"))))
    capabilities = {}
    for category, table in TABLES.items():
        needed = (
            ("id", "symbol", "module", "stackdepth")
            if category == "sample_callchains"
            else (
                ("id", "start", "globaltid")
                if category == "cpu_samples"
                else ("start", "end", "globaltid")
            )
        )
        capabilities[category] = capability(native, table, needed)
    warnings, excluded, threads = [], Counter(), {}

    def thread_for(row):
        tid, gpid = number(row.get("globaltid")), number(row.get("globalpid"))
        if tid is None:
            excluded["missing_global_tid"] += 1
            return None
        if selected_tids is not None and tid not in selected_tids:
            return None
        basis = "native globalPid field"
        if gpid is None:
            candidate = tid & ~((1 << 24) - 1)
            gpid = candidate if candidate in known_pids else None
            basis = (
                "globalTid process component matched exact exported globalPid"
                if gpid is not None
                else "unresolved"
            )
        if selected_pids is not None and gpid not in selected_pids:
            if gpid is None:
                excluded["unresolved_process_with_process_filter"] += 1
            return None
        if tid not in threads:
            threads[tid] = {
                "global_tid": str(tid),
                "global_pid": str(gpid) if gpid is not None else None,
                "pid": processes.get(gpid, {}).get("pid"),
                "thread_names": sorted(names[tid]),
                "process_mapping": basis,
                "intervals": defaultdict(list),
                "samples": {},
            }
        elif threads[tid]["global_pid"] != (str(gpid) if gpid is not None else None):
            excluded["conflicting_process_identity"] += 1
            return None
        return threads[tid]

    for category in ("cuda_runtime", "cuda_driver", "osrt", "nvtx"):
        if not capabilities[category]["available"]:
            continue
        table = TABLES[category]
        fields = (
            "start",
            "end",
            "globalTid",
            "globalPid",
            "nameId",
            "name",
            "text",
            "textId",
            "endGlobalTid",
        )
        for row in native.rows(table, fields, window=(start_ns, end_ns)):
            start, end = row.get("start"), row.get("end")
            if not _is_int(start) or not _is_int(end) or end <= start:
                excluded[category + "_invalid_interval"] += 1
                continue
            if category == "nvtx" and row.get("endglobaltid") not in (
                None,
                0,
                row.get("globaltid"),
            ):
                excluded["cross_thread_nvtx_ranges"] += 1
                continue
            thread = thread_for(row)
            if thread is None:
                continue
            value = (
                (row.get("text") if row.get("text") is not None else row.get("textid"))
                if category == "nvtx"
                else row.get("nameid", row.get("name"))
            )
            thread["intervals"][category].append(
                (max(start, start_ns), min(end, end_ns), label(value))
            )

    sample_threads = {}
    if capabilities["cpu_samples"]["available"]:
        for row in native.rows(
            TABLES["cpu_samples"],
            ("id", "start", "globalTid", "globalPid"),
            window=(start_ns, end_ns),
            point=True,
        ):
            if not _is_int(row.get("start")):
                continue
            thread = thread_for(row)
            if thread is not None:
                thread["samples"][row["id"]] = []
                sample_threads[row["id"]] = thread
    if sample_threads and capabilities["sample_callchains"]["available"]:
        # Join in SQLite so an existing capture's unrelated callchains are not loaded.
        samples, frames = (
            native.columns(TABLES["cpu_samples"]),
            native.columns(TABLES["sample_callchains"]),
        )
        sample_table, frame_table = (
            ident(native.tables[TABLES[key].lower()])
            for key in ("cpu_samples", "sample_callchains")
        )
        fields = ["id", "symbol", "module", "stackdepth"]
        sql = "SELECT " + ",".join("f." + ident(frames[key]) for key in fields)
        sql += (
            " FROM "
            + frame_table
            + " f JOIN "
            + sample_table
            + " s ON f."
            + ident(frames["id"])
            + "=s."
            + ident(samples["id"])
        )
        sql += (
            " WHERE s."
            + ident(samples["start"])
            + ">=? AND s."
            + ident(samples["start"])
            + "<?"
        )
        for raw in connection.execute(sql, (start_ns, end_ns)):
            row = dict(zip(fields, raw))
            thread = sample_threads.get(row["id"])
            if thread is not None and _is_int(row["stackdepth"]):
                thread["samples"][row["id"]].append(
                    (row["stackdepth"], label(row["module"]), label(row["symbol"]))
                )

    summaries = []
    for thread in threads.values():
        intervals = thread.pop("intervals")
        samples = thread.pop("samples")
        for category in ("cuda_runtime", "cuda_driver", "osrt", "nvtx"):
            thread[category] = grouped(
                intervals[category],
                capabilities[category]["available"],
                max_examples,
                "top_ranges" if category == "nvtx" else "top_calls",
            )
        thread["cuda_api"] = grouped(
            intervals["cuda_runtime"] + intervals["cuda_driver"],
            capabilities["cuda_runtime"]["available"]
            or capabilities["cuda_driver"]["available"],
            max_examples,
        )
        covered = union_ns([row[:2] for rows in intervals.values() for row in rows])
        thread["recorded_host_interval_union_ns"] = covered
        thread["cpu_busy_time_ns"] = None
        thread["unattributed_host_interval"] = {
            "duration_ns": end_ns - start_ns - covered,
            "classification": "unattributed",
            "cpu_busy_time_ns": None,
            "python_or_jax_dispatch_cpu_time_ns": None,
            "interpretation": "Remainder after subtracting the union of available recorded categories; its execution, waiting and language/runtime contributions are not measured by this subtraction.",
        }
        modules, first_modules, first_symbols = Counter(), Counter(), Counter()
        with_frames = 0
        for frames in samples.values():
            if not frames:
                continue
            with_frames += 1
            modules.update({frame[1] for frame in frames})
            first = min(frames)
            first_modules[first[1]] += 1
            first_symbols[first[2]] += 1

        def top(counter):
            return [
                {"name": name, "sample_count": count}
                for name, count in sorted(
                    counter.items(), key=lambda item: (-item[1], item[0])
                )[:max_examples]
            ]

        thread["cpu_samples"] = {
            "available": capabilities["cpu_samples"]["available"],
            "unit": "samples",
            "duration_ns": None,
            "callchains_available": capabilities["sample_callchains"]["available"],
            "sample_count": len(samples)
            if capabilities["cpu_samples"]["available"]
            else None,
            "with_callchain_count": with_frames
            if capabilities["sample_callchains"]["available"]
            and capabilities["cpu_samples"]["available"]
            else None,
            "any_frame_module_samples": top(modules),
            "lowest_depth_module_samples": top(first_modules),
            "lowest_depth_symbol_samples": top(first_symbols),
            "module_group_count": len(modules),
            "lowest_depth_module_group_count": len(first_modules),
            "symbol_group_count": len(first_symbols),
            "truncated": any(
                len(counter) > max_examples
                for counter in (modules, first_modules, first_symbols)
            ),
            "depth_basis": "lowest recorded stackDepth; sample counts are not durations",
        }
        summaries.append(thread)
    summaries.sort(
        key=lambda row: (
            -(row["cuda_api"]["union_ns"] or 0),
            -(row["cuda_api"]["event_count"] or 0),
            -(row["osrt"]["union_ns"] or 0),
            -(row["cpu_samples"]["sample_count"] or 0),
            int(row["global_tid"]),
        )
    )
    if excluded:
        warnings.append(
            "Some native rows were excluded; inspect excluded_rows for reasons"
        )
    return {
        "schema_version": 1,
        "window": {
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ns": end_ns - start_ns,
        },
        "scope": {
            "requested_global_pids": sorted(map(str, selected_pids))
            if selected_pids is not None
            else None,
            "requested_global_tids": sorted(map(str, selected_tids))
            if selected_tids is not None
            else None,
            "process_identity_basis": "exact native globalPid or globalTid process component validated against exported full globalPid; OS PID only from PROCESSES",
            "thread_order": "descending CUDA API union, CUDA API count, OSRT union, sample count",
        },
        "capabilities": capabilities,
        "thread_count_total": len(summaries),
        "threads_returned": min(len(summaries), max_threads),
        "threads_truncated": len(summaries) > max_threads,
        "threads": summaries[:max_threads],
        "excluded_rows": dict(excluded),
        "warnings": warnings,
        "limitations": [
            "Intervals are clipped to the selected GPU-coordinate window. Host activity can overlap GPU work and other threads.",
            "CUDA, OSRT and NVTX unions overlap; category durations must not be added as a critical-path breakdown.",
            "OSRT/API calls can block or wait. Their observed intervals are not CPU utilization or proof of a cause of GPU idle time.",
            "NVTX ranges label recorded host scopes; they do not establish source identity or GPU duration. Cross-thread ranges and incomplete/open ranges are excluded.",
            "Uncovered time is unclassified by these recorded categories, not a measured Python/interpreter contribution.",
            "Composite events and callchains are samples; module and symbol counts are not durations or a complete Python stack. Any-frame module counts can overlap.",
            "Absent tables/columns and capture completeness are not repaired by this analysis; inspect capability fields before interpreting zero counts.",
        ],
    }
