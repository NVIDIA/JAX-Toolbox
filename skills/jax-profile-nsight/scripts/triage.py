#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Identify each evidence file, record its fingerprint and print what it says, in one call.

For every input: size and SHA256 (kept in OUTPUT/inputs.json so check-report can confirm that
the inputs are unchanged), then the content or its analysis:
- Nsight Systems SQLite export: scope overview, or the full analysis with --pid/--device/--steps.
- SQL text backup of an export: restored into OUTPUT/export.sqlite with ATTACH and PRAGMA
  refused, then handled as an export.
- .nsys-rep: exported with the installed nsys when available, otherwise the export command.
- nsys stats / ncu CSV: GPU time by family, idle gaps, exposed communication, top kernels.
- Optimized HLO text: backends with their runtime kernel names, fusions and collectives.
- A native summary plus an HLO source index: the source correspondence (correlate).
- Python: the code with line numbers plus static JAX performance hints.
- JSON, CSV, logs and other text: the content, or an outline when large.
Nothing is executed from the inputs and no input is modified.
"""

import argparse
import ast
import contextlib
import datetime as dt
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys

VERBATIM_BYTES = 16 * 1024
VERBATIM_LINES = 400
TOTAL_BUDGET = 60 * 1024
SCRIPTS = Path(__file__).resolve().parent


def helper(name):
    spec = importlib.util.spec_from_file_location(
        "_jax_nsight_" + name.replace("-", "_"), SCRIPTS / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def sha256(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def files_of(paths):
    found = []
    for value in paths:
        path = Path(value).expanduser()
        if path.is_dir():
            found.extend(
                sorted(
                    p
                    for p in path.rglob("*")
                    if p.is_file()
                    and not p.is_symlink()
                    and "__pycache__" not in p.parts
                )
            )
        elif path.is_file():
            found.append(path)
        else:
            raise SystemExit("error: no such file or directory: %s" % value)
    unique, seen = [], set()
    for path in found:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def fingerprint(paths, output):
    record = output / "inputs.json"
    rows = [
        {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "mode": oct(path.stat().st_mode & 0o7777),
        }
        for path in paths
    ]
    if record.exists():
        previous = json.loads(record.read_text())
        known = {row["path"]: row for row in previous.get("files", [])}
        changed = [
            row["path"]
            for row in rows
            if row["path"] in known and known[row["path"]]["sha256"] != row["sha256"]
        ]
        added = [row for row in rows if row["path"] not in known]
        if added:
            previous["files"].extend(added)
            record.write_text(json.dumps(previous, indent=1) + "\n")
        return rows, changed
    record.write_text(
        json.dumps(
            {
                "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "purpose": "check-report verifies that these inputs are unchanged",
                "files": rows,
            },
            indent=1,
        )
        + "\n"
    )
    return rows, []


def head_bytes(path, size=4096):
    with open(path, "rb") as stream:
        return stream.read(size)


def kind_of(path):
    suffix = path.suffix.lower()
    head = head_bytes(path)
    text = head.decode("utf-8", errors="replace")
    if suffix == ".nsys-rep":
        return "nsys_report"
    if suffix in (".ncu-rep", ".ncu-repz"):
        return "ncu_report"
    if head.startswith(b"SQLite format 3"):
        return "sqlite"
    if b"\x00" in head:
        return "binary"
    if suffix == ".sql" or ("CREATE TABLE" in text and "INSERT INTO" in text):
        return (
            "sql_backup"
            if "CUPTI_ACTIVITY_KIND" in text or "TARGET_INFO" in text
            else "sql"
        )
    if re.search(r"^\s*HloModule\s", text, re.MULTILINE) or path.name.endswith(
        "after_optimizations.txt"
    ):
        return "hlo_text"
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    if suffix == ".py":
        return "python"
    return "text"


def json_role(data):
    if not isinstance(data, dict):
        return None
    if data.get("kind") == "hlo_source_index":
        return "source_index"
    launches = data.get("launches")
    if isinstance(launches, dict) and "annotation_groups" in launches:
        return "native_summary"
    return None


def numbered(text, limit=VERBATIM_LINES):
    lines = text.splitlines()
    shown = lines[:limit]
    width = len(str(len(shown)))
    body = "\n".join(
        "%*d  %s" % (width, number, line) for number, line in enumerate(shown, 1)
    )
    if len(lines) > limit:
        body += "\n... %d more lines" % (len(lines) - limit)
    return body


def outline(value, prefix="", depth=0, rows=None, limit=80):
    """Key paths with scalar values or container sizes, for JSON too large to print."""
    rows = [] if rows is None else rows
    if len(rows) >= limit:
        return rows
    if isinstance(value, dict):
        for key, item in value.items():
            path = "%s.%s" % (prefix, key) if prefix else str(key)
            if isinstance(item, (dict, list)) and depth < 3:
                rows.append("%s: %s(%d)" % (path, type(item).__name__, len(item)))
                outline(
                    item if isinstance(item, dict) else (item[0] if item else {}),
                    path + ("" if isinstance(item, dict) else "[0]"),
                    depth + 1,
                    rows,
                    limit,
                )
            else:
                rows.append("%s: %s" % (path, json.dumps(item)[:120]))
            if len(rows) >= limit:
                break
    elif isinstance(value, list) and value:
        outline(value[0], prefix + "[0]", depth + 1, rows, limit)
    return rows


# ---- Python hints -----------------------------------------------------------------------

SETTINGS = {
    "jax_enable_x64": "64-bit mode: float64/int64 arrays are much slower on most GPUs",
    "JAX_ENABLE_X64": "64-bit mode: float64/int64 arrays are much slower on most GPUs",
    "jax_debug_nans": "NaN checking: synchronizes and can re-run operations; for debugging only",
    "JAX_DEBUG_NANS": "NaN checking: synchronizes and can re-run operations; for debugging only",
    "jax_debug_infs": "Inf checking: synchronizes; for debugging only",
    "jax_disable_jit": "jit disabled: every operation dispatches eagerly",
    "JAX_DISABLE_JIT": "jit disabled: every operation dispatches eagerly",
    "jax_log_compiles": "compilation logging (useful to count recompilations)",
    "JAX_LOG_COMPILES": "compilation logging (useful to count recompilations)",
    "CUDA_LAUNCH_BLOCKING": "synchronous kernel launches: serializes host and GPU; for debugging only",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "GPU memory preallocation setting",
    "XLA_PYTHON_CLIENT_MEM_FRACTION": "GPU memory preallocation fraction",
    "XLA_PYTHON_CLIENT_ALLOCATOR": "allocator choice ('platform' is slow: allocates on demand)",
    "XLA_FLAGS": "XLA compiler flags",
    "jax_default_matmul_precision": "matmul precision setting",
    "jax_compilation_cache_dir": "persistent compilation cache",
    "NCCL_": "NCCL setting",
}
HOST_CALLS = {"float", "int", "bool", "complex"}
HOST_METHODS = {"item", "tolist", "__array__"}
HOST_FUNCTIONS = {
    "np.asarray",
    "np.array",
    "numpy.asarray",
    "numpy.array",
    "jax.device_get",
    "onp.asarray",
    "onp.array",
}
TIMERS = {
    "time.time",
    "time.perf_counter",
    "time.monotonic",
    "time.process_time",
    "timeit.default_timer",
    "perf_counter",
    "default_timer",
}


def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def names_in(node):
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def code_hints(text, limit=14):
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return ["not parsed as Python (%s); no hints" % exc.msg]
    hints = []
    jitted = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                target = (
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                )
                name = dotted(target) or ""
                if name.endswith(("jit", "pjit", "pmap")) or (
                    isinstance(decorator, ast.Call)
                    and any(
                        (dotted(arg) or "").endswith(("jit", "pjit"))
                        for arg in decorator.args
                    )
                ):
                    jitted.add(node.name)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            name = dotted(node.value.func) or ""
            if name.endswith(("jit", "pjit")):
                jitted.update(t.id for t in node.targets if isinstance(t, ast.Name))
    loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.For, ast.While, ast.AsyncFor))
    ]
    in_loop = set()
    for loop in loops:
        for child in ast.walk(loop):
            if child is not loop:
                in_loop.add(id(child))
    reported = set()

    def add(line, message):
        if (line, message) not in reported:
            reported.add((line, message))
            hints.append((line, message))

    has_block = "block_until_ready" in text
    for loop in loops:
        assigned_from_calls = set()
        for child in ast.walk(loop):
            if isinstance(child, ast.Assign) and isinstance(child.value, ast.Call):
                for target in child.targets:
                    assigned_from_calls |= names_in(target)
        eager = 0
        for child in ast.walk(loop):
            if not isinstance(child, ast.Call):
                continue
            name = dotted(child.func) or ""
            argument_names = (
                set().union(*(names_in(arg) for arg in child.args))
                if child.args
                else set()
            )
            device_like = bool(argument_names & assigned_from_calls)
            if name in HOST_CALLS and device_like:
                add(
                    child.lineno,
                    "%s(...) inside a loop converts a value to Python; if it is a device array, the host "
                    "waits for the GPU every iteration" % name,
                )
            elif name in HOST_FUNCTIONS and device_like:
                add(
                    child.lineno,
                    "%s(...) inside a loop copies a value to the host; if it is a device array, the host "
                    "waits for the GPU every iteration" % name,
                )
            elif (
                isinstance(child.func, ast.Attribute)
                and child.func.attr in HOST_METHODS
            ):
                add(
                    child.lineno,
                    ".%s() inside a loop reads a value on the host and waits for the GPU"
                    % child.func.attr,
                )
            elif name == "print" and device_like:
                add(
                    child.lineno,
                    "print(...) of a computed value inside a loop: printing a device array waits for the GPU",
                )
            elif name.endswith(("jax.jit", "jit", "pjit")) and name.split(".")[-1] in (
                "jit",
                "pjit",
            ):
                add(
                    child.lineno,
                    "%s(...) inside a loop creates a new jitted function each iteration: it retraces and "
                    "recompiles" % name,
                )
            elif (
                isinstance(child.func, ast.Attribute)
                and child.func.attr == "block_until_ready"
            ):
                add(
                    child.lineno,
                    "block_until_ready inside a loop waits for the GPU every iteration (right for latency "
                    "timing, a stall in training)",
                )
            if name.startswith(("jnp.", "jax.numpy.")):
                eager += 1
        if eager >= 3 and not any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in jitted
            for node in ast.walk(tree)
            if any(c is loop for c in ast.walk(node))
        ):
            add(
                loop.lineno,
                "%d jax.numpy calls per iteration of this Python loop run outside jit unless the "
                "enclosing function is jitted: one dispatch each" % eager,
            )
    timer_lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = dotted(node.func) or ""
            if name in TIMERS:
                timer_lines.append(node.lineno)
            if name.endswith("while_loop"):
                add(
                    node.lineno,
                    "lax.while_loop: unless XLA knows the trip count, the GPU copies the loop condition to "
                    "the host and waits on every iteration; fori_loop with static bounds or scan avoids it",
                )
            if name.endswith(
                (
                    "pure_callback",
                    "io_callback",
                    "debug.print",
                    "debug.callback",
                    "host_callback.call",
                    "id_tap",
                )
            ):
                add(
                    node.lineno,
                    "%s: a host callback inside compiled code makes a device-host round trip on each call"
                    % name.split(".")[-1],
                )
            for keyword in node.keywords:
                if keyword.arg in ("static_argnums", "static_argnames"):
                    add(
                        node.lineno,
                        "%s: every new value of a static argument triggers a new compilation"
                        % keyword.arg,
                    )
                if keyword.arg == "donate_argnums":
                    add(
                        node.lineno,
                        "donate_argnums: input buffers are reused for outputs",
                    )
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call):
                    for keyword in decorator.keywords:
                        if keyword.arg in ("static_argnums", "static_argnames"):
                            add(
                                node.lineno,
                                "%s on %s: every new value of a static argument triggers a new compilation"
                                % (keyword.arg, node.name),
                            )
    if timer_lines:
        if has_block:
            add(
                timer_lines[0],
                "timers at lines %s; block_until_ready appears in the file: check that it runs before "
                "each timer stops and that warm-up is excluded"
                % ", ".join(map(str, timer_lines[:6])),
            )
        else:
            add(
                timer_lines[0],
                "timers at lines %s and no block_until_ready in the file: with asynchronous dispatch "
                "the timer measures dispatch (and the first call's compilation), not GPU execution"
                % ", ".join(map(str, timer_lines[:6])),
            )
    for number, line in enumerate(text.splitlines(), 1):
        for key, meaning in SETTINGS.items():
            if key in line:
                add(number, "%s: %s" % (key, meaning))
                break
    return ["%d: %s" % item for item in sorted(hints)[:limit]] + (
        ["... %d more" % (len(hints) - limit)] if len(hints) > limit else []
    )


# ---- per-kind handlers --------------------------------------------------------------------


def restore_sql(path, destination):
    """Restore an SQL text backup with ATTACH, DETACH and PRAGMA refused."""
    denied = {
        getattr(sqlite3, name)
        for name in ("SQLITE_ATTACH", "SQLITE_DETACH", "SQLITE_PRAGMA")
        if hasattr(sqlite3, name)
    }

    def authorizer(action, *args):
        return sqlite3.SQLITE_DENY if action in denied else sqlite3.SQLITE_OK

    script = Path(path).read_text(encoding="utf-8", errors="strict")
    connection = sqlite3.connect(destination)
    try:
        connection.set_authorizer(authorizer)
        connection.executescript(script)
        connection.commit()
    finally:
        connection.close()


OVERVIEW_QUERIES = {
    "CUPTI_ACTIVITY_KIND_KERNEL": "SELECT deviceId, globalPid, COUNT(*), MIN(start), MAX(end), SUM(end-start) "
    "FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY deviceId, globalPid",
    "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL": "SELECT deviceId, globalPid, COUNT(*), MIN(start), MAX(end), SUM(end-start) "
    "FROM CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL GROUP BY deviceId, globalPid",
    "CUPTI_ACTIVITY_KIND_MEMCPY": "SELECT deviceId, globalPid, COUNT(*), MIN(start), MAX(end), SUM(end-start) "
    "FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY deviceId, globalPid",
    "CUPTI_ACTIVITY_KIND_MEMSET": "SELECT deviceId, globalPid, COUNT(*), MIN(start), MAX(end), SUM(end-start) "
    "FROM CUPTI_ACTIVITY_KIND_MEMSET GROUP BY deviceId, globalPid",
}


def sqlite_overview(path):
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        lines = []
        kernel_tables = [
            t
            for t in (
                "CUPTI_ACTIVITY_KIND_KERNEL",
                "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL",
            )
            if t in tables
        ]
        processes = {}
        if "PROCESSES" in tables:
            for global_pid, pid, name in connection.execute(
                "SELECT globalPid, pid, name FROM PROCESSES"
            ):
                processes[global_pid] = (pid, name)
        for table in kernel_tables + [
            t
            for t in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
            if t in tables
        ]:
            rows = connection.execute(OVERVIEW_QUERIES[table]).fetchall()
            for device, global_pid, count, first, last, summed in rows:
                pid, name = processes.get(global_pid, (None, None))
                lines.append(
                    "  %-36s device %s, PID %s%s: %d rows, %s to %s ns, summed %.4g ms"
                    % (
                        table.replace("CUPTI_ACTIVITY_KIND_", ""),
                        device,
                        pid if pid is not None else "?",
                        " (%s)" % name if name else "",
                        count,
                        first,
                        last,
                        (summed or 0) / 1e6,
                    )
                )
        return lines, tables
    finally:
        connection.close()


def handle_sqlite(path, args, output, notes, label):
    analyze = helper("analyze_systems")
    lines, tables = sqlite_overview(path)
    if not any(t.startswith("CUPTI_ACTIVITY_KIND_") for t in tables):
        return (
            "SQLite database without Nsight Systems activity tables (%d tables)"
            % len(tables)
        )
    selectors = args.pid or args.device or args.start_ns is not None or args.steps
    text = [
        "Nsight Systems export; recorded GPU activity by device and process:"
    ] + lines
    if selectors:
        timeline = output / (
            "timeline.json" if label == "" else "timeline-%s.json" % label
        )
        summary = output / (
            "activity-summary.json"
            if label == ""
            else "activity-summary-%s.json" % label
        )
        if timeline.exists() or summary.exists():
            text.append(
                "Analysis files already exist (%s); run analyze with new --output names to refine"
                % timeline.name
            )
            return "\n".join(text)
        result = analyze.analyze(
            path,
            start_ns=args.start_ns,
            end_ns=args.end_ns,
            steps=args.steps,
            devices=args.device,
            pids=args.pid,
        )
        timeline.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        compact = analyze.gpu_summary(result, timeline, analyze.digest(timeline))
        summary.write_text(
            json.dumps(compact, allow_nan=False, separators=(",", ":")) + "\n"
        )
        text.append("Analysis (written to %s and %s):" % (timeline.name, summary.name))
        text.append(analyze.human_summary(result).rstrip())
    else:
        notes.append(
            'To analyze %s, pass its process, device, window and step count: python3 -B "$PROFILE" analyze %s --output "$OUTPUT"/timeline.json --summary-output "$OUTPUT"/activity-summary.json --pid PID --device DEVICE --start-ns START --end-ns END --steps COUNT (pass only the selectors you know)'
            % (path.name, path)
        )
    return "\n".join(text)


def handle_sql_backup(path, args, output, notes):
    destination = output / (
        "export.sqlite"
        if not (output / "export.sqlite").exists()
        else path.stem + ".sqlite"
    )
    if destination.exists():
        return (
            "SQL backup of an Nsight export; %s already exists, analyze it directly"
            % destination.name
        )
    restore_sql(path, destination)
    body = handle_sqlite(destination, args, output, notes, "")
    return (
        "SQL text backup of an Nsight Systems export, restored into %s (ATTACH and PRAGMA refused)\n%s"
        % (destination, body)
    )


def handle_nsys_report(path, args, output, notes):
    nsys = shutil.which("nsys")
    if not nsys:
        notes.append(
            "Export %s where nsys is installed: nsys export --type sqlite -o export.sqlite %s"
            % (path.name, path)
        )
        return "Nsight Systems report; nsys is not installed here, so it cannot be exported"
    target = output / (path.stem + "-export")
    command = [
        sys.executable,
        "-B",
        str(SCRIPTS / "nsight.py"),
        "export-systems",
        str(path),
        "--sqlite",
        "--output",
        str(target),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    database = target / "analysis.sqlite"
    if completed.returncode != 0 or not database.is_file():
        return "Nsight Systems report; export failed: %s" % (
            completed.stderr.strip()[-400:] or completed.stdout[-400:]
        )
    return "Nsight Systems report exported to %s\n%s" % (
        database,
        handle_sqlite(database, args, output, notes, path.stem),
    )


def handle_csv(path, args, output):
    trace = helper("trace_csv")
    try:
        preamble, header, rows = trace.read_table(path)
    except trace.InputError as exc:
        return "CSV: %s" % exc
    kind = trace.kind_of(header)
    if kind != "table":
        result = trace.analyze_path(
            path, args.start_ns, args.end_ns, args.steps, args.device
        )
        target = output / (path.stem + ".summary.json")
        if not target.exists():
            target.write_text(json.dumps(result, indent=2) + "\n")
        return trace.human(result).rstrip() + "\n(full result: %s)" % target.name
    stats = []
    for position, name in enumerate(header):
        values = [trace.number(row[position]) for row in rows if position < len(row)]
        values = [value for value in values if value is not None]
        if len(values) >= max(3, len(rows) // 2):
            stats.append(
                "  %s: n=%d min %.6g median %.6g mean %.6g max %.6g sum %.6g"
                % (
                    name,
                    len(values),
                    min(values),
                    statistics.median(values),
                    sum(values) / len(values),
                    max(values),
                    sum(values),
                )
            )
    if path.stat().st_size <= VERBATIM_BYTES and len(rows) <= 200:
        return "CSV table, %d rows:\n%s\nColumn statistics:\n%s" % (
            len(rows),
            Path(path).read_text(errors="replace").rstrip(),
            "\n".join(stats) or "  none",
        )
    lines = [
        "CSV table, %d rows; columns: %s" % (len(rows), ", ".join(header)),
        "Column statistics:",
    ] + stats
    lines.append("First rows:")
    lines.extend("  " + ",".join(row) for row in rows[:10])
    return "\n".join(lines)


def handle_hlo(paths, output):
    inventory = helper("hlo_inventory")
    result = inventory.run([str(path) for path in paths])
    target = output / "hlo-inventory.json"
    if not target.exists():
        target.write_text(json.dumps(result, indent=2) + "\n")
    return inventory.human(result).rstrip() + "\n(full inventory: %s)" % target.name


def handle_source(native, index, output):
    target = output / "source-correspondences.json"
    if target.exists():
        return "Source correspondence already written: %s" % target.name
    printed, errors = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(errors):
        try:
            code = helper("correlate_sources").main(
                [
                    "--native",
                    str(native),
                    "--index",
                    str(index),
                    "--kind",
                    "systems",
                    "--output",
                    str(target),
                ]
            )
        except SystemExit as exc:
            code = exc.code
    if code not in (0, None) or not target.is_file():
        return "correlate failed: %s" % (
            errors.getvalue().strip()[-600:] or printed.getvalue()[-600:]
        )
    data = json.loads(target.read_text())
    coverage = data.get("coverage") or {}
    lines = [
        "Source correspondence of %s and %s (written to %s):"
        % (native.name, index.name, target.name),
        "  Basis: %s; capture binding %s; producer build attested: %s; binary identity: %s"
        % (
            data.get("status"),
            data.get("capture_binding"),
            data.get("producer_build_attested"),
            data.get("binary_identity"),
        ),
        "  Coverage: %s of %s evaluated kernel events matched to an instruction (%s groups); gaps: %s"
        % (
            coverage.get("matched_events"),
            coverage.get("evaluated_events"),
            coverage.get("records_evaluated"),
            ", ".join(
                "%s %s" % item for item in (coverage.get("gap_reasons") or {}).items()
            )
            or "none",
        ),
    ]
    for record in data.get("records", []):
        native_evidence = record.get("native_evidence") or {}
        head = "  %s: %s x%s, %.4g ms summed, PID %s, device %s, stream %s" % (
            "Matched" if record.get("status") != "gap" else "Gap",
            native_evidence.get("kernel"),
            record.get("event_count"),
            (record.get("summed_clipped_duration_ns") or 0) / 1e6,
            record.get("process_id"),
            native_evidence.get("device"),
            native_evidence.get("stream"),
        )
        if record.get("status") == "gap":
            modules = [
                key.get("name")
                for key in record.get("annotation_keys", [])
                if key.get("kind") == "module"
            ]
            lines.append(
                head
                + "; reason: %s; enclosing module: %s"
                % (record.get("reason"), ", ".join(map(str, modules)) or "none")
            )
        else:
            keys = record.get("matching_keys") or {}
            lines.append(
                head
                + " -> module %s %s, instruction %s (id %s)"
                % (
                    keys.get("module_id"),
                    keys.get("module_name"),
                    keys.get("instruction_name"),
                    keys.get("instruction_id"),
                )
            )
    for example in data.get("ranked_source_examples", [])[:4]:
        module, computation, instruction = (
            example.get("module", {}),
            example.get("computation", {}),
            example.get("instruction", {}),
        )
        lines.append(
            "  Instruction %s (%s, id %s) in computation %s %s of module %s %s (index ordinal %s)"
            % (
                instruction.get("name"),
                instruction.get("opcode"),
                instruction.get("id"),
                computation.get("id"),
                computation.get("name"),
                module.get("id"),
                module.get("name"),
                module.get("ordinal"),
            )
        )
        attributes = example.get("attributes") or {}
        if attributes:
            lines.append(
                "    attributes: "
                + "; ".join(
                    "%s %s" % (key, json.dumps(value, separators=(",", ":")))
                    for key, value in attributes.items()
                )[:400]
            )
        metadata = example.get("metadata") or {}
        stack = example.get("tracing_stack_examples") or []
        lines.append(
            "    source: %s:%s (op_name %s); traced stack: %s"
            % (
                metadata.get("source_file"),
                metadata.get("source_line"),
                metadata.get("op_name"),
                " <- ".join(
                    "%s:%s %s"
                    % (
                        frame.get("file_name"),
                        frame.get("line"),
                        frame.get("function_name"),
                    )
                    for frame in stack
                )
                or "none",
            )
        )
        for path in (example.get("call_context") or {}).get("paths", [])[:2]:
            lines.append(
                "    static callers: "
                + " -> ".join(
                    "%s --%s--> %s"
                    % (
                        edge.get("caller_computation_name"),
                        edge.get("caller_instruction_name"),
                        edge.get("callee_computation_name"),
                    )
                    for edge in path.get("edges", [])
                )
            )
    lines.append(
        "  Static caller paths are not observed runtime paths; summed kernel durations can overlap."
    )
    return "\n".join(lines)


def handle_json(path, text, data):
    if len(text.encode()) <= VERBATIM_BYTES:
        return "JSON:\n" + text.rstrip()
    rows = outline(data)
    return "JSON, %d bytes; outline (key: value or container size):\n  %s" % (
        len(text.encode()),
        "\n  ".join(rows),
    )


COMPILE_START = re.compile(r"Compiling (\S+) with global shapes and types \[(.*)\]")
COMPILE_DONE = re.compile(r"Finished XLA compilation of (\S+) in ([0-9.]+) ?s")
TRACE_DONE = re.compile(r"Finished tracing \+ transforming (\S+) .*? in ([0-9.]+) ?s")


def compile_summary(text):
    done, starts, traced = {}, {}, {}
    for line in text.splitlines():
        match = COMPILE_DONE.search(line)
        if match:
            done.setdefault(match.group(1), []).append(float(match.group(2)))
        match = COMPILE_START.search(line)
        if match:
            starts.setdefault(match.group(1), set()).add(match.group(2))
        match = TRACE_DONE.search(line)
        if match:
            traced.setdefault(match.group(1), []).append(float(match.group(2)))
    if not done and not starts:
        return None
    rows = ["JAX compile log summary:"]
    for name, values in sorted(done.items(), key=lambda item: -sum(item[1])):
        rows.append(
            "  %s: %d XLA compilations, %.4g s total (min %.4g, max %.4g s)"
            % (name, len(values), sum(values), min(values), max(values))
        )
    for name, signatures in starts.items():
        rows.append(
            "  %s: %d distinct input signatures in 'Compiling' lines"
            % (name, len(signatures))
        )
    for name, values in traced.items():
        rows.append(
            "  %s: traced %d times, %.4g s total" % (name, len(values), sum(values))
        )
    return "\n".join(rows)


def handle_text(path, text):
    summary = compile_summary(text)
    body = handle_plain_text(path, text)
    return body + ("\n" + summary if summary else "")


def handle_plain_text(path, text):
    lines = text.splitlines()
    if len(text.encode()) <= VERBATIM_BYTES and len(lines) <= VERBATIM_LINES:
        return "Text, %d lines:\n%s" % (len(lines), numbered(text))
    keys = [
        (number, line)
        for number, line in enumerate(lines, 1)
        if re.search(
            r"compil|error|warn|fail|step|time|ms\b|sec|nccl|oom|out of memory",
            line,
            re.IGNORECASE,
        )
    ]
    parts = [
        "Text, %d lines; first 40:" % len(lines),
        numbered("\n".join(lines[:40]), 40),
    ]
    if keys:
        parts.append(
            "Lines mentioning compile, error, warning, step, time or NCCL (%d; first 60):"
            % len(keys)
        )
        parts.extend("%6d  %s" % (number, line[:200]) for number, line in keys[:60])
    parts.append("Last 15 lines:")
    parts.extend(
        "%6d  %s" % (len(lines) - 15 + offset + 1, line[:200])
        for offset, line in enumerate(lines[-15:])
    )
    return "\n".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="+", help="Evidence files or directories")
    parser.add_argument(
        "--output", required=True, help="Output directory (created if missing)"
    )
    parser.add_argument(
        "--steps", type=int, help="Completed logical steps in the analyzed window"
    )
    parser.add_argument(
        "--pid", type=int, action="append", help="Nsight export: process to analyze"
    )
    parser.add_argument("--device", type=int, action="append", help="Device to analyze")
    parser.add_argument("--start-ns", type=int)
    parser.add_argument("--end-ns", type=int)
    args = parser.parse_args(argv)
    if (args.start_ns is None) != (args.end_ns is None):
        parser.error("supply both --start-ns and --end-ns")
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    paths = [
        path
        for path in files_of(args.paths)
        if output.resolve() not in path.resolve().parents
    ]
    rows, changed = fingerprint(paths, output)
    print("Inputs (%d), fingerprints in %s:" % (len(paths), output / "inputs.json"))
    for row in rows:
        print(
            "  %-48s %10d B  sha256 %s..."
            % (Path(row["path"]).name, row["bytes"], row["sha256"][:16])
        )
    if changed:
        print("WARNING: changed since first recorded: " + ", ".join(changed))
    texts = {}
    for path in paths:
        if path.stat().st_size <= 4 * VERBATIM_BYTES and kind_of(path) in (
            "json",
            "text",
            "csv",
            "python",
        ):
            texts[path] = path.read_text(encoding="utf-8", errors="replace")
    for row in rows:
        holders = [
            other.name
            for other, text in texts.items()
            if row["sha256"] in text and str(other.resolve()) != row["path"]
        ]
        if holders:
            print(
                "  checksum of %s matches the one recorded in %s"
                % (Path(row["path"]).name, ", ".join(holders))
            )
    kinds = {path: kind_of(path) for path in paths}
    budget, notes = TOTAL_BUDGET, []
    hlo = [path for path in paths if kinds[path] == "hlo_text"]
    roles = {}
    for path in paths:
        if kinds[path] == "json":
            try:
                text = path.read_text(encoding="utf-8")
                roles[path] = (text, json.loads(text))
            except (UnicodeDecodeError, ValueError):
                kinds[path] = "text"
    natives = [
        p for p, (_, data) in roles.items() if json_role(data) == "native_summary"
    ]
    indexes = [p for p, (_, data) in roles.items() if json_role(data) == "source_index"]
    sections = []
    if hlo:
        sections.append(
            (
                "HLO dumps: " + ", ".join(path.name for path in hlo),
                handle_hlo(hlo, output),
            )
        )
    if len(natives) == 1 and len(indexes) == 1:
        sections.append(
            (
                "Native summary + source index",
                handle_source(natives[0], indexes[0], output),
            )
        )
    for path in paths:
        kind = kinds[path]
        if kind == "hlo_text":
            continue
        try:
            if kind == "sqlite":
                body = handle_sqlite(
                    path,
                    args,
                    output,
                    notes,
                    ""
                    if len([p for p in paths if kinds[p] == "sqlite"]) == 1
                    else path.stem,
                )
            elif kind == "sql_backup":
                body = handle_sql_backup(path, args, output, notes)
            elif kind == "nsys_report":
                body = handle_nsys_report(path, args, output, notes)
            elif kind == "ncu_report":
                body = (
                    "Nsight Compute report; export it with: ncu --import %s --page details --csv > details.csv"
                    % path
                )
            elif kind == "csv":
                body = handle_csv(path, args, output)
            elif kind == "json":
                text, data = roles[path]
                role = json_role(data)
                body = (
                    "%s (see the source correspondence above)" % role.replace("_", " ")
                    if role and len(natives) == 1 and len(indexes) == 1
                    else handle_json(path, text, data)
                )
            elif kind == "python":
                text = path.read_text(encoding="utf-8", errors="replace")
                body = (
                    "Python, %d lines:\n%s\nStatic hints (patterns in this file only; whether they explain the "
                    "evidence needs the evidence):\n  %s"
                    % (
                        len(text.splitlines()),
                        numbered(text),
                        "\n  ".join(code_hints(text)) or "none",
                    )
                )
            elif kind == "binary" or kind == "sql":
                body = "%s file; fingerprint only" % kind
            else:
                body = handle_text(
                    path, path.read_text(encoding="utf-8", errors="replace")
                )
        except Exception as exc:  # report and continue with the other inputs
            body = "could not process (%s: %s)" % (type(exc).__name__, str(exc)[:300])
        sections.append(("%s (%s)" % (path.name, kind.replace("_", " ")), body))
    for title, body in sections:
        print("\n== " + title)
        if len(body) > budget:
            body = (
                body[: max(0, budget)]
                + "\n... output budget reached; inspect the remaining files individually"
            )
        print(body)
        budget -= len(body)
    for note in notes:
        print("\nNext: " + note)
    print(
        "\nInputs are fingerprinted (full SHA256 in inputs.json); check-report confirms they are unchanged."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
