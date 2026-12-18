#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, auditable native Nsight capture and export helpers (stdlib only)."""

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time


DEFAULT_REPORTS = (
    "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,"
    "cuda_gpu_mem_size_sum,nvtx_kern_sum,nvtx_pushpop_sum"
)
ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "XLA_FLAGS",
    "JAX_ENABLE_X64",
    "JAX_LOG_COMPILES",
    "JAX_TRACEBACK_IN_LOCATIONS_LIMIT",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "JAX_ENABLE_PGLE",
    "JAX_DEFAULT_MATMUL_PRECISION",
)


class Failure(Exception):
    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def positive(value):
    number = float(value)
    if number <= 0 or not number < float("inf"):
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def count(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def skip_count(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def stop_process_tree(process):
    """A profiler timeout must also stop the application it launched."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
    process.wait()


class Run:
    def __init__(self, args):
        self.args = args
        self.directory = Path(args.output).expanduser().absolute()
        try:
            self.directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise Failure(f"Output directory already exists: {self.directory}") from exc
        self.metadata = {
            "schema_version": 1,
            "action": args.action,
            "started_utc": utc_now(),
            "cwd": str(Path.cwd()),
            "output_directory": str(self.directory),
            "status": "running",
            "dry_run": args.dry_run,
            "timeout_seconds_per_command": args.timeout,
            "environment": {
                key: os.environ[key] for key in ENVIRONMENT_KEYS if key in os.environ
            },
            "tools": {},
            "versions": {},
            "report": None,
            "command": None,
            "commands": [],
            "artifacts": [],
        }
        self.save()

    def save(self):
        path = self.directory / "manifest.json"
        temporary = self.directory / ".manifest.json.tmp"
        temporary.write_text(json.dumps(self.metadata, indent=2) + "\n")
        temporary.replace(path)

    def command(self, argv, label, check=True, *, timeout):
        argv = [str(item) for item in argv]
        index = len(self.metadata["commands"]) + 1
        prefix = f"{index:02d}-{label}"
        stdout = self.directory / (prefix + ".stdout.log")
        stderr = self.directory / (prefix + ".stderr.log")
        record = {
            "argv": argv,
            "stdout": stdout.name,
            "stderr": stderr.name,
            "timeout_seconds": timeout,
            "started_utc": utc_now(),
            "status": "planned",
        }
        self.metadata["commands"].append(record)
        self.save()
        if self.args.dry_run:
            return ""
        started = time.monotonic()
        try:
            with stdout.open("wb") as out, stderr.open("wb") as err:
                process = subprocess.Popen(
                    argv,
                    stdout=out,
                    stderr=err,
                    shell=False,
                    start_new_session=(os.name == "posix"),
                )
                try:
                    result = process.wait(timeout=record["timeout_seconds"])
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    stop_process_tree(process)
                    record["status"] = (
                        "timed_out"
                        if isinstance(exc, subprocess.TimeoutExpired)
                        else "interrupted"
                    )
                    record["returncode"] = process.returncode
                    raise Failure(
                        f"{label}: {record['status']}; see {stderr}",
                        124 if record["status"] == "timed_out" else 130,
                    ) from exc
            record["returncode"] = result
            record["status"] = "succeeded" if result == 0 else "failed"
            if result != 0 and check:
                raise Failure(f"{label} exited {result}; see {stderr}")
            with stdout.open(errors="replace") as stream:
                return stream.read(1048576)
        except OSError as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            if check:
                raise Failure(f"Cannot execute {argv[0]}: {exc}") from exc
            return ""
        finally:
            record["elapsed_seconds"] = round(time.monotonic() - started, 3)
            self.save()

    def tool(self, name, required=True):
        if name in self.metadata["tools"]:
            return self.metadata["tools"][name]["path"] or name
        path = shutil.which(name)
        entry = {"path": path, "available": path is not None}
        self.metadata["tools"][name] = entry
        if not path and required and not self.args.dry_run:
            self.save()
            raise Failure(f"{name} is not available on PATH")
        if path or self.args.dry_run:
            version = self.command(
                [path or name, "--version"],
                name + "-version",
                check=False,
                timeout=min(self.args.timeout, 15),
            )
            entry["version_output"] = version.strip()[:65536]
            self.metadata["versions"][name] = entry["version_output"]
        self.save()
        return path or name

    def artifact(self, path):
        path = Path(path)
        if not path.is_file() or path.stat().st_size == 0:
            raise Failure(f"Expected a nonempty new output file: {path}")
        self.metadata["artifacts"].append(
            {"path": str(path), "size_bytes": path.stat().st_size}
        )


def target_command(args):
    target = args.command
    if target and target[0] == "--":
        target = target[1:]
    if not target:
        raise Failure("A target command is required after --")
    return target


def input_report(value, extensions):
    path = Path(value).expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise Failure(f"Input report is missing or empty: {path}")
    if not any(path.name.endswith(ext) for ext in extensions):
        raise Failure("Expected report extension: " + ", ".join(extensions))
    return path


def csv_has_data(path):
    """A header or profiler diagnostic alone is not an exported measurement."""
    if not path.is_file() or not path.stat().st_size:
        return False
    # Generated symbols and NVTX labels can exceed the csv module's 128 KiB
    # default. Restore the process setting after this streaming validation.
    previous_limit = csv.field_size_limit()
    csv.field_size_limit(max(previous_limit, min(sys.maxsize, 2**31 - 1)))
    try:
        with path.open(newline="", errors="replace") as stream:
            rows = (row for row in csv.reader(stream, strict=True) if len(row) > 1)
            header = next(rows, None)
            if header is None:
                return False
            if "ID" in header and "Kernel Name" in header:
                # Compute raw CSV has a units row before measured launches.
                # Its identity columns are empty; a launch has a numeric ID.
                identity = header.index("ID")
                kernel = header.index("Kernel Name")
                return any(
                    len(row) > max(identity, kernel)
                    and row[identity].strip().isdigit()
                    and row[kernel].strip()
                    for row in rows
                )
            return any(any(value.strip() for value in row) for row in rows)
    finally:
        csv.field_size_limit(previous_limit)


def capture_systems(run, args):
    target = target_command(args)
    if args.capture_range == "nvtx" and not args.nvtx_range:
        raise Failure("--capture-range nvtx requires --nvtx-range NAME@DOMAIN")
    if args.nvtx_range and args.capture_range != "nvtx":
        raise Failure("--nvtx-range requires --capture-range nvtx")
    if "cuda" not in args.trace.split(",") and "cuda-sw" not in args.trace.split(","):
        raise Failure("--trace must include cuda or cuda-sw for GPU profiling")
    if args.capture_range == "nvtx" and "nvtx" not in args.trace.split(","):
        raise Failure("NVTX capture requires nvtx in --trace")
    run.metadata["target_command"] = target
    run.metadata["capture_window"] = {
        "mode": args.capture_range,
        "nvtx_range": args.nvtx_range,
        "warmup": "Controlled by the application; no iterations are guessed or skipped.",
    }
    run.metadata["configuration"] = {"graph": args.graph, "trace": args.trace}
    tool = run.tool("nsys")
    report = run.directory / "profile.nsys-rep"
    command = [
        tool,
        "profile",
        "--trace=" + args.trace,
        "--cuda-graph-trace=" + args.graph,
        "--capture-range=" + args.capture_range,
        "-o",
        str(run.directory / "profile"),
    ]
    if args.capture_range != "none":
        command += ["--capture-range-end=stop"]
    if args.capture_range == "nvtx":
        # nsys matches only registered NVTX strings unless this variable is 0; JAX annotations need the full match.
        command += [
            "--nvtx-capture=" + args.nvtx_range,
            "--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0",
        ]
    run.metadata["command"] = command + target
    run.command(command + target, "capture-systems", timeout=run.args.timeout)
    if not args.dry_run:
        run.artifact(report)
        run.metadata["report"] = str(report)


def export_systems(run, args):
    report = input_report(args.report, (".nsys-rep",))
    requested = list(
        dict.fromkeys(item.strip() for item in args.reports.split(",") if item.strip())
    )
    if not requested or any(
        not re.fullmatch(r"[A-Za-z0-9_]+", item) for item in requested
    ):
        raise Failure(
            "--reports must be comma-separated native report names without arguments"
        )
    run.metadata["input_report"] = str(report)
    run.metadata["report"] = str(report)
    run.metadata["configuration"] = {
        "requested_reports": requested,
        "retain_sqlite": args.sqlite,
    }
    tool = run.tool("nsys")
    # Some Nsight releases print valid help and return 1. Discovery succeeds
    # only if requested native report names are actually present in the output.
    help_text = run.command(
        [tool, "stats", "--help-reports"],
        "available-reports",
        check=False,
        timeout=run.args.timeout,
    )
    available = set(re.findall(r"(?m)^\s*([a-z][a-z0-9_]+)(?:\s|:|\[|$)", help_text))
    selected = (
        requested if args.dry_run else [name for name in requested if name in available]
    )
    run.metadata["configuration"]["selected_reports"] = selected
    run.metadata["configuration"]["unavailable_reports"] = (
        [] if args.dry_run else [name for name in requested if name not in available]
    )
    if not selected:
        raise Failure(
            "No requested reports are available; inspect available-reports logs"
        )
    database = run.directory / "analysis.sqlite"
    try:
        for name in selected:
            command = [
                tool,
                "stats",
                "--report",
                name,
                "--format",
                "csv",
                "--output",
                str(run.directory / "stats"),
                "--sqlite",
                str(database),
                str(report),
            ]
            run.metadata["command"] = command
            run.command(command, name, timeout=run.args.timeout)
            if not args.dry_run:
                csv_path = run.directory / ("stats_" + name + ".csv")
                # Native stats skips reports whose event tables are absent. Keep that
                # fact in metadata rather than requiring NVTX/memcpy in every trace.
                if csv_has_data(csv_path):
                    run.artifact(csv_path)
                else:
                    run.metadata.setdefault("empty_or_skipped_reports", []).append(name)
        if args.sqlite:
            if not database.is_file() or database.stat().st_size == 0:
                run.command(
                    [
                        tool,
                        "export",
                        "--type",
                        "sqlite",
                        "-o",
                        str(database),
                        str(report),
                    ],
                    "export-sqlite",
                    timeout=run.args.timeout,
                )
            if not args.dry_run:
                run.artifact(database)
        if not args.dry_run and not any(
            item["path"].endswith(".csv") for item in run.metadata["artifacts"]
        ):
            raise Failure(
                "No nonempty statistical CSVs were generated; inspect report logs"
            )
    finally:
        if not args.sqlite and database.exists():
            database.unlink()


def capture_compute(run, args):
    target = target_command(args)
    if not (args.kernel_name or args.kernel or args.kernel_id or args.nvtx_include):
        raise Failure(
            "Select --kernel-name NAME, --kernel REGEX, --kernel-id ID, or --nvtx-include EXPR"
        )
    if args.kernel_name and args.kernel_name.startswith("regex:"):
        raise Failure(
            "--kernel-name reserves the native regex: prefix; use --kernel with an explicit escaped expression for this name"
        )
    metric_set = args.metric_set or (None if args.sections or args.metrics else "basic")
    nvtx_enabled = bool(args.nvtx or args.nvtx_include or args.nvtx_exclude)
    run.metadata["target_command"] = target
    run.metadata["capture_window"] = {
        "mode": "cudaProfilerApi" if args.profiler_api else "filtered_launches",
        "launch_count": args.launch_count,
        "launch_skip": args.launch_skip,
        "warmup": "Controlled by the application or explicit launch skip; not inferred.",
    }
    run.metadata["configuration"] = {
        "set": metric_set,
        "sections": args.sections or [],
        "metrics": args.metrics,
        "kernel_name": args.kernel_name,
        "kernel_regex": args.kernel,
        "kernel_id": args.kernel_id,
        "kernel_name_base": args.kernel_name_base,
        "nvtx": nvtx_enabled,
        "nvtx_include": args.nvtx_include,
        "nvtx_exclude": args.nvtx_exclude,
        "requested_controls": {
            "clock_control": args.clock_control,
            "cache_control": args.cache_control,
            "replay_mode": args.replay_mode,
        },
        "effective_controls": {
            "clock_control": None,
            "cache_control": None,
            "replay_mode": None,
        },
        "controls_note": "Explicit settings were supplied by the caller; omitted settings use installed native defaults. "
        "Effective behavior is not inferred; inspect the native report/session and logs.",
        "native_config_file": "off",
    }
    tool = run.tool("ncu")
    command = [
        tool,
        "--config-file",
        "off",
        "--target-processes",
        "all",
        "--launch-count",
        str(args.launch_count),
        "--launch-skip",
        str(args.launch_skip),
        "--profile-from-start",
        "off" if args.profiler_api else "on",
        "-o",
        str(run.directory / "profile"),
    ]
    if metric_set:
        command += ["--set", metric_set]
    elif args.sections:
        for section in args.sections:
            command += ["--section", section]
    else:
        command += ["--metrics", args.metrics]
    if args.kernel_name or args.kernel or args.kernel_id:
        command += ["--kernel-name-base", args.kernel_name_base]
    if args.kernel_name:
        command += ["--kernel-name", args.kernel_name]
    if args.kernel:
        command += ["--kernel-name", "regex:" + args.kernel]
    if args.kernel_id:
        command += ["--kernel-id", args.kernel_id]
    if nvtx_enabled:
        command += ["--nvtx"]
    if args.nvtx_include:
        command += ["--nvtx-include", args.nvtx_include]
    if args.nvtx_exclude:
        command += ["--nvtx-exclude", args.nvtx_exclude]
    for name in ("clock_control", "cache_control", "replay_mode"):
        value = getattr(args, name)
        if value is not None:
            command += ["--" + name.replace("_", "-"), value]
    run.metadata["command"] = command + target
    run.command(command + target, "capture-compute", timeout=run.args.timeout)
    if not args.dry_run:
        candidates = [
            run.directory / ("profile" + ext) for ext in (".ncu-rep", ".ncu-repz")
        ]
        reports = [
            path for path in candidates if path.is_file() and path.stat().st_size
        ]
        if len(reports) != 1:
            raise Failure(
                f"Expected exactly one new .ncu-rep or .ncu-repz report; found {len(reports)}"
            )
        run.artifact(reports[0])
        run.metadata["report"] = str(reports[0])


def export_compute(run, args):
    report = input_report(args.report, (".ncu-rep", ".ncu-repz"))
    run.metadata["input_report"] = str(report)
    run.metadata["report"] = str(report)
    run.metadata["configuration"] = {"native_config_file": "off"}
    tool = run.tool("ncu")
    csv_path = run.directory / "metrics.csv"
    command = [
        tool,
        "--config-file",
        "off",
        "--import",
        str(report),
        "--page",
        "raw",
        "--csv",
        "--log-file",
        str(csv_path),
    ]
    run.metadata["command"] = command
    run.command(command, "export-compute", timeout=run.args.timeout)
    if not args.dry_run:
        if not csv_has_data(csv_path):
            raise Failure(f"No metric data rows were exported to {csv_path}")
        run.artifact(csv_path)


def doctor(run, args):
    for name in ("nsys", "ncu"):
        run.tool(name, required=False)
    smi = shutil.which("nvidia-smi")
    run.metadata["nvidia_smi_available"] = bool(smi)
    if smi or args.dry_run:
        run.metadata["gpu_query"] = run.command(
            [
                smi or "nvidia-smi",
                "--query-gpu=name,driver_version,uuid,memory.total",
                "--format=csv,noheader",
            ],
            "gpu-query",
            check=False,
            timeout=min(args.timeout, 30),
        ).strip()
        run.metadata["gpu_status"] = run.command(
            [smi or "nvidia-smi"],
            "gpu-status",
            check=False,
            timeout=min(args.timeout, 30),
        ).strip()
    if args.query_jax:
        code = (
            "import json,jax,jaxlib; print(json.dumps({'jax':jax.__version__,"
            "'jaxlib':jaxlib.__version__,'default_matmul_precision':jax.config.jax_default_matmul_precision,"
            "'backend':jax.default_backend(),'devices':[{'kind':d.device_kind,"
            "'platform':d.platform,'id':d.id} for d in jax.devices()]}))"
        )
        run.metadata["jax_query"] = run.command(
            [args.query_jax, "-c", code],
            "jax-query",
            check=False,
            timeout=min(args.timeout, 60),
        ).strip()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="action", required=True)
    for action, description in (
        (
            "doctor",
            "Report tool/GPU availability without importing JAX in this process.",
        ),
        (
            "capture-systems",
            "Capture native Nsight Systems; target controls warmup and profiler API window.",
        ),
        (
            "export-systems",
            "Export available built-in statistics to CSV; SQLite is temporary unless requested.",
        ),
        (
            "capture-compute",
            "Profile selected kernel launches with native Nsight Compute.",
        ),
        ("export-compute", "Export a native Compute report's raw metric page to CSV."),
    ):
        child = commands.add_parser(action, help=description, description=description)
        child.add_argument(
            "--output",
            required=action != "doctor",
            help="Fresh output directory; existing directories are never reused.",
        )
        child.add_argument(
            "--timeout",
            type=positive,
            default=600,
            help="Seconds per subprocess; capture timeout also terminates target descendants (default: 600).",
        )
        child.add_argument(
            "--dry-run",
            action="store_true",
            help="Write planned commands/metadata without executing tools or the target.",
        )
        if action == "doctor":
            child.add_argument(
                "--query-jax",
                metavar="PYTHON",
                help="Explicitly query JAX in this separate Python executable, e.g. python3.",
            )
        elif action == "capture-systems":
            child.add_argument(
                "--capture-range",
                choices=("cudaProfilerApi", "nvtx", "none"),
                default="cudaProfilerApi",
                help="Default requires target cudaProfilerStart/Stop. 'none' captures the whole process, bounded by timeout.",
            )
            child.add_argument(
                "--nvtx-range",
                help="Native Nsight NVTX capture selector, NAME@DOMAIN; requires --capture-range nvtx.",
            )
            child.add_argument(
                "--graph",
                choices=("graph", "node"),
                default="graph",
                help="Graph is lower overhead; node exposes individual graph kernels.",
            )
            child.add_argument("--trace", default="cuda,nvtx,osrt")
            child.add_argument(
                "command",
                nargs=argparse.REMAINDER,
                help="Target executable and arguments after --; run directly, without a shell.",
            )
        elif action == "export-systems":
            child.add_argument(
                "report", help="Existing nonempty .nsys-rep; it is not modified."
            )
            child.add_argument(
                "--reports",
                default=DEFAULT_REPORTS,
                help="Comma-separated built-in report names; unavailable or absent event types are recorded.",
            )
            child.add_argument(
                "--sqlite",
                action="store_true",
                help="Retain the SQLite export used by native stats in the output directory.",
            )
        elif action == "capture-compute":
            selection = child.add_mutually_exclusive_group()
            selection.add_argument(
                "--kernel-name",
                help="Observed exact kernel name in the selected name basis; native regex: prefix is reserved.",
            )
            selection.add_argument(
                "--kernel",
                help="Kernel-name regular expression, passed with native regex: prefix.",
            )
            selection.add_argument(
                "--kernel-id", help="Native context:stream:name:invocation selector."
            )
            child.add_argument(
                "--kernel-name-base",
                choices=("function", "demangled", "mangled"),
                default="demangled",
                help="Name basis for --kernel-name, --kernel regex, and --kernel-id (default: demangled). Verify the observed spelling across tools.",
            )
            child.add_argument(
                "--nvtx",
                action="store_true",
                help="Collect available native NVTX context independently of filtering; a kernel selector or --nvtx-include is still required.",
            )
            child.add_argument(
                "--nvtx-include",
                help="Native NVTX filter expression; enables NVTX support and can be combined with a kernel selector.",
            )
            child.add_argument(
                "--nvtx-exclude",
                help="Native NVTX exclusion; enables NVTX support and requires a kernel selector or --nvtx-include.",
            )
            child.add_argument(
                "--clock-control",
                help="Request a native clock-control mode. Discover supported values with installed ncu --help; omitted uses its unverified default.",
            )
            child.add_argument(
                "--cache-control",
                help="Request a native cache-control mode. Discover supported values with installed ncu --help; omitted uses its unverified default.",
            )
            child.add_argument(
                "--replay-mode",
                help="Request a native replay mode. Discover supported values with installed ncu --help; omitted uses its unverified default.",
            )
            collection = child.add_mutually_exclusive_group()
            collection.add_argument(
                "--set",
                dest="metric_set",
                help="Native metric set; effective default is basic when no collection option is supplied.",
            )
            collection.add_argument(
                "--section",
                dest="sections",
                action="append",
                help="Native section identifier; repeat for multiple sections. Discover with ncu --list-sections. Replaces --set.",
            )
            collection.add_argument(
                "--metrics",
                help="Native comma-separated metric list; discover supported names with ncu --query-metrics. Replaces --set.",
            )
            child.add_argument("--launch-count", type=count, default=2)
            child.add_argument(
                "--launch-skip",
                type=skip_count,
                default=0,
                help="Explicitly skip matching launches; default 0 makes no warmup assumption.",
            )
            child.add_argument(
                "--profiler-api",
                action="store_true",
                help="Start collection at target cudaProfilerStart; honor cudaProfilerStop.",
            )
            child.add_argument(
                "command",
                nargs=argparse.REMAINDER,
                help="Target executable and arguments after --.",
            )
        else:
            child.add_argument(
                "report", help="Existing nonempty .ncu-rep or .ncu-repz."
            )
    return result


def execute(args):
    run = Run(args)
    try:
        {
            "doctor": doctor,
            "capture-systems": capture_systems,
            "export-systems": export_systems,
            "capture-compute": capture_compute,
            "export-compute": export_compute,
        }[args.action](run, args)
        run.metadata["status"] = "dry_run" if args.dry_run else "succeeded"
        return_code = 0
    except Failure as exc:
        run.metadata["status"] = (
            "timed_out"
            if exc.code == 124
            else "interrupted"
            if exc.code == 130
            else "failed"
        )
        run.metadata["error"] = str(exc)
        return_code = exc.code
    except (OSError, csv.Error) as exc:
        run.metadata["status"] = "failed"
        run.metadata["error"] = str(exc)
        return_code = 1
    run.metadata["finished_utc"] = utc_now()
    run.save()
    print(json.dumps(run.metadata, indent=2))
    return return_code


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.action == "doctor" and not args.output:
            with tempfile.TemporaryDirectory(prefix="nsight-doctor-") as directory:
                args.output = str(Path(directory) / "results")
                return execute(args)
        return execute(args)
    except (Failure, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return getattr(exc, "code", 1)


if __name__ == "__main__":
    sys.exit(main())
