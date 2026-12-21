"""Exercise the real CLI and process boundaries with CPU runtime stand-ins, not GPU qualification."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


BENCHMARK = Path(__file__).resolve().parents[1] / "af3_inference_benchmark.py"
RUNTIME = r"""
import json
import os
from pathlib import Path
import shlex
import sys
import time
from types import ModuleType, SimpleNamespace
from dataclasses import dataclass, field
import numpy as np

phase = os.environ.get("_AF3_BENCHMARK_PHASE", "direct")
active = False
trace_dir = None
clock = 0

def tick():
    global clock
    clock += 1
    return clock
time.perf_counter = tick

def event(kind, **values):
    with open(os.environ["EVENTS"], "a") as output:
        output.write(json.dumps({"phase": phase, "event": kind, **values}) + "\n")

def module(name, **values):
    if name not in sys.modules:
        sys.modules[name] = ModuleType(name)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(module(parent), child, sys.modules[name])
    result = sys.modules[name]
    result.__dict__.update(values)
    return result

def tree_map(function, value):
    if isinstance(value, dict):
        return {key: tree_map(function, item) for key, item in value.items()}
    return function(value)

def block(value):
    event("block")
    return value

def devices(**kwargs):
    event("devices", flags=os.environ.get("XLA_FLAGS", ""))
    return [SimpleNamespace(platform="gpu")]

class Executable:
    def __call__(self, params, key, batch):
        assert sys.gettrace() is None, "config tracer entered execution"
        event("execute", profiled=active, seed=int(key))
        if os.environ.get("FAIL_PHASE") == phase:
            raise RuntimeError("execution failure")
        return {"result": np.array([1.0], dtype=np.float32)}
    def cost_analysis(self):
        return {"flops": 1e12}

class Lowered:
    def compile(self):
        assert sys.gettrace() is None, "config tracer entered compilation"
        event("compile")
        flags = dict(flag.split("=", 1) for flag in shlex.split(os.environ.get("XLA_FLAGS", "")) if "=" in flag)
        profile = flags.get("--xla_gpu_pgle_profile_file_or_directory_path")
        if profile:
            assert Path(profile).read_bytes() == b"instruction-timings"
            if not os.environ.get("NO_PGLE_EVIDENCE"):
                module_name = "" if os.environ.get("OLD_PGLE_LOG") else " for module jit_apply_fn"
                print("Found profile" + module_name + ", using profile guided latency estimator", file=sys.stderr)
        return Executable()
    def cost_analysis(self):
        return {"flops": 1e12}

class Jit:
    def lower(self, *args):
        assert sys.gettrace() is None, "config tracer entered lowering"
        event("lower")
        return Lowered()

def key(seed):
    event("key", seed=seed)
    return np.array(seed)

def start_trace(directory):
    global active, trace_dir
    assert not active
    active = True
    trace_dir = Path(directory) / "plugins/profile/fixture"
    event("trace_start")
    if phase == "profile":
        print('"warm_execute_mean_s": 999')
        if os.environ.get("PROFILE_SLEEP"):
            time.sleep(10)

def stop_trace():
    global active
    assert active
    active = False
    event("trace_stop")
    trace_dir.mkdir(parents=True)
    if not os.environ.get("NO_XPLANE"):
        (trace_dir / "host.xplane.pb").write_bytes(b"trace")

def extract_profile(directory):
    assert not active
    event("extract_profile")
    return b"" if os.environ.get("EMPTY_PGLE") else b"instruction-timings"

module("jax", local_devices=devices, device_put=lambda value, device: value,
       jit=lambda *args, **kwargs: Jit(), block_until_ready=block)
module("jax.numpy", asarray=np.asarray, bfloat16=np.float16)
module("jax.tree_util", tree_map=tree_map)
module("jax.tree", map=tree_map)
module("jax.random", PRNGKey=key)
module("jax.profiler", start_trace=start_trace, stop_trace=stop_trace)
module("jax.experimental.profiler", get_profiled_instructions_proto=extract_profile)
module("haiku", transform=lambda function: SimpleNamespace(apply=function))
module("tokamax")

@dataclass
class Global:
    flash_attention_implementation: str = "triton"
@dataclass
class Eval:
    num_samples: int = 1
@dataclass
class Diffusion:
    eval: Eval = field(default_factory=Eval)
@dataclass
class Heads:
    diffusion: Diffusion = field(default_factory=Diffusion)
@dataclass
class Config:
    global_config: Global = field(default_factory=Global)
    heads: Heads = field(default_factory=Heads)
    num_recycles: int = 10
    return_embeddings: bool = False
    return_distogram: bool = False

class Model:
    Config = Config
    @staticmethod
    def get_inference_result(**kwargs):
        event("extract_result")
        return [SimpleNamespace(metadata={"token_chain_ids": [1]})]

def params(**kwargs):
    assert sys.gettrace() is None, "config tracer entered parameter loading"
    return {"__meta__": {"__identifier__": np.array([1], dtype=np.uint8)}}

module("alphafold3.common.folding_input", load_fold_inputs_from_path=lambda path: [
    SimpleNamespace(rng_seeds=[7], user_ccd=None, name="fixture")])
module("alphafold3.constants.chemical_components", Ccd=lambda **kwargs: None)
module("alphafold3.data.featurisation", featurise_input=lambda **kwargs: [{"batch": np.ones(1)}])
module("alphafold3.model.model", Model=Model)
module("alphafold3.model.params", get_model_haiku_params=params)
module("alphafold3.model.components.utils", remove_invalidly_typed_feats=lambda value: value)
"""


@pytest.fixture
def runtime(tmp_path):
    (tmp_path / "sitecustomize.py").write_text(RUNTIME)
    input_json = tmp_path / "input.json"
    input_json.write_text('{"sequences": [{"protein": {"sequence": "A"}}]}')
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("_AF3_", "JAX_", "XLA_", "TF_CPP_"))
    }
    env.update(PYTHONPATH=str(tmp_path), EVENTS=str(tmp_path / "events.jsonl"))
    return tmp_path, env


def run_benchmark(runtime, *flags, script=BENCHMARK, prefix=(), **overrides):
    directory, env = runtime
    result = subprocess.run(
        [
            sys.executable,
            *prefix,
            str(script),
            "--input-json-path",
            str(directory / "input.json"),
            "--model-dir",
            str(directory / "model"),
            "--output-json",
            str(directory / "result.json"),
            *flags,
        ],
        env={**env, **overrides},
        capture_output=True,
        text=True,
        timeout=30,
    )
    events = (
        [
            json.loads(line)
            for line in (directory / "events.jsonl").read_text().splitlines()
        ]
        if (directory / "events.jsonl").exists()
        else []
    )
    path = directory / "result.json"
    summary = json.loads(path.read_text()) if path.exists() else None
    return result, events, summary


@pytest.mark.parametrize("flags", [(), ("--no-pgle", "--no-profile")])
def test_default_path_preserves_kpis_seeds_and_flags(runtime, flags):
    result, events, summary = run_benchmark(
        runtime, *flags, XLA_FLAGS="--unrelated=original"
    )
    assert result.returncode == 0, result.stderr
    assert {event["phase"] for event in events} == {"direct"}
    executions = [event for event in events if event["event"] == "execute"]
    assert [event["seed"] for event in executions] == [7, 1007, 1008, 1009]
    assert not any(event["profiled"] for event in executions)
    assert summary["warm_execute_times_s"] == [1, 1, 1]
    assert summary["warm_execute_mean_s"] == summary["compile_free_gpu_seconds"] == 1
    assert summary["jax_compilation_time_s"] == 2
    assert summary["xla_flags"] == "--unrelated=original"
    assert summary["pgle_requested"] is summary["pgle_applied"] is False
    assert summary["profile_status"] == "disabled"
    assert result.stdout.count('"warm_execute_mean_s"') == 1


@pytest.mark.parametrize("pgle,profile", [(True, False), (False, True), (True, True)])
def test_separate_phases_fixed_counts_and_clean_kpis(runtime, pgle, profile):
    flags = [
        "--pgle" if pgle else "--no-pgle",
        "--profile" if profile else "--no-profile",
    ]
    result, events, summary = run_benchmark(
        runtime,
        *flags,
        XLA_FLAGS="--xla_gpu_enable_latency_hiding_scheduler=false --xla_gpu_enable_command_buffer=FUSION",
    )
    assert result.returncode == 0, result.stderr
    phases = [event["phase"] for event in events if event["event"] == "devices"]
    assert phases == (["collect"] if pgle else []) + ["benchmark"] + (
        ["profile"] if profile else []
    )
    expected_counts = {
        "benchmark": 4,
        **({"collect": 4} if pgle else {}),
        **({"profile": 2} if profile else {}),
    }
    for phase, count in expected_counts.items():
        executions = [
            event
            for event in events
            if event["event"] == "execute" and event["phase"] == phase
        ]
        assert len(executions) == count
        assert [event["profiled"] for event in executions] == [False] + [
            phase != "benchmark"
        ] * (count - 1)
    if pgle:
        collect_flags, benchmark_flags = [
            event["flags"] for event in events if event["event"] == "devices"
        ][:2]
        assert (
            "--xla_gpu_enable_command_buffer=" in collect_flags
            and "FUSION" not in collect_flags
        )
        assert "--xla_gpu_enable_command_buffer=FUSION" in benchmark_flags
        assert "--xla_gpu_enable_latency_hiding_scheduler=false" not in benchmark_flags
        assert "--xla_gpu_enable_latency_hiding_scheduler=true" in benchmark_flags
        assert Path(summary["pgle_profile_path"]).read_bytes() == b"instruction-timings"
    assert summary["pgle_applied"] == pgle
    assert summary["pgle_profiling_runs"] == (3 if pgle else 0)
    assert summary["profile_status"] == ("complete" if profile else "disabled")
    assert summary["kpi_runs"] == 3 and summary["warm_execute_times_s"] == [1, 1, 1]
    assert result.stdout.count('"warm_execute_mean_s"') == 1
    assert '"warm_execute_mean_s": 999' not in result.stdout


@pytest.mark.parametrize("failure", ["EMPTY_PGLE", "NO_XPLANE"])
def test_invalid_collection_never_runs_kpis(runtime, failure):
    (runtime[0] / "result.json").write_text('{"stale": true}')
    result, events, summary = run_benchmark(runtime, "--pgle", **{failure: "1"})
    assert result.returncode != 0
    assert {event["phase"] for event in events} == {"collect"}
    assert summary is None
    assert '"warm_execute_mean_s"' not in result.stdout


def test_unconfirmed_pgle_is_not_reported_as_success(runtime):
    result, _, summary = run_benchmark(runtime, "--pgle", NO_PGLE_EVIDENCE="1")
    assert result.returncode != 0
    assert "did not confirm PGLE" in result.stderr
    assert summary["pgle_applied"] is False
    assert '"warm_execute_mean_s"' not in result.stdout


def test_legacy_xla_consumption_log_is_accepted(runtime):
    result, _, summary = run_benchmark(runtime, "--pgle", OLD_PGLE_LOG="1")
    assert result.returncode == 0, result.stderr
    assert summary["pgle_applied"] is True


@pytest.mark.parametrize("failure", ["FAIL_PHASE", "NO_XPLANE"])
def test_diagnostic_failure_preserves_completed_kpis(runtime, failure):
    result, _, summary = run_benchmark(
        runtime, "--profile", **{failure: "profile" if failure == "FAIL_PHASE" else "1"}
    )
    assert result.returncode == 0, result.stderr
    assert "WARNING: optional AlphaFold profiling failed" in result.stderr
    assert summary["profile_status"] == "failed"
    assert summary["warm_execute_times_s"] == [1, 1, 1]


def test_diagnostic_timeout_preserves_completed_kpis(runtime):
    script = runtime[0] / BENCHMARK.name
    script.write_text(
        BENCHMARK.read_text().replace(
            "PROFILE_TIMEOUT_SECONDS = 300", "PROFILE_TIMEOUT_SECONDS = 0.1"
        )
    )
    result, _, summary = run_benchmark(
        runtime, "--profile", script=script, PROFILE_SLEEP="1"
    )
    assert result.returncode == 0, result.stderr
    assert summary["profile_status"] == "timed_out"
    assert summary["kpi_runs"] == 3 and summary["warm_execute_mean_s"] == 1


def test_unwritable_optional_profile_directory_does_not_prevent_benchmark(runtime):
    blocked = runtime[0] / "blocked"
    blocked.write_text("not a directory")
    result, _, summary = run_benchmark(
        runtime, "--profile", "--profile-dir", str(blocked)
    )
    assert result.returncode == 0, result.stderr
    assert summary["profile_status"] == "failed"
    assert summary["warm_execute_times_s"] == [1, 1, 1]


def test_benchmark_failure_prevents_optional_profile(runtime):
    result, events, _ = run_benchmark(runtime, "--profile", FAIL_PHASE="benchmark")
    assert result.returncode != 0
    assert "profile" not in {event["phase"] for event in events}


@pytest.mark.parametrize("pgle", [False, True])
def test_separate_profile_only_reuses_benchmark_without_printing_kpis(runtime, pgle):
    flag = "--pgle" if pgle else "--no-pgle"
    result, before_events, before = run_benchmark(runtime, flag)
    assert result.returncode == 0, result.stderr
    result, events, after = run_benchmark(runtime, flag, "--profile-only")
    assert result.returncode == 0, result.stderr
    assert {event["phase"] for event in events[len(before_events) :]} == {"profile"}
    assert after["profile_status"] == "complete"
    for field in (
        "warm_execute_times_s",
        "jax_compilation_time_s",
        "pgle_applied",
        "xla_flags",
    ):
        assert after[field] == before[field]
    assert '"warm_execute_mean_s"' not in result.stdout


def test_profile_only_rejects_missing_or_mismatched_benchmark(runtime):
    result, _, _ = run_benchmark(runtime, "--profile-only")
    assert result.returncode != 0
    assert run_benchmark(runtime)[0].returncode == 0
    result, _, _ = run_benchmark(runtime, "--profile-only", "--num-recycles", "11")
    assert result.returncode != 0
    assert "must match" in result.stderr


@pytest.mark.parametrize(
    "flags", [("--warm-runs", "0"), ("--pgle-runs", "2"), ("--profile-runs", "2")]
)
def test_invalid_or_unsupported_counts_fail_before_device_initialization(
    runtime, flags
):
    result, events, _ = run_benchmark(runtime, *flags)
    assert result.returncode == 2
    assert not events


def test_workers_preserve_python_launcher(runtime):
    wrapper = runtime[0] / "wrapper.py"
    wrapper.write_text(
        "import os,runpy,sys\nfrom pathlib import Path\n"
        "with Path(os.environ['EVENTS']).open('a') as output:\n"
        " output.write('{\"event\": \"launcher\", \"phase\": \"' + os.environ.get('_AF3_BENCHMARK_PHASE', 'parent') + '\"}\\n')\n"
        "sys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    result, events, _ = run_benchmark(runtime, "--pgle", prefix=[str(wrapper)])
    assert result.returncode == 0, result.stderr
    assert [event["phase"] for event in events if event["event"] == "launcher"] == [
        "parent",
        "collect",
        "benchmark",
    ]
