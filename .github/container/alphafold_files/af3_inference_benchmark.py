from __future__ import annotations
import argparse
import json
import os
import pathlib
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import tokamax
    from alphafold3.model import model as af3model


PGLE_RUNS = 3
PROFILE_RUNS = 1
PROFILE_TIMEOUT_SECONDS = 300
PHASE_ENV = "_AF3_BENCHMARK_PHASE"
PGLE_USED_MESSAGE = re.compile(
    r"Found profile(?: for module \S+)?, using profile guided latency estimator"
)


def _write_json(path: pathlib.Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def _xla_flags(original: str, **overrides: str) -> str:
    flags = shlex.split(original)
    retained = []
    index = 0
    while index < len(flags):
        flag = flags[index]
        if flag.removeprefix("--").split("=", 1)[0] in overrides:
            if (
                "=" not in flag
                and index + 1 < len(flags)
                and not flags[index + 1].startswith("--")
            ):
                index += 1
        else:
            retained.append(flag)
        index += 1
    return shlex.join(
        retained + [f"--{name}={value}" for name, value in overrides.items()]
    )


def _worker_env(phase: str, directory: pathlib.Path, pgle_profile=None) -> dict:
    env = dict(os.environ)
    env.update(
        {
            PHASE_ENV: phase,
            "_AF3_PROFILE_DIR": str(directory),
            "JAX_ENABLE_PGLE": "false",
        }
    )
    overrides = {}
    if phase == "collect" or pgle_profile is not None:
        overrides["xla_gpu_enable_latency_hiding_scheduler"] = "true"
        overrides["xla_gpu_pgle_profile_file_or_directory_path"] = str(
            pgle_profile or ""
        )
    if phase == "collect":
        overrides["xla_gpu_enable_command_buffer"] = ""
    if overrides:
        env["XLA_FLAGS"] = _xla_flags(env.get("XLA_FLAGS", ""), **overrides)
    if pgle_profile is not None:
        env["TF_CPP_MIN_LOG_LEVEL"] = "0"
    return env


def _run_worker(command: list[str], env: dict, log: pathlib.Path) -> tuple[float, bool]:
    """Stream required phases while retaining compilation evidence outside KPI timers."""
    started = time.perf_counter()
    profile_used = False
    with log.open("w") as output:
        with subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process:
            for line in process.stdout:
                output.write(line)
                print(line, end="", flush=True)
                profile_used |= PGLE_USED_MESSAGE.search(line) is not None
            returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
    return time.perf_counter() - started, profile_used


def _trace_directory(directory: pathlib.Path) -> pathlib.Path:
    traces = [path for path in directory.glob("plugins/profile/*") if path.is_dir()]
    if len(traces) != 1 or not any(
        path.stat().st_size for path in traces[0].glob("*.xplane.pb")
    ):
        raise RuntimeError(f"Expected a nonempty xplane trace under {directory}")
    return traces[0]


def _capture_trace(
    compiled, model_params, batch, seed: int, directory: pathlib.Path, runs: int
) -> pathlib.Path:
    import jax

    keys = [jax.random.PRNGKey(seed + 2000 + index) for index in range(runs)]
    jax.block_until_ready(keys)
    jax.profiler.start_trace(str(directory))
    try:
        for key in keys:
            jax.block_until_ready(compiled(model_params, key, batch))
    finally:
        jax.profiler.stop_trace()
    return _trace_directory(directory)


def _profile_after_benchmark(
    args, command: list[str], summary: dict, directory: pathlib.Path
) -> None:
    """A diagnostic cannot invalidate completed KPIs or occupy the whole job budget."""
    output_json = pathlib.Path(args.output_json)
    log = directory
    summary.update(profile_requested=True, profile_status="pending")
    summary.pop("profile_path", None)
    started = time.perf_counter()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        trace_dir = pathlib.Path(tempfile.mkdtemp(prefix="xplane-", dir=directory))
        log = trace_dir / "profile.log"
        summary["profile_log"] = str(log)
        _write_json(output_json, summary)
        pgle_profile = (
            summary.get("pgle_profile_path") if summary.get("pgle_applied") else None
        )
        env = _worker_env("profile", trace_dir, pgle_profile)
        env["XLA_FLAGS"] = summary["xla_flags"]
        with log.open("w") as output:
            subprocess.run(
                command,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=PROFILE_TIMEOUT_SECONDS,
                check=True,
            )
        summary.update(
            profile_status="complete", profile_path=str(_trace_directory(trace_dir))
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        summary["profile_status"] = (
            "timed_out" if isinstance(error, subprocess.TimeoutExpired) else "failed"
        )
        print(
            f"WARNING: optional AlphaFold profiling {summary['profile_status']}; see {log}",
            file=sys.stderr,
        )
    summary["profile_wall_time_s"] = time.perf_counter() - started
    try:
        _write_json(output_json, summary)
    except OSError as error:
        print(
            f"WARNING: could not update optional profile status: {error}",
            file=sys.stderr,
        )


def _run_phases(args, command: list[str]) -> None:
    """Fresh workers initialize XLA with each phase's flags and release GPU memory on exit."""
    output_json = pathlib.Path(args.output_json)
    directory = pathlib.Path(
        args.profile_dir or output_json.with_suffix(".profiles")
    ).resolve()
    if args.profile_only:
        summary = json.loads(output_json.read_text())
        expected = {
            "input_json": str(pathlib.Path(args.input_json_path)),
            "model_dir": str(pathlib.Path(args.model_dir).resolve()),
            "num_recycles": args.num_recycles,
            "num_diffusion_samples": args.num_diffusion_samples,
            "flash_attention_implementation": args.flash_attention_implementation,
            "pgle_requested": args.pgle,
        }
        if any(summary.get(name) != value for name, value in expected.items()):
            raise ValueError(
                "--profile-only must match the completed benchmark configuration"
            )
        if summary.get("kpi_runs", 0) < 1 or (
            args.pgle and not summary.get("pgle_applied")
        ):
            raise ValueError(
                "--profile-only requires a successfully completed benchmark"
            )
        _profile_after_benchmark(args, command, summary, directory)
        return

    output_json.unlink(missing_ok=True)
    log_directory = directory if args.pgle else output_json.parent
    log_directory.mkdir(parents=True, exist_ok=True)
    run_dir = pathlib.Path(
        tempfile.mkdtemp(
            prefix="pgle-" if args.pgle else "benchmark-", dir=log_directory
        )
    )
    pgle_profile = None
    phase_times = {}
    collection = {}
    if args.pgle:
        phase_times["pgle_collection_wall_time_s"], _ = _run_worker(
            command, _worker_env("collect", run_dir), run_dir / "collection.log"
        )
        collection = json.loads((run_dir / "collection.json").read_text())
        pgle_profile = pathlib.Path(collection["pgle_profile_path"])
        if not pgle_profile.is_file() or not pgle_profile.stat().st_size:
            raise RuntimeError("PGLE collection produced no instruction profile")
    phase_times["benchmark_wall_time_s"], profile_used = _run_worker(
        command,
        _worker_env("benchmark", run_dir, pgle_profile),
        run_dir / "benchmark.log",
    )
    if args.pgle and not profile_used:
        raise RuntimeError(
            f"XLA did not confirm PGLE profile consumption; see {run_dir / 'benchmark.log'}"
        )
    summary = json.loads(output_json.read_text())
    summary.update(
        collection, **phase_times, pgle_applied=bool(args.pgle and profile_used)
    )
    summary["benchmark_log"] = str(run_dir / "benchmark.log")
    summary["total_jax_compilation_time_s"] = summary[
        "jax_compilation_time_s"
    ] + collection.get("pgle_collection_compilation_time_s", 0)
    _write_json(output_json, summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    if args.profile:
        _profile_after_benchmark(args, command, summary, directory)


def _load_nominal_sequence_length(json_path: pathlib.Path) -> int:
    """Load the sequence from the input file
    Args:
        json_path: path to the input JSON file containing the sequence
    Returns:
        nominal_tokens_proxy: the total sequence length of the input.
    """
    payload = json.loads(json_path.read_text())
    total = 0
    for entry in payload.get("sequences", []):
        for kind in ("protein", "rna", "dna"):
            if kind in entry and "sequence" in entry[kind]:
                total += len(entry[kind]["sequence"])
    return total


def _bucket_for_tokens(num_tokens: int, buckets: list[int]) -> int:
    """Given the number of tokens, return the bucket it falls into.
    If it exceeds all buckets, return the original number of tokens.

    Args:
        num_tokens: the total sequence length of the input
        buckets: the list of bucket sizes to compare against

    Returns:
        bucket_used: the bucket that num_tokens falls into,
            or num_tokens if it exceeds all buckets
    """
    for bucket in buckets:
        if num_tokens <= bucket:
            return bucket
    return num_tokens


def _extract_flops(cost_analysis: Any) -> float | None:
    if cost_analysis is None:
        return None
    if isinstance(cost_analysis, dict):
        for key in ("flops", "FLOPs", "floating_point_operations"):
            if key in cost_analysis:
                try:
                    return float(cost_analysis[key])
                except Exception:
                    pass
    return None


def make_model_config(
    *,
    flash_attention_implementation: tokamax.DotProductAttentionImplementation = "triton",
    num_diffusion_samples: int = 5,
    num_recycles: int = 10,
    return_embeddings: bool = False,
    return_distogram: bool = False,
) -> af3model.Model.Config:
    """Returns a model config with some defaults overridden."""
    from alphafold3.model import model as af3model

    config = af3model.Model.Config()
    config.global_config.flash_attention_implementation = flash_attention_implementation
    config.heads.diffusion.eval.num_samples = num_diffusion_samples
    config.num_recycles = num_recycles
    config.return_embeddings = return_embeddings
    config.return_distogram = return_distogram
    return config


def main() -> None:
    """Main entrypoint for running AF3 inference benchmark on a single input JSON file, and writing a summary of results to an output JSON file."""

    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json-path", required=True)  # Input JSON files
    ap.add_argument("--model-dir", required=True)  # Input random model
    ap.add_argument(
        "--output-json", required=True
    )  # Output JSON file with benchmark results
    # the inputs have exactly the needed number of tokens = buckets
    ap.add_argument(
        "--num-recycles", type=int, default=10
    )  # how many times to run Evoformer on the input, default 10 to match AF3 doc examples
    ap.add_argument(
        "--num-diffusion-samples", type=int, default=1
    )  # this is the number of samples AF3 generates from teh diffusion head. For benchmarking 1 is a good starting point
    ap.add_argument(
        "--flash-attention-implementation",
        default="triton",
        choices=["triton", "cudnn", "xla"],
    )  # here we can chose what FA to use, ideally Triton > CuDNN > XLA
    ap.add_argument(
        "--warm-runs", type=int, default=3
    )  # we are going to run 3 times the main benchmark and report stats from there. There's an additional run on top to avoid compilation time impacting the bench.
    ap.add_argument(
        "--pgle",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect three PGLE executions, then recompile before measuring KPIs.",
    )
    ap.add_argument(
        "--profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture one additional xplane execution after saving KPIs.",
    )
    ap.add_argument(
        "--profile-dir",
        help="Profiling artifacts directory; defaults beside --output-json.",
    )
    ap.add_argument(
        "--profile-only",
        action="store_true",
        help="Only collect a diagnostic trace for an existing matching --output-json.",
    )
    args = ap.parse_args()
    # Tokamax uses absl.flags internally and may parse sys.argv lazily during
    # JAX lowering/compilation. Remove this script's argparse flags so absl does
    # not see unknown flags like --repo-dir or --json-path.
    sys.argv = [sys.argv[0]]

    if args.warm_runs < 1:
        ap.error("--warm-runs must be positive")
    phase = os.environ.get(PHASE_ENV)
    if phase not in (None, "collect", "benchmark", "profile"):
        ap.error(f"Invalid internal benchmark phase: {phase}")
    if phase is None and (args.pgle or args.profile or args.profile_only):
        _run_phases(args, [sys.executable, *sys.orig_argv[1:]])
        return

    import haiku as hk
    import jax
    from jax import numpy as jnp
    import numpy as np
    from alphafold3.common import folding_input
    from alphafold3.constants import chemical_components
    from alphafold3.data import featurisation
    from alphafold3.model import model as af3model
    from alphafold3.model import params as af3params
    from alphafold3.model.components import utils

    input_json_path = pathlib.Path(args.input_json_path)
    model_dir = pathlib.Path(args.model_dir)
    output_json = pathlib.Path(args.output_json)
    # should we move this as an int argument to take, and test just as part of JET with multiple arguments?
    buckets = [512, 1024, 2048, 4096, 5120]

    devices = jax.local_devices(backend="gpu")
    if not devices:
        raise RuntimeError(
            "No GPU devices visible to JAX. This benchmark expects a GPU."
        )
    # pick one single GPU per job
    device = devices[0]

    fold_inputs = list(folding_input.load_fold_inputs_from_path(input_json_path))
    if len(fold_inputs) != 1:
        raise ValueError("Expected exactly one fold input in the JSON file")
    fold_input = fold_inputs[0]
    if not fold_input.rng_seeds:
        raise ValueError("Input JSON must contain at least one model seed")
    rng_seed = int(fold_input.rng_seeds[0])

    # the number of tokens = the sequence length of input_json_path
    nominal_tokens_proxy = _load_nominal_sequence_length(input_json_path)

    # Create features out of the input sequence
    ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)
    featurised_examples = featurisation.featurise_input(
        fold_input=fold_input,
        buckets=buckets,
        ccd=ccd,
        verbose=True,
        ref_max_modified_date=None,
        conformer_max_iterations=None,
        resolve_msa_overlaps=True,
    )
    # For benchmark purposes we can keep only the first featurised example (as they have the same shape)
    example = featurised_examples[0]
    # now call the main function for AF3 inference and create the model
    config = make_model_config(
        flash_attention_implementation=args.flash_attention_implementation,
        num_diffusion_samples=args.num_diffusion_samples,
        num_recycles=args.num_recycles,
        return_embeddings=False,
        return_distogram=False,
    )
    model_params = af3params.get_model_haiku_params(model_dir=model_dir)
    model_params_dev = jax.device_put(model_params, device)
    batch_dev = jax.device_put(
        jax.tree_util.tree_map(
            jnp.asarray, utils.remove_invalidly_typed_feats(example)
        ),
        device,
    )
    rng_key = jax.random.PRNGKey(rng_seed)

    # this comes directly from AF running script
    # https://github.com/google-deepmind/alphafold3/blob/main/run_alphafold.py#L425-L431
    @hk.transform
    def forward_fn(batch):
        """Define AF3 forward pass as a Haiku function"""
        return af3model.Model(config)(batch)

    apply_jit = jax.jit(forward_fn.apply, device=device)

    lower_t0 = time.perf_counter()
    lowered = apply_jit.lower(model_params_dev, rng_key, batch_dev)
    # here we're measuring:
    # - specialization to input shapes/dtypes
    # - creation of JAX intermediate repr
    # - lowering to XLA/Stable HLO input form
    lowering_time_s = time.perf_counter() - lower_t0

    compile_t0 = time.perf_counter()
    # and here we are compiling the model based on the hardware
    compiled = lowered.compile()
    compile_time_s = time.perf_counter() - compile_t0
    # we can then measure the JAX compilation time
    jax_compilation_time = lowering_time_s + compile_time_s
    cost_analysis = None
    for obj in (compiled, lowered):
        try:
            cost_analysis = obj.cost_analysis()
            if cost_analysis:
                break
        except Exception:
            continue
    # here we estimate the TFLOPs
    estimated_flops = _extract_flops(cost_analysis)
    # now we can run the model once to make sure compilation is done
    # and we are not including it in the benchmark time,
    # and also to have a warm start for the following runs
    first_result = compiled(model_params_dev, rng_key, batch_dev)
    jax.block_until_ready(first_result)
    if phase in ("collect", "profile"):
        directory = pathlib.Path(os.environ["_AF3_PROFILE_DIR"])
        trace_dir = _capture_trace(
            compiled,
            model_params_dev,
            batch_dev,
            rng_seed,
            directory,
            PGLE_RUNS if phase == "collect" else PROFILE_RUNS,
        )
        if phase == "collect":
            from jax.experimental import profiler as experimental_profiler

            profile = experimental_profiler.get_profiled_instructions_proto(
                str(trace_dir)
            )
            if not profile:
                raise RuntimeError("PGLE trace contains no instruction timings")
            profile_path = directory / "profile.pb"
            profile_path.write_bytes(profile)
            _write_json(
                directory / "collection.json",
                {
                    "pgle_profile_path": str(profile_path),
                    "pgle_collection_compilation_time_s": jax_compilation_time,
                },
            )
        return
    # compilation is done, now run 3 times
    warm_times: list[float] = []
    warm_result = None
    for i in range(args.warm_runs):
        warm_key = jax.random.PRNGKey(rng_seed + 1000 + i)
        t0 = time.perf_counter()
        warm_result = compiled(model_params_dev, warm_key, batch_dev)
        jax.block_until_ready(warm_result)
        warm_times.append(time.perf_counter() - t0)

    warm_mean_s = statistics.mean(warm_times)
    warm_std_s = statistics.pstdev(warm_times) if len(warm_times) > 1 else 0.0

    true_num_tokens = None
    extraction_time_s = None
    num_samples = None

    extract_t0 = time.perf_counter()
    # here is the run inference
    # https://github.com/google-deepmind/alphafold3/blob/main/run_alphafold.py#L433-L453
    host_result = jax.tree.map(np.asarray, warm_result)
    host_result = jax.tree.map(
        lambda x: (
            x.astype(np.float32) if getattr(x, "dtype", None) == jnp.bfloat16 else x
        ),
        host_result,
    )
    host_result = dict(host_result)
    identifier = np.asarray(model_params["__meta__"]["__identifier__"]).tobytes()
    host_result["__identifier__"] = identifier
    inference_results = list(
        af3model.Model.get_inference_result(
            batch=example,
            result=host_result,
            target_name=fold_input.name,
        )
    )
    extraction_time_s = time.perf_counter() - extract_t0
    if inference_results:
        true_num_tokens = int(len(inference_results[0].metadata["token_chain_ids"]))
        num_samples = int(len(inference_results))

    if true_num_tokens is None:
        true_num_tokens = nominal_tokens_proxy
    bucket_used = _bucket_for_tokens(true_num_tokens, buckets)

    xla_estimated_tflops_per_s = None
    if estimated_flops is not None and warm_mean_s > 0:
        xla_estimated_tflops_per_s = estimated_flops / warm_mean_s / 1.0e12

    compile_free_gpu_seconds = warm_mean_s

    summary = {
        "input_json": str(input_json_path),
        "job_name": fold_input.name,
        "seed_used_for_benchmark": rng_seed,
        "device_platform": device.platform,
        "flash_attention_implementation": args.flash_attention_implementation,
        "num_recycles": args.num_recycles,
        "num_diffusion_samples": args.num_diffusion_samples,
        "warm_runs": args.warm_runs,
        "tokens_used": bucket_used,  # in our case tokens used = the bucket size
        "jax_compilation_time_s": jax_compilation_time,
        "warm_execute_times_s": warm_times,
        "warm_execute_mean_s": warm_mean_s,  # this is the compile-free gpu seconds, since we're using 1 GPU
        "warm_execute_std_s": warm_std_s,
        "compile_free_inference_time_s": warm_mean_s,
        "compile_free_gpu_seconds": compile_free_gpu_seconds,
        "xla_estimated_flops": estimated_flops,
        "xla_estimated_tflops_per_s": xla_estimated_tflops_per_s,
        "extraction_time_s": extraction_time_s,
        "num_output_samples": num_samples,
        "model_dir": str(model_dir.resolve()),
        "pgle_requested": args.pgle,
        "pgle_applied": False,
        "pgle_mode": "manual" if args.pgle else "disabled",
        "pgle_profiling_runs": PGLE_RUNS if args.pgle else 0,
        "profile_requested": args.profile,
        "profile_status": "pending" if args.profile else "disabled",
        "kpi_runs": len(warm_times),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }

    _write_json(output_json, summary)
    if phase is None:
        print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
