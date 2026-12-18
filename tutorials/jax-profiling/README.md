# JAX Profiling Tutorials

Tutorial notebooks for profiling JAX programs on NVIDIA GPUs.

- [Profile Launch Bottlenecks in JAX](profile_launch_bottlenecks_in_jax.ipynb)
- [Diagnose Compute- and Memory-Bound Custom JAX Kernels](diagnose_compute_and_memory_bound_custom_jax_kernels.ipynb)
- [Profile Distributed JAX Communication Across GPUs and Nodes](profile_distributed_communication.ipynb)

## Prerequisites

All three notebooks use a Linux host with an NVIDIA Ampere or newer GPU (compute capability 8.0+), a compatible driver, GPU-enabled JAX, and the `nvtx` Python package. Make sure NVIDIA Nsight Systems (`nsys`) is on `PATH`.

| Tutorial | What you need |
| --- | --- |
| Launch bottlenecks | One GPU and XProf. To read HLO metadata, you also need `protoc` on `PATH` and the XLA source tree matching your `jaxlib` build. Set `SRC_PATH_XLA` if the source is outside `/opt/xla`. The final `nsys-jax` exercise is optional. |
| Custom kernels | One GPU, CUDA 12.9+, JAX 0.8.1+, and CUTLASS DSL 4.4+ for the [CuTe DSL integration](https://docs.jax.dev/en/latest/401/cute-dsl.html). You also need Nsight Compute 2026.2.1+ (`ncu`) on `PATH`, Nsight Python 1.0+, and access to GPU performance counters. |
| Distributed communication | At least two visible GPUs on one host. The overlap exercise uses two GPUs. Only the final exercise needs two networked nodes with at least one GPU each, the same JAX environment and tutorial files, and a coordinator address reachable from both nodes. |

## Run in a container

The [NVIDIA NGC JAX container](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/jax) is recommended, but not required. The example below uses `26.11-py3`. See its [release notes](https://docs.nvidia.com/deeplearning/frameworks/jax-release-notes/rel-26-11.html) for driver requirements. CUDA and JAX are provided inside the container.

For this workflow, install Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the GPU host. Run the following command from the repository root.

```bash
docker run --rm -it \
  --gpus all \
  --cap-add=SYS_ADMIN \
  -p 127.0.0.1:8888:8888 \
  -p 127.0.0.1:6006:6006 \
  -e XPROF_HOST=0.0.0.0 \
  -v "$PWD/tutorials/jax-profiling:/tutorial" \
  -w /tutorial \
  nvcr.io/nvidia/jax:26.11-py3 bash
```

The mount keeps notebooks and reports on the host. Docker publishes JupyterLab (port 8888) and XProf (port 6006) only on the host's loopback interface. `XPROF_HOST` lets XProf accept forwarded connections inside the container.

The custom kernels tutorial uses `--cap-add=SYS_ADMIN` for GPU performance counters. You can omit it for the other tutorials. If you see `ERR_NVGPUCTRPERM`, see [NVIDIA's permissions guide](https://developer.nvidia.com/ERR_NVGPUCTRPERM).

Inside the container, install the shared dependencies and the packages for your chosen tutorial, then start JupyterLab.

```bash
# Shared notebook dependencies
python -m pip install jupyterlab ipykernel nvtx

# Launch bottlenecks. Keep pkg_resources available for tools that import it.
python -m pip install "xprof>=2.24.2" "setuptools<81"

# Custom kernels
python -m pip install "nsight-python>=1.0" "nvidia-cutlass-dsl>=4.4"

# Start JupyterLab
python -m jupyterlab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

Open `http://localhost:8888/lab` using the token printed in the terminal. For a remote GPU host, forward the port from your local machine with `ssh -N -L 8888:localhost:8888 user@gpu-host`. The launch bottlenecks notebook shows how to start XProf and forward port 6006 in a separate terminal.

Generated scripts and reports are written to `profile_artifacts/`.

## Use another environment

You can use another compatible container or a Linux Python environment that meets the prerequisites above. For a local installation, follow the [JAX GPU installation instructions](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu), install the Python dependencies for your tutorial, and check that the tools listed under [Prerequisites](#prerequisites) are on `PATH`.

Start JupyterLab from `tutorials/jax-profiling/` with `python -m jupyterlab --no-browser`. Docker and the NVIDIA Container Toolkit are only needed for the container workflow.
