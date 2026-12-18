# Notices

Three files in this directory contain output of third-party software. They are trimmed excerpts of NVIDIA's own MaxText run: llama2-7b, sequence length 4096, synthetic data, FSDP over 8 NVIDIA H100 NVL GPUs, gradient accumulation 3, in the container image `nvcr.io/nvidia/jax:25.08-maxtext-py3` with the MaxText it contains. The other files in this directory are NVIDIA-authored synthetic data.

| File | Content | Local changes |
|---|---|---|
| `train_step_flash_after_optimizations.txt` | Optimized HLO that XLA produced for the training step (`jit_train_step`) with MaxText's `flash` attention | Kept only the lines that carry custom calls, fusion kinds, collectives or activation shapes; added a first comment line that describes the excerpt |
| `train_step_cudnn_te_after_optimizations.txt` | The same with `cudnn_flash_te` attention | As above |
| `maxtext_fsdp_gpu0_trace.csv` | GPU 0 kernel trace of the run, exported with Nsight Systems as `nsys stats --report cuda_gpu_trace --format csv` | Kept the first 2,700 rows (0.84 s of one steady-state step) and dropped the Device column; added a first comment line that describes the excerpt |

| Upstream project | Version used | License |
|---|---|---|
| [MaxText](https://github.com/AI-Hypercomputer/maxtext) | [3662540ee852d0d8f8333a36c04ddc0f1316ebfb](https://github.com/AI-Hypercomputer/maxtext/tree/3662540ee852d0d8f8333a36c04ddc0f1316ebfb) | Apache-2.0 |
| [XLA](https://github.com/openxla/xla) | NVIDIA's 25.08 release branch, commit `f25ee50e96cee47384633f894f4b423bbd99c3e1` in the image: upstream [f0939ffc98f791276a03385c2eb5b336aff8f02d](https://github.com/openxla/xla/tree/f0939ffc98f791276a03385c2eb5b336aff8f02d) plus 30 commits | Apache-2.0 |

The Apache License 2.0 text is in the repository's top-level license file.
