# GPU environment

v1 targets a native x86-64 Linux host with an idle GeForce RTX 4090 reporting about 24 GiB. The hardware check is deliberate. The local build targets the device family with compute capability 8.9. CPU archive verification is independent of the GPU stack.

## Host

Validation used Ubuntu 22.04, Linux 6.8, NVIDIA driver 560.35.03 and the CUDA 12.6 toolkit. Use a compatible driver and install the full toolkit with nvcc. Build the user environments locally. The launcher uses `/usr/bin/python3` (3.10+). Each GPU profile needs its own Python version, venv support and development headers. The installer can also provision those interpreters locally with uv.

On Ubuntu, the following installs common host utilities with the system package manager. The NVIDIA driver, Vulkan ICD and CUDA toolkit must already be available or installed separately.

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-dev python3-venv bubblewrap zstd tar build-essential git \
  libgl1 libglib2.0-0 libgomp1 libvulkan1 libxext6 libxrender1 libsm6 libfontconfig1
export RSI_CUDA=/usr/local/cuda-12.6
nvidia-smi
./rsi doctor --host-only --tasks fastgs-rendering --gpu 0
```

- Use an ordinary user with working unprivileged user namespaces. The evaluator uses Bubblewrap to isolate the filesystem, network, processes and GPU device nodes. It needs a merged /usr layout. Avoid placing RSI_HOME, agent workspaces or private inputs under /usr, which workers can read.
- tttLRM requires cgroup v2, a running systemd user manager, a usable session bus, permission to create scopes with memory limits and a sufficient locked-memory hard limit. The host checks NVML through the driver library. Run `systemd-run --user --scope --quiet true` in the same login session. If this fails, fix the session before running tttLRM.
- PERF-GS requires the NVIDIA Vulkan ICD at /etc/vulkan/icd.d/nvidia_icd.json, four available physical CPU cores and at least 8 GiB free in /dev/shm. Set RSI_RESERVED_CPUS to comma-separated logical CPU IDs to exclude those cores and their SMT siblings. Keep the CPU and disk lightly loaded for calibration.
- Use a local filesystem that permits execution, hard links, file locking, Unix sockets and atomic renames. An SSD and 64–128 GiB of RAM are recommended for video tasks. Reserve at least 200 GB for an all-task installation, prepared inputs and working space, plus the original inputs and retained runs. Use `./rsi prepare --plan` to see required sources.
- Set RSI_HOME before every command. Keep it separate from the code, source data and submission trees. For a different release or artifact set, start with a fresh data root. All official worker processes get fresh writable caches.

## Runtime groups

| Package | Interpreter and tensor library | Additional dependencies |
| --- | --- | --- |
| env-static | CPython 3.10, PyTorch 2.4.0+cu121 | Host judge, CUDA rasterizers, simple-knn, fused SSIM, Scaffold dependencies, SlangPy and Vulkan |
| env-dynamic | CPython 3.12, PyTorch 2.8.0+cu128 | gsplat, native rasterization, fused SSIM, TensorDict, TorchMetrics and supporting modules |
| env-feedforward and ff-support | CPython 3.10, PyTorch 2.6.0+cu124 | gsplat, Triton, tttLRM dependencies and the depth initialization checkpoint |

## Build the runtimes

Start with the smallest set of tasks you want to run. FastGS, Scaffold-GS and PERF-GS only need `static`. The two 4D tasks add `dynamic`. Prepare `feedforward` only when you choose a tttLRM task. The two Agentic GS variants also have [their own installation instructions](../../../open-research/agentic-gs/README.md#quickstart).

```bash
export RSI_HOME="$HOME/rsi-data/v1"
export RSI_CUDA=/usr/local/cuda-12.6
export MAX_JOBS=4
./rsi setup --tasks fastgs-rendering --plan
./rsi setup --tasks fastgs-rendering --check
./rsi setup --tasks fastgs-rendering
```

`--plan` shows the selected profiles. `--check` checks the build tools without installing packages. The last command downloads dependencies and builds the CUDA extensions. The first two commands require no data or model credentials. Run `./rsi doctor --tasks fastgs-rendering --gpu 0` after [preparing the inputs](DATA.md). Change GPU 0 to an idle device.

The default installer prefers a complete `/usr/bin/python3.10` or `/usr/bin/python3.12`. Choose one of these paths if the build check reports missing prerequisites.

- **System Python.** Install matching `python3.10-venv` and `python3.10-dev` packages for the static profile. For 4D tasks also install Python 3.12, `python3.12-venv` and `python3.12-dev`, or use the uv option. Select `--python-provider system` to require system interpreters.
- **User-local Python.** With `uv` on `PATH`, run `./rsi setup --tasks fastgs-rendering --python-provider uv`. The helper downloads a managed Python under `RSI_HOME/runtime/static`. This keeps it available to isolated workers. The host driver, toolkit and Bubblewrap are still required.

`./rsi setup --tasks fastgs-training,freetimegs-training` selects the static and dynamic environments. `./rsi setup --tasks all` explicitly requests every environment. The profile form `./rsi setup static` remains available. Use one data root throughout an experiment. Rerun an interrupted build with the same options. The helper leaves completed profiles untouched and refuses to overwrite unrelated directories.

CUDA extensions are built from temporary source copies. Setup also compiles gsplat for the profiles that use it. Build in a trusted environment, keep the cache outside the repository and record the hardware and package versions with any new measurements.

## Diagnose a failure

Run `./rsi doctor --tasks TASK --gpu N` after installation and `./rsi smoke TASK --gpu N --keep` on an idle GPU. The runner prints its work directory and retains failed worker logs. Build and import failures are separate from failed metric checks. A missing system library, incompatible GPU, unstable timing or failed host meter stops the measurement. No CPU fallback is used for scores.

The importers and baseline loaders assume trusted artifacts. Run unfamiliar submissions in a dedicated machine or VM with a restricted account. The isolation was designed for controlled research experiments and has not had an independent security review.
