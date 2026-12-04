# Ubuntu and WSL2 setup

Use Ubuntu 22.04 LTS or 24.04 LTS on x86-64. On WSL, confirm that the Ubuntu distribution is running in WSL2, and install the NVIDIA display driver on the Windows host. Validate GPU access with `nvidia-smi` inside Ubuntu. Use a persistent Linux filesystem for the repository, datasets and run state.

Install [uv 0.13.9](https://astral.sh/uv/0.13.9/install.sh) following §5 of the specification. Then use the managed CPython distribution and project lock.

~~~sh
uv --version
uv python install 3.12.16
uv lock --check
uv sync --locked --managed-python
uv pip check
uv run --locked python -VV
~~~

For deliberate lock generation when a checkout lacks the root lock, use the pinned uv and interpreter and run `uv lock`, then commit the emitted `uv.lock`. Review the wheel origins in the lock. The project declares the PyTorch CUDA 12.8 index for torch and torchvision, and PyPI for the remaining packages. Preserve the lock across server and WSL.

Use one of `configs/machines/ubuntu_server.example.yaml` and `configs/machines/wsl.example.yaml` as a template for a local profile. Set dataset roots, persistent output/cache roots, and the CUDA ordinal visible to the process. These paths are interpreted from the repository root. Formal execution requires a clean committed source tree with an exact lock and a matching approval. If the source is in a plain folder, initialize Git and commit the source, tests, configurations and lock before collecting acceptance evidence. Keep raw data, run outputs and machine-local profiles outside the Git index.

The operator uses eager FP32 Torch and the pinned RPB semantics. See [environment documentation](../environment/README.md) for the evidence lifecycle.
