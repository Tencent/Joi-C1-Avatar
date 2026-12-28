# Dependency files

- `4090.txt` installs the Python packages used by the JOI C1-Avatar Turbo (RTX 4090 / RTX 50-series, SM ≥ 8.9) inference path. Install a compatible CUDA PyTorch, Triton and FlashAttention (FA4 / FA3 / FA2; runtime auto-selects the highest supported version and falls back to SDPA) first, or use `skills/setup-joi-avatar-turbo/SKILL.md` to prepare the exact environment.
- `turbo.txt` is the package list included by `4090.txt` (including `fastapi`, `uvicorn`, `websockets` for the combined HTTP + WebSocket service, `opencv-python-headless` for 5-frame CPU DIS interpolation, and `diffusers` + `einops` for the RTX 5090 720p `recavsr720` ReCaVSR-5B profile). The setup skill also uses it after installing the pinned CUDA stack and Comfy Kitchen.
- `dsh.txt` is for the separate CPU-only DSH assistant bridge. Its installer creates an isolated environment under `assistant/.venv`.

Keep the Turbo inference environment and DSH bridge environment separate.
