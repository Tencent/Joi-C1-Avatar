# Contributing to Joi C1-Avatar

Thank you for your interest in contributing to **Joi C1-Avatar**!

## Ways to contribute

- **Bug reports**: open an issue using the Bug Report template and include your GPU model, VRAM, OS, CUDA/driver version, and `bootstrap.py plan` JSON output.
- **Prompt recipes**: share reliable motion/expression/agent prompts tested on Turbo for [docs/prompts.md](docs/prompts.md).
- **Code & documentation**: bug fixes, performance improvements, compatibility fixes (Windows / Linux / RTX 40- and 50-series), and English/Chinese doc improvements.

## Development workflow

1. Fork the repository and create a focused branch from the default branch.
2. Make minimal, clean changes and avoid committing large binary files, local outputs (`outputs/`), model weights, or credentials (`.env`, API keys, tokens).
3. Keep `README.md` and `README_zh-CN.md` aligned when updating user-facing documentation.
4. Run the unit tests before opening a pull request:

```bash
python -m unittest tests/test_weight_sources.py tests/test_studio.py tests/test_h3_runtime_opt.py tests/test_conditioning_cache.py
```

If you modified `assistant/`, also run its isolated CPU test suite:

```bash
cd assistant
.venv/bin/python -m unittest discover -s tests
```

## Licensing & attribution

- Independently authored Joi code (CLI, studio frontend, setup/verification tools, packaging scripts) is distributed under the [Apache License 2.0](LICENSE).
- Files derived from MiniMax H3 remain subject to the [MiniMax H3 Community License Agreement](licenses/MiniMax-H3.txt) — preserve upstream source headers and notices.
- Third-party components retain their original licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [NOTICE](NOTICE).
