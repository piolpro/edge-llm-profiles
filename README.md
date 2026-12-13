# edge-llm-profiles

Hardware-aware local LLM model recommendation profiles for VRAM, RAM, context and quantization constraints.

![CI](https://github.com/piolpro/edge-llm-profiles/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

`edge-llm-profiles` ranks practical local-model profiles against hardware constraints. It exposes the assumptions behind each recommendation instead of presenting model choice as a black box.

## Features

- Curated model-class profiles for common local LLM sizes
- VRAM/RAM/context fit scoring
- Quantization-aware memory estimates
- Machine-readable rationale for every recommendation
- Extensible JSON profile format

## Install

```bash
pip install .
```

For development, clone the repository and run it directly:

```bash
python -m pip install -e .
```

## Quick start

```bash
edge-llm-profiles recommend --vram 16 --ram 32 --context 32768
edge-llm-profiles list
```

## Test

```bash
python -m unittest discover -s tests -v
```

The core library uses only the Python standard library unless explicitly documented otherwise.

## License

MIT. See [LICENSE](LICENSE).
