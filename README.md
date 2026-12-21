# rsflow

An ergonomic, lightweight, cloud-native Python toolkit for remote sensing preprocessing and spatial-aware machine learning, inspired by R's `RStoolbox`.

> **Status:** Early development (`v0.1.0.dev0`) — repository scaffolding and CI are in place; core modules are under active development.

## Planned MVP Modules (`v0.1`)

- **`rsflow.io`** — Cloud-native raster and vector I/O utilities for remote sensing data.
- **`rsflow.preprocess`** — Preprocessing helpers such as raster alignment and terrain/radiometric corrections.
- **`rsflow.ml`** — Spatial-aware machine learning utilities built for remote sensing workflows.

## Development Setup

Install `rsflow` in editable mode with development tools:

```bash
git clone https://github.com/yusri-k/rsflow.git
cd rsflow
pip install -e ".[dev]"
```

Run checks locally:

```bash
ruff check .
ruff format --check .
mypy src/rsflow
pytest
```

## License

MIT — see [LICENSE](LICENSE).
