# recsys-pytorch

Recommender system models in PyTorch, trained on synthetic data. Currently: Factorization Machine (FM) and DeepFM.

Companion repo to [RustRetrieve](https://github.com/gwenmabon/rustretrieve), a real-time retrieval and ranking engine in Rust. RustRetrieve handles candidate retrieval and serving; this repo trains the ranking models.

## Quick start

```bash
uv sync
uv run python scripts/make_synthetic.py
uv run python scripts/train_synthetic.py
uv run pytest
```
