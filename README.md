# HIPPOCAMPUS Dynamic Wavelet Matrix

This repository contains a runnable Hippocampus-style contextual memory module
backed by a Rust Dynamic Wavelet Matrix.

Implemented pieces:

- A co-indexed DWM whose high bit-planes store binary signatures and whose low
  bit-planes store token IDs.
- Lossless token-id reconstruction from the same co-indexed matrix used for
  signature search.
- Dynamic bitvectors backed by bit-packed blocks and Fenwick prefix indexes for
  rank/select acceleration.
- Random Indexing signature generation.
- Hamming-ball retrieval with DWM enumeration for small radii and XOR/popcount
  scanning for larger radii.
- Metadata `[start, end]` interval index.
- Candidate validation inside memory spans.
- JSON save/load for rebuilding the DWM streams.
- Batch ingestion using tiktoken `encode_ordinary_batch()` / `encode_batch()`
  and Rust `append_many()` bulk DWM construction.

The implementation requires the local `hippocampus_rs` Rust extension. Python
handles tokenization and metadata orchestration; Rust owns Random Indexing,
the co-indexed DWM, Hamming-ball search, span validation, and candidate ranking.

## Run

```bash
uv sync
uv run maturin build --manifest-path rust/Cargo.toml --out rust/dist
uv pip install --reinstall rust/dist/hippocampus_rs-0.1.0-*.whl
uv run python example.py
uv run pytest -q
```

## Minimal Usage

```python
from hippocampus import HippocampusMemory

memory = HippocampusMemory(hamming_radius=8)
memory.add_memory("Bob won his first video game last Friday.", speaker="Bob")

results = memory.retrieve("When did Bob win the video game?", top_k=3)
context = memory.retrieve_context("When did Bob win the video game?")
```

`retrieve_context` returns plain text that can be inserted into the next LLM
prompt. This is the intended integration point for Walle context management.

## Real-Data Smoke Test

The repository does not commit private runtime logs. To run the optional
`iter_workspace_log.jsonl` smoke test or benchmark, place the JSONL file at the
repository root or point `HIPPOCAMPUS_ITER_LOG_PATH` at it:

```bash
HIPPOCAMPUS_ITER_LOG_PATH=/path/to/iter_workspace_log.jsonl uv run pytest test_iter_workspace_log.py -q
HIPPOCAMPUS_ITER_LOG_PATH=/path/to/iter_workspace_log.jsonl uv run python bench_iter_workspace_log.py --limit 500
```
