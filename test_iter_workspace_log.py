import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from hippocampus import HippocampusMemory, RandomIndexingSignature


DATA_PATH = Path(
    os.environ.get(
        "HIPPOCAMPUS_ITER_LOG_PATH",
        Path(__file__).parent / "iter_workspace_log.jsonl",
    )
)


def entry_text(row: dict) -> str:
    parts = [
        f"时间: {row.get('timestamp', '')}",
        f"工具: {row.get('tool_name', '')}",
        f"参数: {json.dumps(row.get('tool_args', {}), ensure_ascii=False)}",
    ]
    for key in (
        "current_report",
        "last_observation",
        "working_memory",
        "key_results",
        "task_board",
        "done_task_ledger",
        "last_task_ops",
    ):
        value = row.get(key)
        if value:
            parts.append(f"{key}: {value}")
    return "\n".join(parts)


def build_log_memory(limit: int | None = None) -> HippocampusMemory:
    memory = HippocampusMemory(
        signature=RandomIndexingSignature(
            dimension=1024,
            signature_bits=64,
            window_size=3,
            seed=20260402,
        ),
        hamming_radius=12,
        min_match_ratio=0.35,
    )
    rows = []
    with DATA_PATH.open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            if limit is not None and index >= limit:
                break
            row = json.loads(line)
            rows.append(
                {
                    "text": entry_text(row),
                    "memory_id": f"log_{index}",
                    "speaker": row.get("tool_name"),
                    "extra": {
                        "timestamp": row.get("timestamp"),
                        "tool_name": row.get("tool_name"),
                    },
                },
            )
    memory.add_memories(rows)
    return memory


def test_iter_workspace_log_ingest_retrieve_save_load(tmp_path: Path) -> None:
    if not DATA_PATH.exists():
        pytest.skip(
            "set HIPPOCAMPUS_ITER_LOG_PATH or place iter_workspace_log.jsonl "
            "at the repository root"
        )
    memory = build_log_memory(limit=200)
    assert len(memory.entries) == 200
    assert memory.index.token_len() > 10_000
    assert memory.index.signature_len() == memory.index.token_len()

    queries = {
        "黑虎虾 价格 108.8": "黑虎虾",
        "mobile_get_product_id 商品详情": "mobile_get_product_id",
        "mobile_record_and_analyze_video 违规宣传": "mobile_record_and_analyze_video",
    }
    for query, expected in queries.items():
        context = memory.retrieve_context(query, top_k=5)
        assert expected in context

    path = tmp_path / "iter_memory.json"
    memory.save(path)
    restored = HippocampusMemory.load(path)
    assert restored.index.token_len() == memory.index.token_len()
    assert "黑虎虾" in restored.retrieve_context("黑虎虾 价格", top_k=3)
