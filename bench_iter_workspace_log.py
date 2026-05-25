"""Manual real-data smoke/perf run for iter_workspace_log.jsonl."""

from __future__ import annotations

import time
import argparse
from pathlib import Path

from test_iter_workspace_log import build_log_memory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    start = time.perf_counter()
    memory = build_log_memory(limit=args.limit)
    ingest_seconds = time.perf_counter() - start
    print("entries:", len(memory.entries))
    print("tokens:", memory.index.token_len())
    print("signatures:", memory.index.signature_len())
    print("ingest_seconds:", round(ingest_seconds, 3))

    for query in [
        "黑虎虾 价格 108.8",
        "mobile_get_product_id 商品详情",
        "mobile_record_and_analyze_video 违规宣传",
    ]:
        query_start = time.perf_counter()
        results = memory.retrieve(query, top_k=3)
        query_seconds = time.perf_counter() - query_start
        print("\nquery:", query)
        print("query_seconds:", round(query_seconds, 3))
        for result in results:
            print(
                result.entry.memory_id,
                round(result.score, 3),
                f"{result.matched_signatures}/{result.query_signatures}",
                result.content[:180].replace("\n", " "),
            )

    path = Path("/tmp/hippocampus_iter_workspace_memory.json")
    memory.save(path)
    print("\nsaved:", path)


if __name__ == "__main__":
    main()
