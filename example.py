"""Run a small Hippocampus memory demo."""

from __future__ import annotations

from hippocampus import HippocampusMemory, RandomIndexingSignature


def main() -> None:
    memory = HippocampusMemory(
        signature=RandomIndexingSignature(
            dimension=1024,
            signature_bits=64,
            window_size=3,
            seed=42,
        ),
        hamming_radius=12,
        min_match_ratio=0.5,
    )

    memory.add_memory(
        "Bob won his first video game last Friday night.",
        speaker="Bob",
        extra={"source": "dialogue"},
    )
    memory.add_memory(
        "Alice prefers governance dashboards with compact weekly summaries.",
        speaker="Alice",
        extra={"source": "dialogue"},
    )
    memory.add_memory(
        "The Doubao API should be used as the model endpoint for this project.",
        speaker="System",
        extra={"source": "config"},
    )

    query = "Bob first video game win"
    results = memory.retrieve(query, top_k=3)
    print("uses_rust_dwm:", memory.uses_rust_dwm)
    print("query:", query)
    for index, result in enumerate(results, start=1):
        print(
            f"{index}. score={result.score:.3f} "
            f"matches={result.matched_signatures}/{result.query_signatures} "
            f"distance={result.best_distance} text={result.content}"
        )

    print("\ncontext:")
    print(memory.retrieve_context(query, top_k=2))


if __name__ == "__main__":
    main()
