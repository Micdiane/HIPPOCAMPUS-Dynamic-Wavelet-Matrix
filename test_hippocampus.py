import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from hippocampus import HippocampusMemory, RandomIndexingSignature
from hippocampus_rs import HippocampusRustIndex, RustRandomIndexingSignature


def build_memory() -> HippocampusMemory:
    memory = HippocampusMemory(
        signature=RandomIndexingSignature(
            dimension=1024,
            signature_bits=64,
            window_size=3,
            seed=7,
        ),
        hamming_radius=12,
        min_match_ratio=0.5,
    )
    memory.add_memory("Bob won his first video game last Friday.", speaker="Bob")
    memory.add_memory("Alice likes concise weekly governance summaries.")
    memory.add_memory("Doubao is the configured model endpoint.")
    return memory


def test_retrieve_and_reconstruct() -> None:
    memory = build_memory()
    results = memory.retrieve("Bob first video game win", top_k=2)
    assert results
    assert "Bob won his first video game" in results[0].content
    assert results[0].matched_signatures > 0


def test_save_and_load(tmp_path: Path) -> None:
    memory = build_memory()
    path = tmp_path / "memory.json"
    memory.save(path)
    restored = HippocampusMemory.load(path)
    context = restored.retrieve_context("configured model endpoint", top_k=1)
    assert "Doubao" in context


def test_rust_append_many_preserves_dwm_queries() -> None:
    index = HippocampusRustIndex(content_max_bit=8, signature_bits=8)
    entries = index.append_many(
        [
            ("a", [1, 2, 3, 2], [10, 11, 12, 11]),
            ("b", [4, 5, 2], [13, 14, 11]),
        ]
    )

    assert index.uses_coindexed_dwm()
    assert [(entry.memory_id, entry.start, entry.end) for entry in entries] == [
        ("a", 0, 4),
        ("b", 4, 7),
    ]
    assert [index.debug_content_access(i) for i in range(index.token_len())] == [
        1,
        2,
        3,
        2,
        4,
        5,
        2,
    ]
    assert index.debug_content_rank(2, index.token_len()) == 3
    assert index.debug_content_select(2, 1) == 1
    assert index.debug_content_select(2, 2) == 3
    assert index.debug_content_select(2, 3) == 6


def test_rust_random_indexing_batch_is_deterministic() -> None:
    signer = RustRandomIndexingSignature(
        dimension=128,
        signature_bits=32,
        non_zero=8,
        window_size=2,
        seed=42,
        projection_non_zero=16,
    )
    token_batches = [[1, 2, 3, 4], [2, 3, 5]]

    first = signer.signatures_batch(token_batches)
    second = signer.signatures_batch(token_batches)

    assert first == second
    assert [len(signatures) for signatures in first] == [4, 3]
    assert any(signature != 0 for signatures in first for signature in signatures)
