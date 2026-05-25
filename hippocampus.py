"""Hippocampus-style contextual memory module.

The module implements the paper's two-stream design:

* Co-indexed DWM: signature bit-planes and token-id bit-planes in one matrix.
* Lossless reconstruction and Hamming-ball candidate search over that matrix.

This implementation requires the local ``hippocampus_rs`` Rust extension.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from hippocampus_rs import HippocampusRustIndex, RustRandomIndexingSignature
import tiktoken


TokenExtractor = Callable[[str], Sequence[str]]


@dataclass(slots=True)
class MemoryEntry:
    """Metadata block pointing into the co-indexed DWM stream."""

    memory_id: str
    start: int
    end: int
    signature_start: int
    signature_end: int
    text: str
    speaker: str | None = None
    timestamp: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedMemory:
    """A validated memory candidate returned by retrieval."""

    entry: MemoryEntry
    content: str
    score: float
    matched_signatures: int
    query_signatures: int
    best_distance: int | None


class RandomIndexingSignature:
    """Build context-aware binary signatures from token-id streams.

    The default mode uses sparse random indexing to create contextual token
    vectors, then applies fixed sparse random hyperplanes to produce a SimHash-
    style signature. This matches the paper's random-indexing intent while
    keeping Hamming distances comparable across tokens and queries.
    """

    def __init__(
        self,
        dimension: int = 1024,
        signature_bits: int = 64,
        non_zero: int = 8,
        window_size: int = 4,
        seed: int = 13,
        projection_non_zero: int = 16,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if signature_bits <= 0:
            raise ValueError("signature_bits must be positive")
        if non_zero <= 0 or non_zero > dimension:
            raise ValueError("non_zero must be in (0, dimension]")
        if projection_non_zero <= 0 or projection_non_zero > dimension:
            raise ValueError("projection_non_zero must be in (0, dimension]")
        self.dimension = dimension
        self.signature_bits = signature_bits
        self.non_zero = non_zero
        self.window_size = window_size
        self.seed = seed
        self.projection_non_zero = projection_non_zero
        self._base_cache: dict[int, tuple[tuple[int, int], ...]] = {}
        self._projection_cache: dict[int, tuple[tuple[int, int], ...]] = {}
        self._rust = RustRandomIndexingSignature(
            dimension=dimension,
            signature_bits=signature_bits,
            non_zero=non_zero,
            window_size=window_size,
            seed=seed,
            projection_non_zero=projection_non_zero,
        )

    def signatures(self, token_ids: Sequence[int]) -> list[int]:
        return self._rust.signatures(list(token_ids))

    def signatures_batch(self, token_batches: Sequence[Sequence[int]]) -> list[list[int]]:
        return self._rust.signatures_batch([list(token_ids) for token_ids in token_batches])

    def signatures_python(self, token_ids: Sequence[int]) -> list[int]:
        contexts = self.context_vectors(token_ids)
        return [self.signature_from_context(context) for context in contexts]

    def context_vectors(self, token_ids: Sequence[int]) -> list[dict[int, int]]:
        vectors: list[dict[int, int]] = []
        for index in range(len(token_ids)):
            start = max(0, index - self.window_size)
            end = min(len(token_ids), index + self.window_size + 1)
            context: dict[int, int] = defaultdict(int)
            for token_id in token_ids[start:end]:
                for dim, sign in self.base_vector(token_id):
                    context[dim] += sign
            vectors.append({dim: value for dim, value in context.items() if value})
        return vectors

    def signature_from_context(self, context: dict[int, int]) -> int:
        signature = 0
        for bit_index in range(self.signature_bits):
            score = 0
            for dim, sign in self.projection(bit_index):
                score += context.get(dim, 0) * sign
            if score > 0:
                signature |= 1 << bit_index
        return signature

    def base_vector(self, token_id: int) -> tuple[tuple[int, int], ...]:
        if token_id not in self._base_cache:
            rng = self._rng("base", token_id)
            dims = rng.sample(range(self.dimension), self.non_zero)
            signs = [1] * (self.non_zero // 2)
            signs.extend([-1] * (self.non_zero - len(signs)))
            rng.shuffle(signs)
            self._base_cache[token_id] = tuple(zip(dims, signs, strict=True))
        return self._base_cache[token_id]

    def projection(self, bit_index: int) -> tuple[tuple[int, int], ...]:
        if bit_index not in self._projection_cache:
            rng = self._rng("projection", bit_index)
            dims = rng.sample(range(self.dimension), self.projection_non_zero)
            signs = [1 if rng.random() >= 0.5 else -1 for _ in dims]
            self._projection_cache[bit_index] = tuple(
                zip(dims, signs, strict=True)
            )
        return self._projection_cache[bit_index]

    def to_dict(self) -> dict[str, int]:
        return {
            "dimension": self.dimension,
            "signature_bits": self.signature_bits,
            "non_zero": self.non_zero,
            "window_size": self.window_size,
            "seed": self.seed,
            "projection_non_zero": self.projection_non_zero,
        }

    @classmethod
    def from_dict(cls, data: dict[str, int]) -> "RandomIndexingSignature":
        return cls(**data)

    def _rng(self, namespace: str, value: int) -> random.Random:
        raw = f"{self.seed}:{namespace}:{value}".encode("utf-8")
        digest = hashlib.blake2b(raw, digest_size=8).digest()
        return random.Random(int.from_bytes(digest, "big"))


class HippocampusMemory:
    """Contextual memory backed by a co-indexed Rust DWM."""

    def __init__(
        self,
        encoding_name: str = "cl100k_base",
        signature: RandomIndexingSignature | None = None,
        content_max_bit: int = 32,
        hamming_radius: int = 8,
        enumerate_limit: int = 4096,
        min_match_ratio: float = 0.6,
        keyword_extractor: TokenExtractor | None = None,
    ) -> None:
        self.encoding_name = encoding_name
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.signature = signature or RandomIndexingSignature()
        self.content_max_bit = content_max_bit
        self.index = HippocampusRustIndex(
            content_max_bit=content_max_bit,
            signature_bits=self.signature.signature_bits,
            enumerate_limit=enumerate_limit,
        )
        self.hamming_radius = hamming_radius
        self.enumerate_limit = enumerate_limit
        self.min_match_ratio = min_match_ratio
        self.keyword_extractor = keyword_extractor
        self.entries: list[MemoryEntry] = []
        self._starts: list[int] = []
        self._entry_by_id: dict[str, MemoryEntry] = {}

    @property
    def uses_rust_dwm(self) -> bool:
        return True

    def add_memory(
        self,
        text: str,
        memory_id: str | None = None,
        speaker: str | None = None,
        timestamp: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        return self.add_memories(
            [
                {
                    "text": text,
                    "memory_id": memory_id,
                    "speaker": speaker,
                    "timestamp": timestamp,
                    "extra": extra,
                }
            ]
        )[0]

    def add_memories(self, memories: Sequence[dict[str, Any]]) -> list[MemoryEntry]:
        texts = [str(memory["text"]) for memory in memories]
        token_batches = self._encode_batch(texts)
        if len(token_batches) == 1:
            memory = memories[0]
            return [
                self._append_tokenized_memory(
                    text=texts[0],
                    token_ids=token_batches[0],
                    memory_id=memory.get("memory_id"),
                    speaker=memory.get("speaker"),
                    timestamp=memory.get("timestamp"),
                    extra=memory.get("extra"),
                )
            ]

        signatures = self.signature.signatures_batch(token_batches)
        rust_memories = []
        next_start = self.index.token_len()
        for memory, text, token_ids, signature_ids in zip(
            memories, texts, token_batches, signatures, strict=True
        ):
            memory_id = memory.get("memory_id") or self._new_memory_id(text, next_start)
            rust_memories.append((memory_id, token_ids, signature_ids))
            next_start += len(token_ids)

        rust_entries = self.index.append_many(rust_memories)
        entries = []
        for memory, text, rust_entry in zip(memories, texts, rust_entries, strict=True):
            entry = MemoryEntry(
                memory_id=rust_entry.memory_id,
                start=rust_entry.start,
                end=rust_entry.end,
                signature_start=rust_entry.signature_start,
                signature_end=rust_entry.signature_end,
                text=text,
                speaker=memory.get("speaker"),
                timestamp=memory.get("timestamp") or time.time(),
                extra=memory.get("extra") or {},
            )
            self.entries.append(entry)
            self._starts.append(entry.start)
            self._entry_by_id[entry.memory_id] = entry
            entries.append(entry)
        return entries

    def _append_tokenized_memory(
        self,
        text: str,
        token_ids: list[int],
        memory_id: str | None = None,
        speaker: str | None = None,
        timestamp: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        signatures = self.signature.signatures(token_ids)
        memory_id = memory_id or self._new_memory_id(text, self.index.token_len())
        rust_entry = self.index.append(memory_id, token_ids, signatures)
        entry = MemoryEntry(
            memory_id=rust_entry.memory_id,
            start=rust_entry.start,
            end=rust_entry.end,
            signature_start=rust_entry.signature_start,
            signature_end=rust_entry.signature_end,
            text=text,
            speaker=speaker,
            timestamp=timestamp or time.time(),
            extra=extra or {},
        )
        self.entries.append(entry)
        self._starts.append(entry.start)
        self._entry_by_id[entry.memory_id] = entry
        return entry

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        hamming_radius: int | None = None,
        min_matches: int | None = None,
    ) -> list[RetrievedMemory]:
        query_signatures = self.query_signatures(query)
        if not query_signatures:
            return []
        radius = self.hamming_radius if hamming_radius is None else hamming_radius
        required = min_matches or self._default_required_matches(
            len(query_signatures)
        )
        lexical_scores = {
            entry.memory_id: self._lexical_overlap(query, entry.text)
            for entry in self.entries
        }
        rust_results = self.index.search(
            query_signatures,
            radius,
            top_k=top_k,
            min_matches=required,
            lexical_scores=lexical_scores,
        )
        results: list[RetrievedMemory] = []
        for rust_result in rust_results:
            entry = self._entry_by_id[rust_result.memory_id]
            results.append(
                RetrievedMemory(
                    entry=entry,
                    content=self.reconstruct(entry),
                    score=rust_result.score,
                    matched_signatures=rust_result.matched_signatures,
                    query_signatures=rust_result.query_signatures,
                    best_distance=rust_result.best_distance,
                )
            )
        return results

    def retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        max_tokens: int | None = None,
        hamming_radius: int | None = None,
    ) -> str:
        memories = self.retrieve(
            query=query,
            top_k=top_k,
            hamming_radius=hamming_radius,
        )
        lines: list[str] = []
        used_tokens = 0
        for memory in memories:
            prefix = ""
            if memory.entry.speaker:
                prefix = f"{memory.entry.speaker}: "
            text = f"{prefix}{memory.content}"
            token_count = len(self.encoding.encode(text))
            if max_tokens is not None and used_tokens + token_count > max_tokens:
                break
            lines.append(text)
            used_tokens += token_count
        return "\n".join(lines)

    def query_signatures(self, query: str) -> list[int]:
        if self.keyword_extractor is None:
            return self.signature.signatures(self.encoding.encode(query))

        parts = [part for part in self.keyword_extractor(query) if part]
        signatures: list[int] = []
        for part in parts:
            signatures.extend(self.signature.signatures(self.encoding.encode(part)))
        return signatures or self.signature.signatures(self.encoding.encode(query))

    def reconstruct(self, entry: MemoryEntry) -> str:
        token_ids = self.index.reconstruct_token_ids(entry.memory_id)
        return self.encoding.decode(token_ids)

    def save(self, path: str | Path) -> None:
        data = {
            "encoding_name": self.encoding_name,
            "signature": self.signature.to_dict(),
            "content_max_bit": self.content_max_bit,
            "hamming_radius": self.hamming_radius,
            "enumerate_limit": self.enumerate_limit,
            "min_match_ratio": self.min_match_ratio,
            "content_values": self.index.content_values(),
            "signature_values": self.index.signature_values(),
            "entries": [asdict(entry) for entry in self.entries],
        }
        Path(path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        keyword_extractor: TokenExtractor | None = None,
    ) -> "HippocampusMemory":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        memory = cls(
            encoding_name=data["encoding_name"],
            signature=RandomIndexingSignature.from_dict(data["signature"]),
            content_max_bit=data["content_max_bit"],
            hamming_radius=data["hamming_radius"],
            enumerate_limit=data["enumerate_limit"],
            min_match_ratio=data["min_match_ratio"],
            keyword_extractor=keyword_extractor,
        )
        memory.entries = [MemoryEntry(**entry) for entry in data["entries"]]
        memory._starts = [entry.start for entry in memory.entries]
        memory._entry_by_id = {entry.memory_id: entry for entry in memory.entries}
        rust_entries = [
            (
                entry.memory_id,
                entry.start,
                entry.end,
                entry.signature_start,
                entry.signature_end,
            )
            for entry in memory.entries
        ]
        memory.index = HippocampusRustIndex.from_parts(
            data["content_values"],
            data["signature_values"],
            rust_entries,
            content_max_bit=data["content_max_bit"],
            signature_bits=data["signature"]["signature_bits"],
            enumerate_limit=data["enumerate_limit"],
        )
        return memory

    def _default_required_matches(self, query_signature_count: int) -> int:
        if query_signature_count <= 2:
            return query_signature_count
        return max(1, math.ceil(query_signature_count * self.min_match_ratio))

    def _lexical_overlap(self, query: str, text: str) -> float:
        query_terms = {term.lower() for term in self._simple_keyword_extract(query)}
        text_terms = {term.lower() for term in self._simple_keyword_extract(text)}
        if not query_terms:
            return 0.0
        return len(query_terms & text_terms) / len(query_terms)

    def _simple_keyword_extract(self, query: str) -> list[str]:
        words = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", query)
        if not words:
            return [query]
        stop_words = {
            "a",
            "an",
            "the",
            "is",
            "are",
            "was",
            "were",
            "what",
            "when",
            "where",
            "who",
            "how",
            "why",
            "did",
            "does",
            "do",
            "i",
            "you",
            "he",
            "she",
            "it",
            "we",
            "they",
        }
        filtered = [word for word in words if word.lower() not in stop_words]
        return filtered or words

    def _new_memory_id(self, text: str, start: int) -> str:
        raw = f"{start}:{text}".encode("utf-8")
        digest = hashlib.blake2b(raw, digest_size=8).hexdigest()
        return f"mem_{digest}"

    def _encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        if not texts:
            return []
        if hasattr(self.encoding, "encode_ordinary_batch"):
            return self.encoding.encode_ordinary_batch(list(texts))
        if hasattr(self.encoding, "encode_batch"):
            return self.encoding.encode_batch(list(texts))
        return [self.encoding.encode(text) for text in texts]
