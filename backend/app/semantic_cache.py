"""Semantic cache backed by Chroma (open-source vector database).

The exact-match cache only helps when a prompt repeats word for word. This one
stores each prompt as an embedding and reuses an answer when a new prompt is
close enough in meaning ("How do I reset my password?" / "How can I reset my
password"). It saves more, at a risk: a subtly different question can get the
cached answer. `max_distance` controls that trade-off; lower is stricter.

Embeddings:
  minilm  Chroma's default all-MiniLM-L6-v2 model (open source, downloaded on first use)
  hash    a tiny built-in word-hashing embedder: no download, word overlap only.
          Good for tests and offline demos, not for real paraphrase matching.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import uuid

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings


class HashEmbedding(EmbeddingFunction):
    def __init__(self, dim: int = 256):
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            v = [0.0] * self.dim
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vectors.append([x / norm for x in v])
        return vectors

    # Chroma asks custom embedders to describe themselves so collections can be reopened.
    @staticmethod
    def name() -> str:
        return "word-hash"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "HashEmbedding":
        return HashEmbedding(**config)


def make_client():
    """CHROMA_HOST -> a Chroma server; CHROMA_PATH -> a folder on disk; neither -> in memory."""
    if os.getenv("CHROMA_HOST"):
        return chromadb.HttpClient(host=os.environ["CHROMA_HOST"], port=int(os.getenv("CHROMA_PORT", "8000")))
    if os.getenv("CHROMA_PATH"):
        return chromadb.PersistentClient(path=os.environ["CHROMA_PATH"])
    return chromadb.EphemeralClient()


class SemanticCache:
    def __init__(self, max_distance: float = 0.15, embedding: str = "minilm", client=None, name: str | None = None):
        self.max_distance = max_distance
        self.client = client or make_client()
        self.name = name or f"llm-cache-{uuid.uuid4().hex[:12]}"
        self._kwargs = {"metadata": {"hnsw:space": "cosine"}}
        if embedding == "hash":
            self._kwargs["embedding_function"] = HashEmbedding()
        self.collection = self.client.get_or_create_collection(self.name, **self._kwargs)

    def lookup(self, tier: str, prompt: str, now: float, ttl: float) -> dict | None:
        """Closest stored prompt for this tier, if it is near enough and not expired."""
        res = self.collection.query(query_texts=[prompt], n_results=1, where={"tier": tier})
        if not res["ids"] or not res["ids"][0]:
            return None
        distance, meta = res["distances"][0][0], res["metadatas"][0][0]
        if distance > self.max_distance or now - meta["ts"] >= ttl:
            return None
        return {"reply": meta["reply"], "output_tokens": int(meta["out_tok"]),
                "matched_prompt": res["documents"][0][0], "distance": float(distance)}

    def store(self, tier: str, prompt: str, reply: str, output_tokens: int, now: float) -> None:
        key = hashlib.sha256(f"{tier}|{prompt}".encode()).hexdigest()
        self.collection.upsert(ids=[key], documents=[prompt],
                               metadatas=[{"tier": tier, "reply": reply, "out_tok": output_tokens, "ts": now}])

    def clear(self) -> None:
        self.client.delete_collection(self.name)
        self.collection = self.client.get_or_create_collection(self.name, **self._kwargs)
