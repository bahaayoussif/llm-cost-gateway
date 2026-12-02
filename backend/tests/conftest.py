import os

# Use the built-in hashing embedder in tests so nothing is downloaded.
os.environ.setdefault("SEMANTIC_EMBEDDING", "hash")
os.environ.setdefault("SEMANTIC_MAX_DISTANCE", "0.3")
