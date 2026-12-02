"""FastAPI front door for the gateway."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .gateway import Config, Gateway

ROOT = Path(__file__).resolve().parents[1]


def build_gateway() -> Gateway:
    config = Config(Path(os.getenv("PRICES_FILE", ROOT / "prices.yaml")))
    semantic = None
    if config.semantic.get("enabled"):
        try:
            from .semantic_cache import SemanticCache

            semantic = SemanticCache(
                max_distance=float(os.getenv("SEMANTIC_MAX_DISTANCE", config.semantic.get("max_distance", 0.15))),
                embedding=os.getenv("SEMANTIC_EMBEDDING", config.semantic.get("embedding", "minilm")),
                name="llm-cache" if os.getenv("CHROMA_PATH") or os.getenv("CHROMA_HOST") else None,
            )
        except Exception as err:  # chromadb missing or its server unreachable: run without it
            print(f"Semantic cache disabled: {err}")
    return Gateway(config, semantic_cache=semantic)


gateway = build_gateway()

app = FastAPI(title="LLM Cost Gateway")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatIn(BaseModel):
    feature: str = Field("default", description="which product feature is calling, for the spend report")
    messages: list[Message] = Field(min_length=1)
    tier: str = "auto"


def sample_prompts() -> list[tuple[str, str]]:
    rows = []
    for line in (ROOT / "data" / "sample_prompts.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            feature, prompt = line.split("\t", 1)
            rows.append((feature, prompt))
    return rows


@app.get("/api/config")
def config():
    return {"tiers": gateway.config.tiers, "long_prompt_tokens": gateway.config.long_prompt_tokens,
            "uses_mock": all(t["provider"] == "mock" for t in gateway.config.tiers.values()),
            "semantic_cache": gateway.semantic is not None,
            "semantic_max_distance": gateway.semantic.max_distance if gateway.semantic else None}


@app.post("/api/chat")
def chat(body: ChatIn):
    try:
        return gateway.chat(body.feature, [m.model_dump() for m in body.messages], body.tier)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
    except Exception as err:  # provider failure
        raise HTTPException(status_code=502, detail=f"The model provider failed: {err}")


@app.get("/api/stats")
def stats():
    return gateway.stats()


@app.post("/api/replay-sample")
def replay_sample():
    """Send the bundled sample prompts through the gateway to populate the report."""
    for feature, prompt in sample_prompts():
        gateway.chat(feature, [{"role": "user", "content": prompt}])
    return gateway.stats()


@app.post("/api/reset")
def reset():
    gateway.reset()
    return {"status": "cleared"}
