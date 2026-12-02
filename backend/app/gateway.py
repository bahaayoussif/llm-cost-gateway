"""A small LLM gateway: route each request to a cheap or expensive tier, cache
repeats (exact match first, then semantic match through Chroma), and keep a
ledger of what every product feature spends.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import httpx
import yaml


def estimate_tokens(text: str) -> int:
    """Rough token count (about four characters per token). Good enough for routing and budgeting."""
    return max(1, len(text) // 4)


class Config:
    def __init__(self, path: Path):
        raw = yaml.safe_load(Path(path).read_text())
        self.tiers: dict[str, dict] = raw["tiers"]
        self.long_prompt_tokens: int = raw["routing"]["long_prompt_tokens"]
        self.hard_keywords: list[str] = [k.lower() for k in raw["routing"]["hard_keywords"]]
        self.ttl: int = raw["cache"]["ttl_seconds"]
        self.semantic: dict = raw["cache"].get("semantic") or {"enabled": False}

    def cost(self, tier: str, input_tokens: int, output_tokens: int) -> float:
        t = self.tiers[tier]
        return (input_tokens * t["input_per_mtok"] + output_tokens * t["output_per_mtok"]) / 1_000_000


# ---------- providers ----------
def mock_provider(tier: dict, messages: list[dict]) -> str:
    """Deterministic fake model. The large tier 'thinks' longer and writes more."""
    last = messages[-1]["content"]
    big = tier["model"].startswith("large")
    time.sleep(0.02 if big else 0.004)
    body = "A detailed answer covering the main points, the trade-offs and a recommendation. " * (3 if big else 1)
    return f"[{tier['model']}] {body}(You asked: {last[:60]})"


def openai_compatible_provider(tier: dict, messages: list[dict]) -> str:
    """Any endpoint that speaks the OpenAI chat format. Ollama (open-source models) does, and ignores the key."""
    base_url = os.getenv("LLM_BASE_URL") or tier["base_url"]  # the env var wins, e.g. inside Docker
    res = httpx.post(base_url.rstrip("/") + "/chat/completions",
                     headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY', 'ollama')}"},
                     json={"model": tier["model"], "messages": messages}, timeout=180)
    res.raise_for_status()
    return res.json()["choices"][0]["message"]["content"]


PROVIDERS = {"mock": mock_provider, "openai_compatible": openai_compatible_provider}


# ---------- gateway ----------
class Gateway:
    def __init__(self, config: Config, clock=time.time, semantic_cache=None):
        self.config = config
        self.clock = clock
        self.semantic = semantic_cache  # a SemanticCache, or None to use exact matching only
        self.cache: dict[str, tuple[float, str, int]] = {}
        self.ledger: list[dict] = []

    def route(self, messages: list[dict]) -> tuple[str, str]:
        """Return (tier, reason)."""
        text = " ".join(m["content"] for m in messages)
        tokens = estimate_tokens(text)
        if tokens > self.config.long_prompt_tokens:
            return "large", f"long prompt ({tokens} tokens)"
        lowered = text.lower()
        for keyword in self.config.hard_keywords:
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                return "large", f"keyword: {keyword}"
        return "small", "short and simple"

    @staticmethod
    def _key(tier: str, messages: list[dict]) -> str:
        normalised = "|".join(f"{m['role']}:{' '.join(m['content'].lower().split())}" for m in messages)
        return hashlib.sha256(f"{tier}|{normalised}".encode()).hexdigest()

    def chat(self, feature: str, messages: list[dict], tier: str = "auto") -> dict:
        start = time.perf_counter()
        if tier == "auto":
            tier, reason = self.route(messages)
        elif tier in self.config.tiers:
            reason = "requested by caller"
        else:
            raise ValueError(f"Unknown tier: {tier}")
        spec = self.config.tiers[tier]
        in_tok = estimate_tokens(" ".join(m["content"] for m in messages))
        key = self._key(tier, messages)
        prompt = " ".join(messages[-1]["content"].split())
        hit = self.cache.get(key)
        cache_kind, matched = None, None
        if hit and self.clock() - hit[0] < self.config.ttl:
            cache_kind, reply, out_tok = "exact", hit[1], hit[2]
        elif self.semantic and len(messages) == 1:  # only single-turn prompts: history changes the meaning
            found = self._semantic_call("lookup", tier, prompt, self.clock(), self.config.ttl)
            if found:
                cache_kind, reply, out_tok, matched = "semantic", found["reply"], found["output_tokens"], found["matched_prompt"]
        cached = cache_kind is not None
        if cached:
            cost = 0.0
        else:
            reply = PROVIDERS[spec["provider"]](spec, messages)
            out_tok = estimate_tokens(reply)
            cost = self.config.cost(tier, in_tok, out_tok)
            self.cache[key] = (self.clock(), reply, out_tok)
            if self.semantic and len(messages) == 1:
                self._semantic_call("store", tier, prompt, reply, out_tok, self.clock())
        record = {
            "feature": feature, "tier": tier, "model": spec["model"], "cached": cached, "cache": cache_kind,
            "matched_prompt": matched, "reason": reason,
            "input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": cost,
            # what this request would have cost with no cache and everything on the large tier
            "baseline_usd": self.config.cost("large", in_tok, out_tok) if "large" in self.config.tiers else cost,
            "latency_ms": (time.perf_counter() - start) * 1000,
        }
        self.ledger.append(record)
        return {"reply": reply, **record}

    def _semantic_call(self, method: str, *args):
        """Run a semantic-cache operation; if it fails (for example the embedding model
        cannot be downloaded), switch the semantic cache off and carry on without it."""
        try:
            return getattr(self.semantic, method)(*args)
        except Exception as err:
            print(f"Semantic cache disabled after an error: {err}")
            self.semantic = None
            return None

    def stats(self) -> dict:
        n = len(self.ledger)
        spent = sum(r["cost_usd"] for r in self.ledger)
        baseline = sum(r["baseline_usd"] for r in self.ledger)
        by_feature, by_tier = defaultdict(lambda: {"requests": 0, "cost_usd": 0.0, "cache_hits": 0}), defaultdict(int)
        for r in self.ledger:
            f = by_feature[r["feature"]]
            f["requests"] += 1
            f["cost_usd"] += r["cost_usd"]
            f["cache_hits"] += int(r["cached"])
            by_tier[r["tier"]] += 1
        return {
            "requests": n, "spent_usd": spent, "baseline_usd": baseline,
            "saved_usd": baseline - spent, "saved_percent": 100 * (baseline - spent) / baseline if baseline else 0.0,
            "cache_hit_rate": sum(r["cached"] for r in self.ledger) / n if n else 0.0,
            "exact_hits": sum(r["cache"] == "exact" for r in self.ledger),
            "semantic_hits": sum(r["cache"] == "semantic" for r in self.ledger),
            "semantic_cache": self.semantic is not None,
            "mean_latency_ms": sum(r["latency_ms"] for r in self.ledger) / n if n else 0.0,
            "by_feature": [{"feature": k, **v} for k, v in sorted(by_feature.items(), key=lambda t: -t[1]["cost_usd"])],
            "by_tier": [{"tier": k, "requests": v} for k, v in sorted(by_tier.items())],
        }

    def reset(self) -> None:
        self.cache.clear()
        self.ledger.clear()
        if self.semantic:
            self.semantic.clear()
