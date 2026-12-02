from pathlib import Path

from fastapi.testclient import TestClient

from app.gateway import Config, Gateway
from app.semantic_cache import SemanticCache
from app.main import app

PRICES = Path(__file__).resolve().parents[1] / "prices.yaml"
client = TestClient(app)


def user(text):
    return [{"role": "user", "content": text}]


def test_routing_rules():
    gw = Gateway(Config(PRICES))
    assert gw.route(user("What time is it?"))[0] == "small"
    assert gw.route(user("Please analyze this contract"))[0] == "large"
    assert gw.route(user("word " * 2000)) == ("large", "long prompt (2500 tokens)")


def test_cache_hit_is_free_and_expires():
    now = [1000.0]
    gw = Gateway(Config(PRICES), clock=lambda: now[0])
    first = gw.chat("support", user("Hello  there"))
    second = gw.chat("support", user("hello there"))  # same after normalising case and spaces
    assert not first["cached"] and first["cost_usd"] > 0
    assert second["cached"] and second["cost_usd"] == 0 and second["reply"] == first["reply"]
    now[0] += gw.config.ttl + 1
    assert not gw.chat("support", user("hello there"))["cached"]


def test_semantic_cache_reuses_answer_for_reworded_prompt():
    gw = Gateway(Config(PRICES), semantic_cache=SemanticCache(max_distance=0.3, embedding="hash"))
    first = gw.chat("support", user("How do I reset my password?"))
    reworded = gw.chat("support", user("How can I reset my password"))
    different = gw.chat("support", user("Where is my invoice for last month?"))
    assert first["cache"] is None
    assert reworded["cache"] == "semantic" and reworded["cost_usd"] == 0 and reworded["reply"] == first["reply"]
    assert reworded["matched_prompt"] == "How do I reset my password?"
    assert different["cache"] is None
    s = gw.stats()
    assert s["semantic_hits"] == 1 and s["exact_hits"] == 0
    gw.reset()
    assert gw.chat("support", user("How can I reset my password"))["cache"] is None


def test_semantic_cache_is_per_tier_and_skips_conversations():
    gw = Gateway(Config(PRICES), semantic_cache=SemanticCache(max_distance=0.3, embedding="hash"))
    gw.chat("x", user("How do I reset my password?"), tier="small")
    assert gw.chat("x", user("How can I reset my password"), tier="large")["cache"] is None
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "How can I reset my password"}]
    assert gw.chat("x", history, tier="small")["cache"] is None


def test_broken_semantic_cache_is_switched_off_not_fatal():
    class Broken:
        def lookup(self, *a):
            raise RuntimeError("model download failed")

    gw = Gateway(Config(PRICES), semantic_cache=Broken())
    assert gw.chat("x", user("Hello"))["cache"] is None and gw.semantic is None
    assert gw.chat("x", user("Hello"))["cache"] == "exact"


def test_stats_show_savings_against_all_large_baseline():
    gw = Gateway(Config(PRICES))
    for _ in range(3):
        gw.chat("support", user("What are your opening hours?"))
    gw.chat("analytics", user("Compare A and B step by step"))
    s = gw.stats()
    assert s["requests"] == 4 and s["cache_hit_rate"] == 0.5
    assert 0 < s["spent_usd"] < s["baseline_usd"] and s["saved_percent"] > 0
    assert {f["feature"] for f in s["by_feature"]} == {"support", "analytics"}


def test_api_chat_replay_and_validation():
    client.post("/api/reset")
    r = client.post("/api/chat", json={"feature": "x", "messages": user("Hi"), "tier": "large"}).json()
    assert r["tier"] == "large" and r["reason"] == "requested by caller"
    assert client.post("/api/chat", json={"messages": user("Hi"), "tier": "huge"}).status_code == 422
    stats = client.post("/api/replay-sample").json()
    assert stats["requests"] == 26 and stats["cache_hit_rate"] > 0.3
