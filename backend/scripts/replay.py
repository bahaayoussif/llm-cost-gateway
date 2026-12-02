"""Replay a file of prompts through the gateway and print what routing and caching saved.

One prompt per line (optionally `feature<TAB>prompt`). To use a public prompt
set such as LMSYS-Chat-1M, export the first user message of each conversation
to a text file first.

    python scripts/replay.py --prompts data/sample_prompts.txt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.gateway import Config, Gateway  # noqa: E402

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, default=root / "data" / "sample_prompts.txt")
    parser.add_argument("--prices", type=Path, default=root / "prices.yaml")
    parser.add_argument("--semantic", choices=["off", "hash", "minilm"], default="off",
                        help="also use the Chroma semantic cache with this embedder")
    parser.add_argument("--max-distance", type=float, default=0.15)
    args = parser.parse_args()
    semantic = None
    if args.semantic != "off":
        from app.semantic_cache import SemanticCache

        semantic = SemanticCache(max_distance=args.max_distance, embedding=args.semantic)
    gw = Gateway(Config(args.prices), semantic_cache=semantic)
    for line in args.prompts.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            feature, _, prompt = line.rpartition("\t")
            gw.chat(feature or "default", [{"role": "user", "content": prompt}])
    s = gw.stats()
    print(f"Requests:        {s['requests']}")
    print(f"Cache hit rate:  {s['cache_hit_rate']:.0%} ({s['exact_hits']} exact, {s['semantic_hits']} semantic)")
    print(f"Spent:           ${s['spent_usd']:.6f}")
    print(f"All-large, no cache: ${s['baseline_usd']:.6f}")
    print(f"Saved:           {s['saved_percent']:.0f}%")
    for f in s["by_feature"]:
        print(f"  {f['feature']:<12} {f['requests']:>3} requests  ${f['cost_usd']:.6f}  {f['cache_hits']} cache hits")
