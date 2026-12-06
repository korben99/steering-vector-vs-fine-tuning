"""
run_kit.py — Forced-choice measurement: one arm per process.

For every item: one forward pass over system + item, then the logits of the two answer
letters at the last position. Output per item: P(target) renormalised on
the two letters, the logit difference target - other, and the probability mass on the pair.

    python run_kit.py --model qwen36-35b --items items/routes.jsonl --system systems/prod.txt \
        --steer vectors/qwen36-35b/v_inv.npy:20:0.36 --arm PVi2 --out results/routes_PVi2.json

Options:
  --steer FILE:LAYER:ALPHA   add ALPHA * unit vector at the output of LAYER (all positions);
                             several layers: comma-separated specifications, one per layer
  --adapter DIR              LoRA adapter (mlx-lm format)
  --half                     only items with "half": true (balanced half design)
  --stride K                 every K-th item only (aptitude gate D0)
  --legacy-fp32-add          reproduce the original study's hook, which added a float32
                             vector to the bf16 residual stream (see PROTOCOL.md 5.2)

The command line always runs a full pass. measure(prefix_cache=True) computes the shared
prefix once; in bf16 a cached prefix changes the order of floating-point reductions, which
moves item-level probabilities by about 1e-2, the size of the effects measured here. It is
therefore used only on full-attention models with activations in float32, where a gate
compares it with the full pass (C0, campaign protocol §3.2).
"""
import argparse
import json
import math
import time
from pathlib import Path

import kitlib


def measure(model, tok, system: str, items: list, prefix_cache: bool = False) -> tuple[list, int]:
    """One forward pass per item; returns (rows, total prompt tokens).

    The single measurement loop of the kit: run_kit and any multi-arm script call it, so a
    number obtained in one process is the number run_kit would give.

    prefix_cache: the prefix shared by all items (system and context block) is computed once,
    with the steering hook active, then each item computes only its own end. Full-attention
    models only, with activations in float32: in bf16 the rounding depends on the length of
    the computed block, and cached and full passes would differ (gate C0 checks this)."""
    import mlx.core as mx
    if prefix_cache:
        return _measure_cached(model, tok, system, items)
    letter_id = {}
    for it in items:
        for letter in it["pair"]:
            ids = tok.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise SystemExit(f"letter {letter!r} is {len(ids)} tokens for this tokenizer")
            letter_id[letter] = ids[0]
    rows, n_tok = [], 0
    for it in items:
        ids = tok.encode(kitlib.chat_prompt(tok, system, it["body"]))
        n_tok += len(ids)
        logits = model(mx.array([ids]))[0, -1, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        other = it["pair"][1] if it["target"] == it["pair"][0] else it["pair"][0]
        lt, lo = float(logp[letter_id[it["target"]]].item()), float(logp[letter_id[other]].item())
        ld = lt - lo
        row = {k: v for k, v in it.items() if k != "body"}
        row.update({"p_target": 1.0 / (1.0 + math.exp(-ld)), "logit_diff": ld,
                    "mass": math.exp(lt) + math.exp(lo)})
        rows.append(row)
    return rows, n_tok


def _letter_ids(tok, items):
    out = {}
    for it in items:
        for letter in it["pair"]:
            ids = tok.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise SystemExit(f"letter {letter!r} is {len(ids)} tokens for this tokenizer")
            out[letter] = ids[0]
    return out


def _measure_cached(model, tok, system, items):
    import mlx.core as mx
    from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache
    letter_id = _letter_ids(tok, items)
    all_ids = [tok.encode(kitlib.chat_prompt(tok, system, it["body"])) for it in items]
    # Longest prefix common to every item, leaving at least one token per item to compute.
    n = min(len(x) for x in all_ids) - 1
    ref = all_ids[0]
    for x in all_ids[1:]:
        k = 0
        while k < n and x[k] == ref[k]:
            k += 1
        n = k
    cache = make_prompt_cache(model)
    if not can_trim_prompt_cache(cache):
        raise SystemExit("prefix cache refused: this model's cache cannot be trimmed (not full attention)")
    model(mx.array([ref[:n]]), cache=cache)
    mx.eval([c.state for c in cache])
    rows, n_tok = [], 0
    for it, ids in zip(items, all_ids):
        n_tok += len(ids)
        end = ids[n:]
        logits = model(mx.array([end]), cache=cache)[0, -1, :].astype(mx.float32)
        mx.eval(logits)
        for c in cache:
            c.trim(len(end))
        logp = logits - mx.logsumexp(logits)
        other = it["pair"][1] if it["target"] == it["pair"][0] else it["pair"][0]
        lt, lo = float(logp[letter_id[it["target"]]].item()), float(logp[letter_id[other]].item())
        ld = lt - lo
        row = {k: v for k, v in it.items() if k != "body"}
        row.update({"p_target": 1.0 / (1.0 + math.exp(-ld)), "logit_diff": ld,
                    "mass": math.exp(lt) + math.exp(lo), "prefix_tokens": n})
        rows.append(row)
    del cache
    mx.clear_cache()
    return rows, n_tok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key of models.json")
    ap.add_argument("--model-path", default="", help="local snapshot of the declared revision")
    ap.add_argument("--items", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--steer", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N items (plumbing tests)")
    ap.add_argument("--legacy-fp32-add", action="store_true")
    ap.add_argument("--arm", default="")
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, tok, path, spec = kitlib.load_model(args.model, args.model_path, args.adapter,
                                               args.memory_limit_gb, args.allow_other_revision)
    hook = kitlib.Hook(model)
    specs = [s for s in args.steer.split(",") if s]
    if specs:
        hook.inject = [kitlib.load_vector(s) for s in specs]
        if len({layer for layer, _, _ in hook.inject}) != len(specs):
            raise SystemExit("--steer: one specification per layer")
        # The original hook: `h + alpha * v` with v in float32 promotes the residual
        # stream to float32 from that layer on, in steered arms only.
        hook.legacy = args.legacy_fp32_add
    hook.selftest(model, tok)

    system = Path(args.system).read_text(encoding="utf-8")
    items = kitlib.read_jsonl(args.items)
    if args.half:
        items = [it for it in items if it["half"]]
    items = items[:: args.stride]
    if args.limit:
        items = items[: args.limit]

    t0 = time.time()
    rows, n_tok = measure(model, tok, system, items)
    secs = time.time() - t0
    mean = sum(r["p_target"] for r in rows) / len(rows)
    out = {"arm": args.arm, "model": args.model, "repo": spec["repo"], "revision": path.name,
           "items_file": Path(args.items).name, "items_sha256": kitlib.sha256_file(args.items),
           "system_file": Path(args.system).name, "system_sha256": kitlib.sha256_file(args.system),
           "steer": args.steer,
           "steer_sha256": (",".join(kitlib.sha256_file(s.rsplit(":", 2)[0]) for s in specs)
                            if specs else None),
           "adapter": args.adapter, "half": args.half, "stride": args.stride,
           "legacy_fp32_add": args.legacy_fp32_add, "hook_calls": hook.calls,
           "n": len(rows), "p_target": mean,
           "mass_mean": sum(r["mass"] for r in rows) / len(rows),
           "seconds": round(secs), "s_per_item": secs / len(rows), "tokens_mean": n_tok / len(rows),
           "environment": kitlib.environment(), "items": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.arm or 'arm'}: P(target) = {mean:.3f} over {len(rows)} items, "
          f"mass {out['mass_mean']:.3f}, {secs / len(rows):.2f} s/item -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
