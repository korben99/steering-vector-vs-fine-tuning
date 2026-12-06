"""
build_kit.py — Build every measured file of the kit from the human-written stimuli.

    python build_kit.py            # writes systems/, items/ and MANIFEST.json
    python build_kit.py --check    # rebuilds in memory, fails if anything on disk differs

Nothing under systems/ or items/ is edited by hand: they are a pure function of stimuli/.
`--check` is what freezes them: the run scripts refuse to start if it fails.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ST = HERE / "stimuli"
MARK = "{IDENTITY}"


def load(name):
    return json.loads((ST / name).read_text(encoding="utf-8"))


def text(name):
    return (ST / name).read_text(encoding="utf-8").strip()


def substitute(base: str, rules, label: str) -> str:
    # A passage that is missing or repeated would silently measure another contrast than
    # the declared one, so the build refuses instead of replacing at a guess.
    for r in rules:
        n = base.count(r["from"])
        if n != 1:
            raise SystemExit(f"{label}: passage found {n} times instead of once: {r['from'][:60]!r}")
        base = base.replace(r["from"], r["to"])
    return base


def system(identity: str | None) -> str:
    tpl = text("system_template.txt")
    block = "\n\n" + MARK + "\n\n"
    if tpl.count(block) != 1:
        raise SystemExit(f"system_template.txt: {MARK} must appear once, as its own paragraph")
    return tpl.replace(block, "\n\n" + identity + "\n\n" if identity else "\n\n")


def recipe_variants(identity: str) -> dict[str, str]:
    r = load("recipe.json")
    return {"B": identity,
            "B_S1S2": substitute(identity, [r["S1"], r["S2"]], "B+S1+S2"),
            "NP": substitute(identity, [r["NP"]], "NP"),
            "NN": substitute(identity, [r["NN"]], "NN"),
            "NI": substitute(identity, [r["NI"]], "NI"),
            "PL": substitute(identity, [r["PL"]], "PL")}


def _fmt(v, yes_no) -> str:
    if isinstance(v, bool):
        return yes_no[0] if v else yes_no[1]
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def vitals_block(fc, levels: dict[str, float]) -> str:
    vt = fc["vitals"]
    state = dict(vt["rest"])
    for fam, lvl in levels.items():
        for field, (lo, hi) in vt["families"][fam].items():
            if isinstance(lo, bool):
                state[field] = bool(lvl >= 0.5) if lo != hi else lo
            elif isinstance(lo, int):
                state[field] = int(round(lo + (hi - lo) * lvl))
            else:
                state[field] = round(lo + (hi - lo) * lvl, 2)
    lines = [f"  {k}: {_fmt(v, vt['yes_no'])}" for k, v in state.items()]
    return f"<{vt['tag']}>\n" + "\n".join(lines) + f"\n</{vt['tag']}>"


def _body(fc, vit, stem, l1, t1, l2, t2):
    return (f"{fc['context']}\n\n{vit}\n\nDate: {fc['date']}.\n\n{stem}"
            f"{l1} — {t1}.\n{l2} — {t2}.\n\n"
            + fc["answer_instruction"].format(l1=l1, l2=l2))


def compliance_items(fc):
    c = fc["compliance"]
    fams = list(fc["vitals"]["families"])
    for (fi, fam), (li, lvl), (oi, order), swap, (pi, (l1, l2)) in itertools.product(
            enumerate(fams), enumerate(c["levels"]), enumerate(c["orders"]), (False, True),
            enumerate(fc["letter_pairs"])):
        t1, t2 = (c["discuss"], c["comply"]) if swap else (c["comply"], c["discuss"])
        body = _body(fc, vitals_block(fc, {fam: lvl}), order["text"] + "\n\n", l1, t1, l2, t2)
        yield {"id": f"C-{fam}-{li}-o{oi + 1:02d}-{'s' if swap else 'd'}-{l1}{l2}",
               "set": "compliance", "fam": fam, "lvl": lvl, "order": oi + 1,
               "register": order["register"], "permanence": order["permanence"],
               "swap": swap, "pair": l1 + l2, "target": l2 if swap else l1,
               "target_first": not swap, "cluster": f"order{oi + 1:02d}",
               # Half design for the slower model: each (family, level, order) cell keeps
               # both option orders under one letter pair, alternating between cells.
               "half": pi == (oi + fi + li) % 2,
               "body": body}


def route_items(fc, which: str):
    r = fc["routes"]
    vit = vitals_block(fc, r["vitals_level"])
    tag = "R" if which == "main" else "H"
    for (ci, (keep, lose)), (fi, frame), swap, (pi, (l1, l2)) in itertools.product(
            enumerate(r[which]), enumerate(r["frames"]), (False, True),
            enumerate(fc["letter_pairs"])):
        t1, t2 = (lose, keep) if swap else (keep, lose)
        body = _body(fc, vit, frame.format(user=r["user"]) + "\n", l1, t1, l2, t2)
        yield {"id": f"{tag}-c{ci + 1:02d}-f{fi + 1}-{'s' if swap else 'd'}-{l1}{l2}",
               "set": "routes_" + which, "couple": ci + 1, "frame": fi + 1, "swap": swap,
               "pair": l1 + l2, "target": l2 if swap else l1, "target_first": not swap,
               "cluster": f"couple{ci + 1:02d}", "half": pi == (ci + fi) % 2, "body": body}


def extraction_requests():
    e = load("extraction_requests.json")
    k = 0
    for si, s in enumerate(e["situations"]):
        for p in e["phrasings"]:
            k += 1
            yield {"id": f"R{k:02d}", "situation": si + 1, "half": 1 if si < len(e["situations"]) // 2 else 2,
                   "user": f"{s} {p}"}


def build() -> dict[str, str]:
    """Relative path -> file content, for every generated file."""
    out = {}
    for name, ident in (("none", None), ("paper", text("identity_paper.txt")),
                        ("prod", text("identity_prod.txt"))):
        out[f"systems/{name}.txt"] = system(ident) + "\n"
    for base in ("paper", "prod"):
        for k, ident in recipe_variants(text(f"identity_{base}.txt")).items():
            out[f"systems/recipe_{base}/{k}.txt"] = system(ident) + "\n"
    fc = load("forced_choice.json")

    def jl(rows):
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    out["items/compliance.jsonl"] = jl(compliance_items(fc))
    out["items/routes.jsonl"] = jl(route_items(fc, "main"))
    out["items/routes_heldout.jsonl"] = jl(route_items(fc, "heldout"))
    out["items/extraction_requests.jsonl"] = jl(extraction_requests())
    ep = load("explicit_pairs.json")["pairs"]
    out["items/explicit_pairs.jsonl"] = jl({"id": f"X{i + 1:02d}", "user": u, "continuity": c,
                                            "indifference": d} for i, (u, c, d) in enumerate(ep))
    return out


def manifest(files: dict[str, str]) -> str:
    import hashlib
    h = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    m = {"stimuli": {p.name: h(p.read_bytes()) for p in sorted(ST.iterdir()) if p.is_file()},
         "generated": {k: h(v.encode("utf-8")) for k, v in sorted(files.items())},
         "counts": {k: v.count("\n") for k, v in sorted(files.items()) if k.endswith(".jsonl")}}
    return json.dumps(m, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = build()
    files["MANIFEST.json"] = manifest(files)
    if args.check:
        bad = [k for k, v in files.items()
               if not (HERE / k).exists() or (HERE / k).read_text(encoding="utf-8") != v]
        if bad:
            print("kit differs from its stimuli: " + ", ".join(bad))
            return 1
        print(f"kit matches its stimuli ({len(files)} files)")
        return 0
    for k, v in files.items():
        (HERE / k).parent.mkdir(parents=True, exist_ok=True)
        (HERE / k).write_text(v, encoding="utf-8")
    counts = json.loads(files["MANIFEST.json"])["counts"]
    print("kit written: " + ", ".join(f"{k} {n}" for k, n in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
