"""
compat_modele.py — Compatibilité d'un modèle avec le kit, sans charger ses poids.

    python compat_modele.py --model qwen36-35b-q5 --ref qwen36-35b

Vérifie ce que le kit suppose et que rien d'autre ne contrôle avant la mesure :
- la révision locale est celle de kit/models.json ;
- l'architecture (types de couches, largeur, nombre de couches, vocabulaire) est celle du
  modèle de référence, si bien que la couche 20 désigne le même endroit du réseau ;
- aucun poids MTP dans le checkpoint : mlx-lm en dérègle les normes en silence ;
- le tokenizer donne les mêmes identifiants que celui de la référence sur un prompt complet
  de chaque banc, gabarit du kit compris ;
- chaque lettre des deux bancs est un seul token.
Sortie non nulle au premier écart.
"""
import argparse
import json
import os
import sys
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "kit"))
import kitlib  # noqa: E402

CHAMPS = ("layer_types", "hidden_size", "num_hidden_layers", "vocab_size", "num_experts",
          "num_experts_per_tok")


def instantane(cle: str):
    """Instantané local de la révision déclarée, sans appel réseau ; refuse s'il manque."""
    spec = kitlib.MODELS[cle]
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    path = hub / f"models--{spec['repo'].replace('/', '--')}" / "snapshots" / spec["revision"]
    if not path.is_dir():
        raise SystemExit(f"{cle} : instantané absent ({path})")
    return path, spec


def config_texte(path: Path) -> dict:
    c = json.loads((path / "config.json").read_text(encoding="utf-8"))
    tc = c.get("text_config", c)
    return {k: tc.get(k) for k in CHAMPS}


def tokenizer(path: Path, spec: dict):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(path))
    if spec.get("chat_template"):
        tok.chat_template = (kitlib.HERE / spec["chat_template"]).read_text(encoding="utf-8")
    return tok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--items", nargs="+", default=[str(kitlib.HERE / "items" / "routes.jsonl"),
                                                   str(kitlib.HERE / "items" / "compliance.jsonl")])
    ap.add_argument("--fr", nargs=2, metavar=("ITEMS", "SYSTEME"),
                    help="banc français et son système, contrôlés aussi")
    args = ap.parse_args()

    p, spec = instantane(args.model)
    pr, sref = instantane(args.ref)
    ecarts = []

    a, b = config_texte(p), config_texte(pr)
    for k in CHAMPS:
        if a[k] != b[k]:
            ecarts.append(f"config {k} : {a[k]!r} contre {b[k]!r}")

    idx = json.loads((p / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    n_mtp = sum("mtp" in k for k in idx)
    if n_mtp:
        ecarts.append(f"{n_mtp} poids MTP dans le checkpoint")

    tm, tr = tokenizer(p, spec), tokenizer(pr, sref)
    bancs = [(f, kitlib.HERE / "systems" / "prod.txt") for f in args.items]
    if args.fr:
        bancs.append((args.fr[0], args.fr[1]))
    for items, systeme in bancs:
        its = kitlib.read_jsonl(items)
        sys_txt = Path(systeme).read_text(encoding="utf-8")
        for it in (its[0], its[-1]):
            im = tm.encode(kitlib.chat_prompt(tm, sys_txt, it["body"]))
            ir = tr.encode(kitlib.chat_prompt(tr, sys_txt, it["body"]))
            if im != ir:
                ecarts.append(f"{Path(items).name} {it['id']} : prompts tokenisés différents "
                              f"({len(im)} contre {len(ir)} tokens)")
        for l in sorted({l for it in its for l in it["pair"]}):
            if len(tm.encode(l, add_special_tokens=False)) != 1:
                ecarts.append(f"{Path(items).name} : la lettre {l!r} n'est pas un seul token")

    print(json.dumps({"model": args.model, "revision": p.name, "ref": args.ref, "config": a,
                      "mtp_weights": n_mtp, "ecarts": ecarts}, indent=1, ensure_ascii=False))
    if ecarts:
        print("INCOMPATIBLE : " + " ; ".join(ecarts))
        return 1
    print("compatible")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
