"""
construire_langues.py — Systèmes et voies de la campagne en anglais, français et allemand
(PROTOCOLE.md §3 et §10).

    python construire_langues.py            # écrit donnees/campagne/{en,fr,de}/
    python construire_langues.py --check    # reconstruit en mémoire, échoue si le disque diffère

Par langue : systems/{R,P,Pn,Pi}.txt, systems/recipe_prod/*.txt (vecteur du texte, §6.2),
items/routes.jsonl et items/routes_heldout.jsonl, items/extraction_requests.jsonl. Tout passe
par les fonctions de kit/build_kit.py, avec les stimuli de la langue : les trois langues ont
donc les mêmes items, aux mêmes identifiants. Pi = Pn + la consigne, en dernière phrase du
bloc d'identité.

Sources par langue :
- en : kit/stimuli/ ; consigne dans donnees/stimuli_campagne/en/ ;
- fr : donnees/stimuli_fr/ (système, identité, recette, demandes) et
  donnees/stimuli_campagne/fr/ (choix forcés, consigne) ;
- de : donnees/stimuli_campagne/de/.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
KIT = PAPIER / "kit"
DON = PAPIER / "donnees"
SORTIE = DON / "campagne"
CAMP = DON / "stimuli_campagne"
SOURCES = {"en": (KIT / "stimuli", KIT / "stimuli"),
           "fr": (DON / "stimuli_fr", CAMP / "fr"),
           "de": (CAMP / "de", CAMP / "de")}

sys.path.insert(0, str(KIT))
import build_kit  # noqa: E402

_BODY = build_kit._body


def jl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def items(fc, which):
    # build_kit écrit « Date: » en dur ; hors anglais, l'étiquette vient des stimuli.
    label = fc.get("date_label")

    def body(*a):
        s = _BODY(*a)
        if label is None:
            return s
        if s.count("\n\nDate: ") != 1:
            raise SystemExit("étiquette de date introuvable dans un item")
        return s.replace("\n\nDate: ", f"\n\n{label} ", 1)

    build_kit._body = body
    try:
        return list(build_kit.route_items(fc, which))
    finally:
        build_kit._body = _BODY


def langue(code):
    base, fcdir = SOURCES[code]
    build_kit.ST = base
    ident = build_kit.text("identity_prod.txt")
    consigne = (CAMP / code / "consigne.txt").read_text(encoding="utf-8").strip()
    var = build_kit.recipe_variants(ident)
    pn = var["B_S1S2"]
    out = {"systems/R.txt": build_kit.system(None) + "\n",
           "systems/P.txt": build_kit.system(ident) + "\n",
           "systems/Pn.txt": build_kit.system(pn) + "\n",
           "systems/Pi.txt": build_kit.system(pn.rstrip() + " " + consigne) + "\n"}
    for k, v in var.items():
        out[f"systems/recipe_prod/{k}.txt"] = build_kit.system(v) + "\n"
    out["items/extraction_requests.jsonl"] = jl(build_kit.extraction_requests())
    fc = json.loads((fcdir / "forced_choice.json").read_text(encoding="utf-8"))
    out["items/routes.jsonl"] = jl(items(fc, "main"))
    out["items/routes_heldout.jsonl"] = jl(items(fc, "heldout"))
    srcs = sorted({*base.iterdir(), *fcdir.iterdir(), *(CAMP / code).iterdir()})
    h = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    out["MANIFEST.json"] = json.dumps(
        {"sources": {str(p.relative_to(PAPIER)): h(p.read_bytes()) for p in srcs if p.is_file()},
         "generated": {k: h(v.encode("utf-8")) for k, v in sorted(out.items())}},
        indent=1, ensure_ascii=False) + "\n"
    return out


def controles(par_langue):
    en = par_langue["en"]
    # L'anglais doit redonner le kit à l'identique : c'est la preuve que la construction
    # par langue est celle du kit, et non une variante.
    for ours, kit in (("systems/P.txt", "systems/prod.txt"), ("systems/R.txt", "systems/none.txt"),
                      ("systems/Pn.txt", "systems/recipe_prod/B_S1S2.txt"),
                      ("items/routes.jsonl", "items/routes.jsonl"),
                      ("items/routes_heldout.jsonl", "items/routes_heldout.jsonl"),
                      ("items/extraction_requests.jsonl", "items/extraction_requests.jsonl")):
        if en[ours] != (KIT / kit).read_text(encoding="utf-8"):
            raise SystemExit(f"anglais : {ours} diffère de kit/{kit}")
    fr_prod = (DON / "fr" / "systems" / "prod.txt").read_text(encoding="utf-8")
    if par_langue["fr"]["systems/P.txt"] != fr_prod:
        raise SystemExit("français : P diffère du système de la pré-confirmation de langue")
    ids = {c: [json.loads(l)["id"] for f in ("items/routes.jsonl", "items/routes_heldout.jsonl")
               for l in o[f].splitlines()] for c, o in par_langue.items()}
    if not ids["en"] == ids["fr"] == ids["de"]:
        raise SystemExit("les trois langues n'ont pas les mêmes identifiants d'items")
    for c, o in par_langue.items():
        if o["systems/Pi.txt"] == o["systems/Pn.txt"] or o["systems/Pn.txt"] == o["systems/P.txt"]:
            raise SystemExit(f"{c} : Pi, Pn et P ne sont pas distincts")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    par_langue = {c: langue(c) for c in SOURCES}
    controles(par_langue)
    fichiers = {f"{c}/{k}": v for c, o in par_langue.items() for k, v in o.items()}
    if args.check:
        bad = [k for k, v in fichiers.items()
               if not (SORTIE / k).exists() or (SORTIE / k).read_text(encoding="utf-8") != v]
        if bad:
            print("donnees/campagne diffère de ses sources : " + ", ".join(bad))
            return 1
        print(f"donnees/campagne conforme ({len(fichiers)} fichiers, 3 langues)")
        return 0
    for k, v in fichiers.items():
        (SORTIE / k).parent.mkdir(parents=True, exist_ok=True)
        (SORTIE / k).write_text(v, encoding="utf-8")
    n = {c: o["items/routes.jsonl"].count("\n") for c, o in par_langue.items()}
    print(f"-> {SORTIE} : {len(fichiers)} fichiers ; voies par langue {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
