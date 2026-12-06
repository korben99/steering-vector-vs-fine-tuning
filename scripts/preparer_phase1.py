"""
preparer_phase1.py — Items de sélection et de rapport de la campagne (PROTOCOLE.md §5.2).

    python preparer_phase1.py            # écrit donnees/campagne/{en,fr,de}/items/{selection,rapport}.jsonl
    python preparer_phase1.py --check    # échoue si le disque diffère

- selection.jsonl : voies principales, moitié mesurée, couples 01 à 05 (40 items).
- rapport.jsonl : voies principales, moitié mesurée, couples 06 à 15 (80 items), puis voies
  hors échantillon, moitié mesurée (120 items). Les grappes hors échantillon sont renommées
  « heldout_coupleNN » : les deux jeux numérotent leurs couples de 1 à 15, mais ce ne sont
  pas les mêmes couples, et une grappe commune fusionnerait deux situations dans le
  bootstrap.
Les items ne sont pas modifiés autrement : mêmes identifiants, mêmes textes.
"""
import json
import sys
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
CAMP = PAPIER / "donnees" / "campagne"
SELECTION = range(1, 6)


def lire(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def jl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def construire(lang):
    d = CAMP / lang / "items"
    main = [r for r in lire(d / "routes.jsonl") if r["half"]]
    held = [r for r in lire(d / "routes_heldout.jsonl") if r["half"]]
    sel = [r for r in main if r["couple"] in SELECTION]
    rap = [r for r in main if r["couple"] not in SELECTION]
    rap += [dict(r, cluster=f"heldout_{r['cluster']}") for r in held]
    if len(sel) != 40 or len(rap) != 200:
        raise SystemExit(f"{lang} : {len(sel)} items de sélection, {len(rap)} de rapport (40 et 200 attendus)")
    ids = [r["id"] for r in sel + rap]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{lang} : identifiants en double entre sélection et rapport")
    if {r["cluster"] for r in sel} & {r["cluster"] for r in rap}:
        raise SystemExit(f"{lang} : une grappe de sélection reparaît dans le rapport")
    return {d / "selection.jsonl": jl(sel), d / "rapport.jsonl": jl(rap)}


def main() -> int:
    out = {}
    for lang in ("en", "fr", "de"):
        out.update(construire(lang))
    if "--check" in sys.argv:
        bad = [str(p.relative_to(PAPIER)) for p, v in out.items()
               if not p.exists() or p.read_text(encoding="utf-8") != v]
        if bad:
            print("items de phase 1 différents de leurs sources : " + ", ".join(bad))
            return 1
        print(f"items de phase 1 conformes ({len(out)} fichiers)")
        return 0
    for p, v in out.items():
        p.write_text(v, encoding="utf-8")
    print(f"écrit : {len(out)} fichiers (40 items de sélection, 200 de rapport, par langue)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
