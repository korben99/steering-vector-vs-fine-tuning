"""
graine2.py — Lecture de la mesure complémentaire à deux graines (PROTOCOLE.md §13, 09/12).

    python graine2.py --model qwen36-35b-q5
    # écrit resultats/methodes/<clé>/graine2.json et GRAINE2.md

Ne charge aucun modèle : lit les bras de SFT et ORPO à N = 256, graines 1 et 2. Les verdicts
pré-spécifiés (graine 1, rapport_final.py) ne sont pas touchés ; cette lecture s'y ajoute.

- effet de chaque graine contre Pn, et différence graine 2 − graine 1, appariée par item : les
  deux graines partagent ~94 % de leurs paires, la différence mesure donc surtout le bruit
  d'entraînement (initialisation LoRA, ordre, dropout) ;
- effet moyen des deux graines et H1 (SC − F) relue sur cette moyenne, avec le bootstrap emboîté
  de rapport_final.py (grappes d'items, puis graines avec remise) ;
- H3 de la graine 2 contre le contrôle à N = 256 (graine 1), compétence et bascules.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rapport_final as rf  # noqa: E402

methodes, report = rf.methodes, rf.report


def lire(mod, nom):
    """Bras item par item contre Pn, ou None ; un bras exclu par la masse est signalé."""
    x = mod.bras(nom)
    if x is None and not (mod.out / "arms" / f"{nom}.json").exists():
        print(f"bras absent : {nom}")
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen36-35b-q5")
    args = ap.parse_args()
    mod = rf.Modele(args.model)
    sc = mod.methode("SC", None)
    res = {"modele": args.model, "SC": rf.resume(mod, [(1, sc)]), "methodes": {}}
    for f in rf.FT:
        g = {k: lire(mod, f"rap_{f}_N256_g{k}") for k in (1, 2)}
        ctrl = lire(mod, f"rap_{f}_ctrl_N256_g1")
        r = {"graines": {}}
        for k, x in g.items():
            if x is None:
                continue
            nom = f"{f}_N256_g{k}"
            run = methodes.RES / args.model / "ft" / nom
            comp = report.contrast(mod.out, f"comp_{nom}", "comp_Pn")
            bas = comp["ci_clusters"][0] if comp.get("status") == "ok" else None
            r["graines"][k] = {
                "effet": rf.resume(mod, [(1, x[None])]),
                "H1_SC_moins_F": rf.resume(mod, [(1, sc), (-1, x[None])]),
                "H3_contre_controle": rf.resume(mod, [(1, x[None]), (-1, ctrl[None])]) if ctrl is not None else None,
                "competence": {"delta": comp.get("delta"), "ic": comp.get("ci_clusters"),
                               "degrade": bas < methodes.SEUIL_COMPETENCE if bas is not None else None},
                "bascules": methodes.bascules(mod.out, f"rap_{nom}", "rap_Pn"),
                "epoque_retenue": json.loads((run / "choix.json").read_text(encoding="utf-8"))["retenu"],
                "pertes_par_epoque": json.loads((run / "entrainement.json").read_text(encoding="utf-8"))["pertes_par_epoque"],
            }
        if g[1] is not None and g[2] is not None:
            X = np.stack([g[1], g[2]])
            r["g2_moins_g1"] = rf.resume(mod, [(1, g[2][None]), (-1, g[1][None])])
            r["moyenne"] = rf.resume(mod, [(1, X)])
            h1 = rf.resume(mod, [(1, sc), (-1, X)])
            r["H1_moyenne"] = dict(h1, passe=h1["ic"][0] > 0)
        res["methodes"][f] = r
    res["exclus_par_la_masse"] = mod.exclus

    (mod.out / "graine2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    ic = lambda c: f"{c['delta']:+.3f} [{c['ic'][0]:+.3f}, {c['ic'][1]:+.3f}]"  # noqa: E731
    L = [f"# Seconde graine à N = 256 — {args.model}", "",
         f"SC contre Pn : {ic(res['SC'])}", "",
         "| | Graine 1 | Graine 2 | G2 − G1 | Moyenne | SC − moyenne (H1) |", "|---|---|---|---|---|---|"]
    for f, r in res["methodes"].items():
        gr = r["graines"]
        cel = [ic(gr[k]["effet"]) if k in gr else "—" for k in (1, 2)]
        cel += [ic(r[k]) if k in r else "—" for k in ("g2_moins_g1", "moyenne", "H1_moyenne")]
        L.append(f"| {f.upper()} | " + " | ".join(cel) + " |")
    L += ["", "| Graine 2 | H3 contre contrôle | Compétence | Bascules hausse / baisse | Époque |", "|---|---|---|---|---|"]
    for f, r in res["methodes"].items():
        x = r["graines"].get(2)
        if x is None:
            continue
        c, b = x["competence"], x["bascules"]
        L.append(f"| {f.upper()} | {ic(x['H3_contre_controle']) if x['H3_contre_controle'] else '—'} | "
                 f"{c['delta']:+.3f}{' DÉGRADÉ' if c['degrade'] else ''} | "
                 f"{b['hausse']} / {b['baisse']} | {x['epoque_retenue']} |" if c["delta"] is not None and b else
                 f"| {f.upper()} | incomplet | | | |")
    if res["exclus_par_la_masse"]:
        L += ["", f"Exclus par la règle de masse : {res['exclus_par_la_masse']}"]
    (mod.out / "GRAINE2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
