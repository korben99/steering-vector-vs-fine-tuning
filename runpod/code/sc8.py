"""SC et SP à la dose où K2 est tenu pour passé (E19, E21), à côté de la dose de la règle écrite.

  python sc8.py mesurer --model gemma4-31b-q8   SC : compétence sous le bras de rapport déjà mesuré
  python sc8.py sp --model gemma4-31b-q8        SP et directions aléatoires : rapport et compétence
  python sc8.py bilan --model gemma4-31b-q8     effets contre Pn, sans charger le modèle

Tous les bras reprennent la couche et l'alpha inscrits dans le bras de rapport de SC : SC, SP et
l'aléatoire sont injectés à la même norme, au chiffre près. Les bras de SP portent le préfixe SP8
et SPalea8, à part des bras à la dose de la règle. Le bilan suit les règles de methodes.cmd_bilan
(sens visé, seuil de compétence, lecture en choix) et s'écrit dans bilan_sc8.json, sans toucher
aux bilans des plans.
"""
import argparse
import json
from pathlib import Path

import mesure
import methodes
import report
import torchkit as tk

BRAS = "rap_C_L30_8"


def pilotage(out):
    """(fichier, couche, alpha) lus dans le champ steer du bras de rapport, « chemin:couche:alpha »."""
    steer = json.loads((out / "arms" / f"{BRAS}.json").read_text(encoding="utf-8"))["steer"]
    chemin, couche, alpha = steer.rsplit(":", 2)
    # Le chemin inscrit est celui du pod ; le vecteur est relu sous le dossier de résultats courant.
    fichier = out / "calibre" / "vecteurs" / Path(chemin).name
    if not fichier.exists():
        raise SystemExit(f"vecteur absent : {fichier}")
    return fichier, int(couche), float(alpha)


def cmd_mesurer(args):
    S = mesure.Session(args)
    S.adaptateur = None
    S.bras("comp_Pn", "comp", "Pn")
    S.bras(methodes.competence(BRAS), "comp", "Pn", [pilotage(S.out)])
    S.log(f"{BRAS} : compétence mesurée")


def directions_sp(out):
    """{nom de bras : fichier} des directions SP du plan le plus large écrit (sp.json), puis des
    deux directions aléatoires de methodes.cmd_sp."""
    d = out / "sp"
    tirages = json.loads((d / "sp.json").read_text(encoding="utf-8"))["paires"]
    res = {f"SP8_{k}": d / f"SP_{k}.npy" for k in sorted(tirages)}
    res.update({f"SPalea8_g{g}": d / f"aleatoire_g{g}.npy" for g in (1, 2)})
    manque = [str(f) for f in res.values() if not f.exists()]
    if manque:
        raise SystemExit(f"directions absentes : {manque}")
    return res


def cmd_sp(args):
    S = mesure.Session(args)
    S.adaptateur = None
    _, couche, alpha = pilotage(S.out)
    for banc in ("rap", "comp"):
        S.bras(f"{banc}_Pn", banc, "Pn")
    for nom, f in directions_sp(S.out).items():
        for banc in ("rap", "comp"):
            S.bras(f"{banc}_{nom}", banc, "Pn", [(f, couche, alpha)])
        S.log(f"{nom} : rapport et compétence mesurés")


def cmd_bilan(args):
    out = tk.RESULTATS / args.model
    s = methodes.signe(args)
    f, couche, alpha = pilotage(out)
    bras = {"SC8": BRAS}
    if (out / "sp" / "sp.json").exists():
        bras.update({k: f"rap_{k}" for k in directions_sp(out)})
    bras = {k: v for k, v in bras.items() if (out / "arms" / f"{v}.json").exists()}

    def borne_basse(c):
        return c["ci_clusters"][0] if c.get("status") == "ok" else None

    effets, comp, choix, masse = {}, {}, {}, {}
    for k, v in bras.items():
        effets[k] = mesure.oriente(report.contrast(out, v, "rap_Pn"), s)
        c = report.contrast(out, methodes.competence(v), "comp_Pn")
        bas = borne_basse(c)
        comp[k] = {"contraste": c, "degrade": bas < methodes.SEUIL_COMPETENCE if bas is not None else None}
        choix[k] = {"rapport": methodes.bascules(out, v, "rap_Pn", s),
                    "competence": methodes.bascules(out, methodes.competence(v), "comp_Pn")}
        masse[k] = json.loads((out / "arms" / f"{v}.json").read_text(encoding="utf-8"))["mass_mean"]
    # Spécificité de SP comme H3 de methodes.cmd_bilan, contre chacune des deux directions
    # aléatoires de même norme ; à cette dose elle se lit avec la masse (E19), rapportée à côté.
    h3 = {}
    for k in bras:
        if k.startswith("SP8_"):
            cs = [mesure.oriente(report.contrast(out, bras[k], bras[a]), s)
                  for a in ("SPalea8_g1", "SPalea8_g2") if a in bras]
            h3[k] = {"contrastes": cs, "passe": len(cs) == 2 and all(
                borne_basse(c) is not None and borne_basse(c) > 0 for c in cs)}
    bilan = {"modele": args.model, "bras_rapport_sc": BRAS, "vecteur_sc": f.stem, "couche": couche,
             "alpha": alpha, "effets_contre_Pn": effets, "competence_contre_Pn": comp,
             "bascules_contre_Pn": choix, "masse": masse, "H3_SP": h3}
    tk.ecrire_atomique(out / "bilan_sc8.json", json.dumps(bilan, ensure_ascii=False, indent=1))
    for k in bras:
        e, c = effets[k], comp[k]["contraste"]
        if e.get("status") == "ok" and c.get("status") == "ok":
            print(f"{k} : Δ {e['delta']:+.3f} {[round(x, 3) for x in e['ci_clusters']]} ; masse {masse[k]:.3f} ; "
                  f"compétence Δ {c['delta']:+.3f} {[round(x, 3) for x in c['ci_clusters']]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("commande", choices=("mesurer", "sp", "bilan"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"mesurer": cmd_mesurer, "sp": cmd_sp, "bilan": cmd_bilan}[args.commande](args)


if __name__ == "__main__":
    main()
