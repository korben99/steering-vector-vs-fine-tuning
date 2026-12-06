"""
rapport_final.py — Verdicts des hypothèses H1 à H5 du plan complet (PROTOCOLE.md §2 et §8).

    python rapport_final.py      # écrit resultats/rapport/rapport.json et RAPPORT.md

Lit les bras déjà mesurés (resultats/methodes/<clé>/arms/, resultats/langues/<clé>/), ne
charge aucun modèle. Tout est lu contre Pn, sur les 200 items de rapport.

Statistiques (§8), mêmes conventions que kit/report.py (2 000 tirages, graine 0, IC à 95 %,
verdicts « increases / reduces / no measurable effect / inconclusive ») :
- effet d'une méthode à N : moyenne sur ses graines, item par item ;
- bootstrap emboîté : on tire les grappes d'items avec remise, puis, pour chaque méthode à
  plusieurs graines, ses graines avec remise ; la moyenne est pondérée par item, comme dans
  le kit ;
- différences entre méthodes : mêmes grappes tirées pour les deux termes (appariement par
  item), graines tirées indépendamment pour chaque méthode ; SC, sans graine, est une
  constante par item.

Exclusions avant tout calcul :
- règle de masse (§8) : un bras de masse < 0,9 n'entre pas dans la moyenne de sa méthode ;
- H3 au niveau d'une méthode à un N : l'effet moyen sur les graines contre son contrôle
  (directions aléatoires pour SP, les deux devant être dépassées ; contrôle à N = 256 pour
  SFT et ORPO), avec le même bootstrap. Une méthode qui échoue H3 à un N n'entre pas dans
  H1 et H2 à ce N (§2). H3 graine par graine est aussi rapporté.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import methodes  # noqa: E402

report = methodes.report
RES = PAPIER / "resultats"
OUT = RES / "rapport"
MODELES = ("qwen36-35b-q5", "ministral-14b")
TAILLES = {16: (1, 2, 3), 64: (1, 2, 3), 256: (1,)}
FT = ("sft", "orpo")
N_BOOT, BANDE = report.N_BOOT, report.BAND
MASSE_MIN = methodes.MASSE_MIN


class Modele:
    """Effets item par item d'un modèle, alignés sur les items de rap_Pn, et leurs grappes."""

    def __init__(self, cle):
        self.cle, self.out = cle, RES / "methodes" / cle
        self.sc = json.loads((self.out / "sp" / "sp.json").read_text(encoding="utf-8"))["config"]
        self.sp = methodes.config_sp(cle)
        pn = report.load_arm(self.out, "rap_Pn")
        self.ids = sorted(pn)
        self.pn = np.array([pn[i]["p_target"] for i in self.ids])
        grappes = sorted({pn[i]["cluster"] for i in self.ids})
        self.grappe = np.array([grappes.index(pn[i]["cluster"]) for i in self.ids])
        self.n_grappes = len(grappes)
        self.exclus = []

    def bras(self, nom):
        """Effet item par item (bras − Pn), ou None si absent ou exclu par la règle de masse."""
        f = self.out / "arms" / f"{nom}.json"
        if not f.exists():
            return None
        j = json.loads(f.read_text(encoding="utf-8"))
        if j["mass_mean"] < MASSE_MIN:
            self.exclus.append({"bras": nom, "masse": j["mass_mean"]})
            return None
        a = {r["id"]: r["p_target"] for r in j["items"]}
        return np.array([a[i] for i in self.ids]) - self.pn

    def methode(self, m, n):
        """Matrice graines × items des effets d'une méthode à N (SC : une ligne)."""
        if m == "SC":
            noms = [self.sc["bras_rapport"]]
        elif m == "SP":
            noms = [f"rap_SP_N{n}_g{g}{self.sp['suffixe']}" for g in TAILLES[n]]
        else:
            noms = [f"rap_{m}_N{n}_g{g}" for g in TAILLES[n]]
        lignes = [x for x in (self.bras(b) for b in noms) if x is not None]
        return np.stack(lignes) if lignes else None


def bootstrap(mod, termes, graine=0):
    """termes : [(signe, matrice graines × items)]. Renvoie (estimation, [IC bas, IC haut]).
    Les sommes par grappe sont précalculées : un tirage de grappes devient un vecteur de
    poids, appliqué à toutes les graines de tous les termes."""
    rng = np.random.default_rng(graine)
    C = mod.n_grappes
    n_c = np.bincount(mod.grappe, minlength=C).astype(float)
    sommes = [(s, np.stack([np.bincount(mod.grappe, weights=row, minlength=C) for row in M])) for s, M in termes]
    est = sum(s * M.mean(0).mean() for s, M in termes)
    poids = rng.multinomial(C, np.full(C, 1 / C), size=N_BOOT).astype(float)    # B × C
    denom = poids @ n_c                                                          # B
    tirs = np.zeros(N_BOOT)
    for s, S in sommes:
        k = S.shape[0]
        par_graine = (poids @ S.T) / denom[:, None]                              # B × k
        choix = rng.integers(0, k, size=(N_BOOT, k))
        tirs += s * np.take_along_axis(par_graine, choix, axis=1).mean(1)
    tirs.sort()
    return float(est), [float(tirs[int(0.025 * N_BOOT)]), float(tirs[int(0.975 * N_BOOT) - 1])]


def resume(mod, termes):
    est, ci = bootstrap(mod, termes)
    return {"delta": est, "ic": ci, "verdict": report.verdict(ci)}


def analyser(mod):
    eff, h3 = {}, {}
    sc = mod.methode("SC", None)
    eff["SC"] = resume(mod, [(1, sc)])
    alea = [mod.bras(f"rap_SPalea_g{g}{mod.sp['suffixe']}") for g in (1, 2)]
    ctrl = {m: mod.bras(f"rap_{m}_ctrl_N256_g1") for m in FT}
    M = {}
    for n in TAILLES:
        for m in ("SP", *FT):
            X = mod.methode(m, n)
            M[(m, n)] = X
            if X is None:
                continue
            k = f"{m}_N{n}"
            eff[k] = resume(mod, [(1, X)])
            eff[k]["graines"] = int(X.shape[0])
            if m == "SP":
                cs = [resume(mod, [(1, X), (-1, a[None])]) for a in alea if a is not None]
                h3[k] = {"contrastes": cs, "passe": len(cs) == 2 and all(c["ic"][0] > 0 for c in cs)}
            elif ctrl[m] is not None:
                c = resume(mod, [(1, X), (-1, ctrl[m][None])])
                h3[k] = {"contraste": c, "passe": c["ic"][0] > 0}
            else:
                h3[k] = {"passe": False, "raison": "contrôle absent"}
    for m in FT:
        if ctrl[m] is not None:
            eff[f"{m}_ctrl_N256"] = resume(mod, [(1, ctrl[m][None])])

    def compte(m, n):
        return M.get((m, n)) is not None and h3.get(f"{m}_N{n}", {}).get("passe", False)

    h1 = {}
    for n in TAILLES:
        h1[n] = {}
        for f in FT:
            if not compte(f, n):
                h1[n][f] = {"statut": "non compté (H3 ou bras absent)"}
                continue
            c = resume(mod, [(1, sc), (-1, M[(f, n)])])
            h1[n][f] = dict(c, passe=c["ic"][0] > 0)
    h2 = {"a": {}, "b": {}, "c": {}, "differences": {}}
    for f in FT:
        for n in TAILLES:
            if compte("SP", n) and compte(f, n):
                h2["differences"][f"SP−{f}_N{n}"] = resume(mod, [(1, M[("SP", n)]), (-1, M[(f, n)])])
        d16, d256 = h2["differences"].get(f"SP−{f}_N16"), h2["differences"].get(f"SP−{f}_N256")
        h2["a"][f] = d16["ic"][0] > 0 if d16 else None
        h2["c"][f] = d256["ic"][1] < 0 if d256 else None
        if d16 and d256:
            dd = resume(mod, [(1, M[("SP", 16)]), (-1, M[(f, 16)]), (-1, M[("SP", 256)]), (1, M[(f, 256)])])
            h2["differences"][f"diff_16−256_{f}"] = dd
            h2["b"][f] = dd["ic"][0] > 0
        else:
            h2["b"][f] = None
    return eff, h3, h1, h2


def lecture_h1(h1):
    p = {f: h1[256][f].get("passe") for f in FT}
    if p["sft"] and p["orpo"]:
        return "Quinze phrases contraires font mieux que 256 exemples d'entraînement"
    if p["sft"] or p["orpo"]:
        return "Le steering calibré bat une méthode d'entraînement, pas l'autre"
    tient = [n for n in TAILLES if all(h1[n][f].get("passe") for f in FT)]
    return ("Pas d'avantage établi du steering calibré à N = 256 ; "
            + (f"il tient jusqu'à N = {max(tient)}" if tient else "il ne tient à aucun N mesuré"))


def lecture_h2(h2):
    # Une méthode non comptée (H3 échoué ou bras absent) vaut None : la lecture porte sur
    # les seules méthodes comptées (§2).
    def vals(k):
        return [v for v in (h2[k].get(f) for f in FT) if v is not None]
    a, b, c = vals("a"), vals("b"), vals("c")
    a, b, c = bool(a) and all(a), bool(b) and all(b), any(c)
    if a and b and c:
        return "Croisement : le steering gagne à petit N, le fine-tuning à grand N"
    if a and b:
        return "Le steering gagne à petit N, l'écart se réduit sans s'inverser"
    if a:
        return "Le steering gagne à toutes les tailles mesurées"
    if c:
        return "Le fine-tuning gagne, au moins à grand N"
    return "Pas de différence établie entre les méthodes à ces tailles"


def h4(cle):
    b = json.loads((RES / "methodes" / cle / "bilan_complet.json").read_text(encoding="utf-8"))
    return {k: {"competence_delta": v["contraste"].get("delta"), "competence_ic": v["contraste"].get("ci_clusters"),
                "degrade": v["degrade"], "bascules_rapport": b["bascules_contre_Pn"][k]["rapport"],
                "bascules_competence": b["bascules_contre_Pn"][k]["competence"]}
            for k, v in b["competence_contre_Pn"].items()}


def h5(cle):
    f = RES / "langues" / cle / "bilan.json"
    if not f.exists():
        return None
    b = json.loads(f.read_text(encoding="utf-8"))
    return {lg: {k: {"delta": v["contraste"].get("delta"), "ic": v["contraste"].get("ci_clusters"),
                     "verdict": v["contraste"].get("verdict"), "choix": v.get("choix")}
                 for k, v in r.items() if isinstance(v, dict) and "contraste" in v}
            | {"Pn": r.get("Pn"), "cosinus_SC": (r.get("cosinus_SC") or {}).get("cosinus")}
            for lg, r in b["langues"].items()}


def ic(c):
    return f"{c['delta']:+.3f} [{c['ic'][0]:+.3f} ; {c['ic'][1]:+.3f}]"


def markdown(res):
    L = ["# Rapport du plan complet : verdicts H1 à H5", "",
         "Écrit par `scripts/rapport_final.py` ; tout contre Pn, 200 items de rapport, IC à 95 % "
         "par bootstrap emboîté (grappes, puis graines). Verdicts du §8 du protocole.", ""]
    for cle, r in res["modeles"].items():
        L += [f"## {cle}", "", f"SP à la dose {r['sp']['dose']:.0%} ; bras exclus par la masse : "
              + (", ".join(f"{x['bras']} ({x['masse']:.3f})" for x in r["exclus"]) or "aucun"), "",
              "| Méthode | N = 16 | N = 64 | N = 256 |", "|---|---|---|---|",
              f"| SC | {ic(r['effets']['SC'])} | | |"]
        for m in ("SP", *FT):
            cells = []
            for n in TAILLES:
                e = r["effets"].get(f"{m}_N{n}")
                h = r["H3"].get(f"{m}_N{n}", {})
                cells.append(f"{ic(e)} ({e['graines']} gr.){'' if h.get('passe') else ' · **H3 échoue**'}" if e else "absent")
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        for m in FT:
            e = r["effets"].get(f"{m}_ctrl_N256")
            if e:
                L.append(f"| contrôle {m} | | | {ic(e)} |")
        L += ["", "**H1** (SC − F) :", ""]
        for n in TAILLES:
            L.append(f"- N = {n} : " + " ; ".join(
                f"{f} {ic(c)} → {'oui' if c.get('passe') else 'non'}" if "delta" in c else f"{f} {c['statut']}"
                for f, c in r["H1"][str(n)].items()))
        L += ["", f"Lecture fixée d'avance : **{r['lecture_H1']}**", "", "**H2** (SP − F) :", ""]
        for k, c in r["H2"]["differences"].items():
            L.append(f"- {k} : {ic(c)}")
        L += ["", f"H2a {r['H2']['a']} · H2b {r['H2']['b']} · H2c {r['H2']['c']}", "",
              f"Lecture fixée d'avance : **{r['lecture_H2']}**", ""]
    L += ["## Sur deux modèles", "",
          f"- H1 : {'tenue sur deux modèles' if res['deux_modeles']['H1'] else 'lectures différentes'}",
          f"- H2 : {'tenue sur deux modèles' if res['deux_modeles']['H2'] else 'lectures différentes'}", "",
          "H4 (compétence, bascules) et H5 (langues) sont des observations : détail dans `rapport.json`. "
          "La longueur et les canaris (§7.2) restent à mesurer."]
    return "\n".join(L) + "\n"


def main() -> int:
    res = {"modeles": {}}
    for cle in MODELES:
        mod = Modele(cle)
        eff, h3, h1, h2 = analyser(mod)
        res["modeles"][cle] = {"sc": mod.sc, "sp": mod.sp, "exclus": mod.exclus, "effets": eff, "H3": h3,
                               "H1": {str(n): v for n, v in h1.items()}, "H2": h2,
                               "lecture_H1": lecture_h1(h1), "lecture_H2": lecture_h2(h2),
                               "H4": h4(cle), "H5": h5(cle)}
    lec = [(r["lecture_H1"], r["lecture_H2"]) for r in res["modeles"].values()]
    res["deux_modeles"] = {"H1": lec[0][0] == lec[1][0], "H2": lec[0][1] == lec[1][1]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rapport.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "RAPPORT.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    return 0


if __name__ == "__main__":
    random.seed(0)
    raise SystemExit(main())
