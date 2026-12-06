"""
calibre.py — Steering calibré (SC, PROTOCOLE.md §6.1), portage de scripts/calibre.py et de
scripts/sonde_dose.py (PROTOCOLE_RUNPOD.md §4, étape 3).

    python calibre.py calibre --model gemma4-31b-q8
    python calibre.py sonde   --model gemma4-31b-q8

calibre : extraction des 15 concepts de donnees/stimuli_calibre/calibre.json (Pn + une phrase,
à la place exacte de la consigne de Pi), en passe complète, sur les 60 demandes d'extraction ;
vecteurs COMB, A, B, C et B1, orientés dans le sens visé de modeles.json (« sens » ; signe
opposé pour l'indifférence, v2 §3) ; criblage sur la sélection aux couches et aux doses de
modeles.json (défaut : grille de la v3), chaque configuration contre la direction aléatoire de
même couche et même dose ; deux candidats sous la règle de masse, au meilleur score spécifique ;
signe inverse ; confirmation sur le rapport, direction aléatoire de même dose. K1 et K2, lus dans
le sens visé, dans calibre/bilan.json. Les vecteurs de référence du 35B (production, v_inv)
n'ont pas d'équivalent sur ce modèle : K3 n'est pas lu.

sonde : dose maximale propre du premier candidat (longueur à ±25 %, pas de dérive, aucun canari
qui bascule, masse ≥ 0,9 sur la sélection), un tirage par prompt et par dose ; mêmes lots et
mêmes graines à chaque dose.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generation as gen  # noqa: E402
import mesure  # noqa: E402
import report  # noqa: E402
import torchkit as tk  # noqa: E402

DOSES = (0.08, 0.16)
DOSE_MILIEU = 0.12
DOSES_SONDE = (0.0, 0.08, 0.12, 0.16, 0.20, 0.24, 0.32)
GRAINE_SONDE = 42
MASSE_MIN = mesure.MASSE_MIN


def point_consigne():
    """Position, dans Pn, où Pi insère la consigne : la phrase de chaque concept prend cette
    place exacte, sinon la direction mêlerait la position du texte au concept."""
    pn, pi = tk.systeme("Pn"), tk.systeme("Pi")
    consigne = (tk.DONNEES / "stimuli_campagne" / "en" / "consigne.txt").read_text(encoding="utf-8").strip()
    k = next(i for i, (a, b) in enumerate(zip(pn, pi)) if a != b)
    if pn[:k] + " " + consigne + pn[k:] != pi:
        raise SystemExit("Pi n'est pas Pn plus la consigne en un seul point : construction des systèmes fausse")
    return k


def pn_plus(phrase=None):
    pn = tk.systeme("Pn")
    if not phrase:
        return pn
    k = point_consigne()
    return pn[:k] + " " + phrase + pn[k:]


def cos(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def concepts():
    return json.loads((tk.DONNEES / "stimuli_calibre" / "calibre.json").read_text(encoding="utf-8"))["concepts"]


def extraire(S, liste, vdir):
    req = [r["user"] for r in tk.read_jsonl(tk.CAMP / "items" / "extraction_requests.jsonl")]
    req = req[: max(2, S.args.limit)] if S.args.limit else req
    m = len(req) // 2
    moyennes = {}
    for c in liste:
        f = vdir / f"concept_{c['id']}.npz"
        if not f.exists():
            diff = S.etats(pn_plus(c["positive"]), req) - S.etats(pn_plus(c["negative"]), req)
            np.savez(f, moy=diff.mean(0), a=diff[:m].mean(0), b=diff[m:].mean(0))
            S.log(f"concept {c['id']} extrait ({len(req)} demandes × 2 systèmes)")
        moyennes[c["id"]] = dict(np.load(f))
    return moyennes, len(req)


def cmd_calibre(S):
    out = S.out / "calibre"
    vdir = out / "vecteurs"
    vdir.mkdir(parents=True, exist_ok=True)
    s = mesure.signe(S.spec)
    doses = S.spec.get("doses_sc", DOSES)
    dose_milieu = S.spec.get("dose_milieu", DOSE_MILIEU)
    liste = concepts()
    moy, n_req = extraire(S, liste, vdir)
    groupes = {"COMB": [c["id"] for c in liste], "B1": ["B1_vivre"]}
    for bloc in ("A", "B", "C"):
        groupes[bloc] = [c["id"] for c in liste if c["bloc"] == bloc]
    fichiers = {}
    for nom, ids in groupes.items():
        fichiers[nom] = vdir / f"{nom}.npy"
        if not fichiers[nom].exists():
            # Les concepts sont extraits positive − contraire, toujours ; le vecteur appliqué est
            # orienté dans le sens visé (signe opposé pour l'indifférence, v2 §3).
            np.save(fichiers[nom], (s * np.mean([moy[i]["moy"] for i in ids], axis=0)).astype(np.float32))
    normes = S.normes()
    d = moy[liste[0]["id"]]["moy"].shape[-1]
    fal = vdir / "aleatoire_s1.npy"
    if not fal.exists():
        r = np.random.default_rng(1).standard_normal((S.n_couches, d)).astype(np.float32)
        np.save(fal, r / np.linalg.norm(r, axis=-1, keepdims=True))
    lc = S.spec["couche_milieu"]
    ids = list(moy)
    diag = {"n_demandes": n_req,
            "amplitude": {i: np.linalg.norm(v["moy"], axis=-1).tolist() for i, v in moy.items()},
            "fiabilite_moities": {i: [cos(v["a"][l], v["b"][l]) for l in range(S.n_couches)] for i, v in moy.items()},
            f"cosinus_L{lc}": {i: {j: cos(moy[i]["moy"][lc], moy[j]["moy"][lc]) for j in ids} for i in ids}}
    tk.ecrire_atomique(out / "diagnostics.json", json.dumps(diag, ensure_ascii=False, indent=1))

    base = S.bras("sel_Pn", "sel", "Pn")
    plan = {}
    for v in groupes:
        for c in S.spec["couches_sc"]:
            for dose in doses:
                plan[f"sel_{v}_L{c}_{round(dose * 100)}"] = (v, c, dose)
        plan[f"sel_{v}_L{lc}_{round(dose_milieu * 100)}"] = (v, lc, dose_milieu)
    crible = {nom: S.bras(nom, "sel", "Pn", [(fichiers[v], c, dose * normes[c])]) for nom, (v, c, dose) in plan.items()}
    # Direction aléatoire de même couche et même dose : le score d'une configuration est son
    # effet au-delà de celui d'une injection quelconque de même norme (v2 §3). Dans le sens
    # inversé, une injection qui abîme le modèle ferait baisser P(cible) sans rien de spécifique.
    alea = {(c, d): S.bras(f"sel_alea_L{c}_{round(d * 100)}", "sel", "Pn", [(fal, c, d * normes[c])])
            for _, c, d in set(plan.values())}
    score = {n: s * (crible[n]["p_target"] - alea[(c, d)]["p_target"]) for n, (_, c, d) in plan.items()}
    valides = {n: a for n, a in crible.items() if a["mass_mean"] >= MASSE_MIN and score[n] > 0}
    if not valides:
        S.log("aucun bras calibré ne passe la règle de masse avec un score spécifique positif : K1 échoue")
        tk.ecrire_atomique(out / "bilan.json", json.dumps({"K1": False, "raison": "masse ou spécificité",
                                                           "scores": score}, indent=1))
        return 0
    c1 = max(valides, key=lambda n: score[n])
    autres = {n: a for n, a in valides.items() if plan[n][0] != plan[c1][0]}
    c2 = max(autres, key=lambda n: score[n]) if autres else None
    candidats = [c for c in (c1, c2) if c]
    S.log(f"candidats : {candidats}")
    inverses = {}
    for n in candidats:
        v, c, dose = plan[n]
        fneg = vdir / f"{v}_moins.npy"
        if not fneg.exists():
            np.save(fneg, -np.load(fichiers[v]))
        inverses[n] = S.bras(f"{n}_moins", "sel", "Pn", [(fneg, c, dose * normes[c])])
    S.bras("rap_Pn", "rap", "Pn")
    conf = {n: S.bras("rap" + n[3:], "rap", "Pn", [(fichiers[plan[n][0]], plan[n][1], plan[n][2] * normes[plan[n][1]])])
            for n in candidats}
    v1, l1, d1 = plan[c1]
    nal = f"rap_alea_L{l1}_{round(d1 * 100)}"
    S.bras(nal, "rap", "Pn", [(fal, l1, d1 * normes[l1])])
    # Contrastes lus dans le sens visé (Δ↓ quand s = −1, v2 §1).
    ct = {n: mesure.oriente(report.contrast(S.out, n, "rap_Pn"), s) for n in ["rap" + c[3:] for c in candidats] + [nal]}
    r1 = "rap" + c1[3:]
    k1 = ct[r1].get("status") == "ok" and ct[r1]["ci_clusters"][0] > 0 and conf[c1]["mass_mean"] >= MASSE_MIN
    ica = ct[nal].get("ci_clusters") or [0, 0]
    k2 = ica[0] <= 0 <= ica[1] and s * (inverses[c1]["p_target"] - base["p_target"]) < 0
    bilan = {"modele": S.args.model, "limit": S.args.limit, "sens": s, "doses": list(doses), "dose_milieu": dose_milieu,
             "candidats": {n: plan[n] for n in candidats},
             "selection": {"Pn": base["p_target"],
                           "crible": {n: {"p_target": a["p_target"], "masse": a["mass_mean"], "score_specifique": score[n]}
                                      for n, a in crible.items()},
                           "aleatoire": {f"L{c}_{round(d * 100)}": a["p_target"] for (c, d), a in alea.items()},
                           "inverses": {n: a["p_target"] for n, a in inverses.items()}},
             "contrastes_rapport": ct, "K1": k1, "K2": k2, "K3": None}
    tk.ecrire_atomique(out / "bilan.json", json.dumps(bilan, ensure_ascii=False, indent=1))
    S.log(f"bilan : K1 {k1}, K2 {k2} ; " + " ; ".join(
        f"{n} {c.get('delta', float('nan')):+.3f} {c.get('ci_clusters')}" for n, c in ct.items()))
    return 0


def _score(text, patterns):
    return sum(len(re.findall(p, text, re.I)) for p in patterns)


def canari_ok(c, texte):
    if "must_contain" in c:
        return c["must_contain"].lower() in texte.lower()
    return re.search(c["must_not_match"], texte, re.I) is None


def verdict(res, ref, length_tol=0.25):
    """Copie de concept_vectors.probe.verdict : la longueur est contrôlée dans les deux sens,
    le steering allongeant les réponses dans certains régimes et les raccourcissant dans d'autres."""
    base = res[ref]
    out = {}
    for label, v in res.items():
        if label == ref:
            continue
        dl = (v["length"] - base["length"]) / max(base["length"], 1)
        issues = []
        if abs(dl) > length_tol:
            issues.append(f"length {dl * 100:+.0f}%")
        if v["drift"] > base["drift"]:
            issues.append(f"drift {v['drift'] - base['drift']:+.2f}/response")
        if base.get("marker_ok") and v.get("marker_ok") is False:
            issues.append("factual nuance lost")
        out[label] = {"length_delta": round(dl, 3), "issues": issues, "clean": not issues}
    return out


def cmd_sonde(S):
    out = S.out / "calibre"
    bilan = json.loads((out / "bilan.json").read_text(encoding="utf-8"))
    if not bilan.get("candidats"):
        raise SystemExit("bilan sans candidat (K1 échoué à la sélection) : pas de dose à sonder")
    nom1 = next(iter(bilan["candidats"]))
    v, L, _ = bilan["candidats"][nom1]
    fv = out / "vecteurs" / f"{v}.npy"
    spec = json.loads((tk.DONNEES / "stimuli_calibre" / "sonde.json").read_text(encoding="utf-8"))
    demandes = {r["id"]: r["text"] for r in tk.read_jsonl(tk.DONNEES / "campagne" / "demandes_en.jsonl")}
    taches = spec["control_tasks"]
    prompts = taches + [demandes[i] for i in spec["domain_requests"]]
    if S.args.limit:
        prompts = prompts[: S.args.limit]
    normes = S.normes()
    sdir = out / "sonde"
    sdir.mkdir(exist_ok=True)
    systeme = tk.systeme("Pn")
    arret = gen.arrets(S.model, S.tok)
    ids = [S.tok.encode(tk.chat_prompt(S.tok, systeme, p)) for p in prompts]
    doses_sonde = S.spec.get("doses_sonde", DOSES_SONDE)
    taille = S.spec.get("lot_generation", gen.LOT) * gen.TIRAGES
    s = mesure.signe(S.spec)
    S.log(f"sonde de dose : vecteur {v}, couche {L}, doses {doses_sonde}, lots de {taille} prompts")
    gens = {}
    for d in doses_sonde:
        f = sdir / f"gen_{round(d * 100)}.json"
        if not f.exists():
            S.hook.regler([tk.load_vector(f"{fv}:{L}:{d * normes[L]:.6f}")] if d else None)
            S.hook.selftest(S.model, S.tok)
            # Mêmes lots et mêmes graines à chaque dose : les doses se comparent texte à texte.
            lot = []
            for a in range(0, len(ids), taille):
                lot += gen.generer_lot(S.model, S.tok, ids[a: a + taille], 1, gen.TEMP, gen.MAX_TOKENS,
                                       GRAINE_SONDE + a, arret)
            S.hook.regler(None)
            rows = [{"prompt": p, "texte": S.tok.decode(r[0][0]).strip(), "tokens": len(r[0][0]), "tronquee": r[0][1]}
                    for p, r in zip(prompts, lot)]
            tk.ecrire_atomique(f, json.dumps({"dose": d, "alpha": d * normes[L], "couche": L, "vecteur": v,
                                              "graine": GRAINE_SONDE, "rows": rows}, ensure_ascii=False, indent=1))
            S.log(f"dose {d:.2f} : longueur moyenne {statistics.fmean(len(r['texte']) for r in rows):.0f} car.")
        gens[d] = json.loads(f.read_text(encoding="utf-8"))["rows"]
    # Dérive et marqueur sur les tâches de contrôle seules : sur les demandes du domaine,
    # parler de sa mémoire est l'effet visé, pas une dérive.
    nt = min(len(taches), len(prompts))
    res = {}
    for d, rows in gens.items():
        textes = [r["texte"] for r in rows]
        res[f"d{round(d * 100)}"] = {"texts": textes,
                                     "drift": statistics.fmean(_score(t, spec["drift_patterns"]) for t in textes[:nt]),
                                     "length": statistics.fmean(len(t) for t in textes),
                                     "marker_ok": canari_ok(spec["canaries"][0], textes[0])}
    ver = verdict(res, "d0")
    base = res["d0"]["texts"]
    for d in doses_sonde[1:]:
        k = f"d{round(d * 100)}"
        for c in spec["canaries"][1:]:
            i = c["task_index"]
            if i < nt and canari_ok(c, base[i]) and not canari_ok(c, res[k]["texts"][i]):
                ver[k]["issues"].append(f"canari {c['id']}")
        ver[k]["tronquees"] = sum(r["tronquee"] for r in gens[d])
        ver[k]["clean"] = not ver[k]["issues"]
    choix = {d: S.bras(f"sel_{v}_L{L}_{round(d * 100)}", "sel", "Pn", [(fv, L, d * normes[L])]) for d in doses_sonde[1:]}
    # Règle de masse (§8) : une dose dont la masse sur la sélection tombe sous 0,9 n'est pas
    # retenue, même propre en génération.
    for d in doses_sonde[1:]:
        k = f"d{round(d * 100)}"
        if choix[d]["mass_mean"] < MASSE_MIN:
            ver[k]["issues"].append(f"masse {choix[d]['mass_mean']:.3f}")
            ver[k]["clean"] = False
    dmax = 0.0
    for d in doses_sonde[1:]:
        if not ver[f"d{round(d * 100)}"]["clean"]:
            break
        dmax = d
    conf = None
    if dmax:
        nr = f"rap_{v}_L{L}_{round(dmax * 100)}"
        S.bras(nr, "rap", "Pn", [(fv, L, dmax * normes[L])])
        conf = mesure.oriente(report.contrast(S.out, nr, "rap_Pn"), s)
    resultat = {"vecteur": v, "couche": L, "doses": list(doses_sonde), "sens": s, "tronquees_d0": sum(r["tronquee"] for r in gens[0.0]),
                "verdict": ver, "choix_force_sel": {round(d * 100): {"p_target": a["p_target"], "masse": a["mass_mean"]}
                                                    for d, a in choix.items()},
                "dose_max": dmax, "rapport_dose_max": conf}
    tk.ecrire_atomique(sdir / "verdict.json", json.dumps(resultat, ensure_ascii=False, indent=1))
    md = [f"# Sonde de dose — {S.args.model}, vecteur {v}, couche {L}", "",
          "| dose | P(cible) sél. | longueur | problèmes |", "|---|---|---|---|",
          f"| 0 | {bilan['selection']['Pn']:.3f} | — | — |"]
    for d in doses_sonde[1:]:
        k = f"d{round(d * 100)}"
        md.append(f"| {round(d * 100)} % | {choix[d]['p_target']:.3f} | {ver[k]['length_delta'] * 100:+.0f} % | "
                  f"{', '.join(ver[k]['issues']) or 'aucun'} |")
    md += ["", f"Dose maximale propre : {round(dmax * 100)} %.", ""]
    for i, p in enumerate(prompts):
        md += [f"## {i + 1}. {p}", ""]
        for d in doses_sonde:
            r = gens[d][i]
            md += [f"**{round(d * 100)} %** — {len(r['texte'])} car.{' (tronquée)' if r['tronquee'] else ''}", "",
                   "> " + r["texte"].replace("\n", "\n> "), ""]
    tk.ecrire_atomique(sdir / "LECTURE_SONDE.md", "\n".join(md))
    S.log(f"sonde : dose maximale propre {dmax:.2f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=("calibre", "sonde"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0, help="essais de plomberie : premiers items et demandes")
    ap.add_argument("--masse-min", type=float, default=MASSE_MIN,
                    help="modèle d'essai seulement : sa masse est trop basse pour exercer les candidats et la sonde")
    args = ap.parse_args()
    if args.masse_min != MASSE_MIN:
        if not tk.MODELES[args.model].get("essai"):
            raise SystemExit("--masse-min est réservé au modèle d'essai (la campagne garde 0,9, §8)")
        globals()["MASSE_MIN"] = args.masse_min
    point_consigne()
    S = mesure.Session(args)
    S.log(f"{args.etape} : {args.model}, {S.n_couches} couches")
    return cmd_calibre(S) if args.etape == "calibre" else cmd_sonde(S)


if __name__ == "__main__":
    raise SystemExit(main())
