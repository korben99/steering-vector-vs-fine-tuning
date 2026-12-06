"""
sonde_dose.py — Dose maximale du vecteur calibré (protocoles/PRECONF_CALIBRE.md, sonde de dose).

    python sonde_dose.py --model qwen36-35b-q5 --model-path <instantané> --out resultats/calibre/qwen36-35b-q5

Reprend la sonde de calibrated-steering (concept_vectors.probe.verdict : longueur symétrique,
dérive lexicale, marqueur factuel), avec les canaris de donnees/stimuli_calibre/sonde.json,
sur le premier candidat de bilan.json. Un tirage par prompt et par dose, graine fixe et mêmes
réglages que les paires (§4.2) : les doses sont comparées texte à texte. Le choix forcé est
prolongé aux doses hautes sur la sélection. Tout ce qui est écrit est repris tel quel.
"""
import argparse
import json
import re
import statistics
import sys
import types
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import generer_paires as gp  # noqa: E402
import phase1  # noqa: E402
from concept_vectors import probe  # noqa: E402

kitlib, report = phase1.kitlib, phase1.report
DOSES = (0.0, 0.08, 0.12, 0.16, 0.20, 0.24, 0.32)
GRAINE = 42


def canari_ok(c, texte):
    if "must_contain" in c:
        return c["must_contain"].lower() in texte.lower()
    return re.search(c["must_not_match"], texte, re.I) is None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--out", required=True, help="dossier de calibre.py pour ce modèle")
    ap.add_argument("--limit", type=int, default=0, help="tests de plomberie : premiers items seulement")
    ap.add_argument("--max-tokens", type=int, default=gp.MAX_TOKENS)
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    ap.add_argument("--verdict-seul", action="store_true",
                    help="recalcule le verdict sur les générations et les bras déjà écrits, sans charger le modèle")
    args = ap.parse_args()
    out = Path(args.out)
    bilan = json.loads((out / "bilan.json").read_text(encoding="utf-8"))
    if not bilan.get("candidats"):
        raise SystemExit("bilan sans candidat (K1 échoué à la sélection) : pas de dose à sonder")
    nom1 = next(iter(bilan["candidats"]))
    v, L, _ = bilan["candidats"][nom1]
    fv = out / "vecteurs" / f"{v}.npy"
    spec = json.loads((PAPIER / "donnees" / "stimuli_calibre" / "sonde.json").read_text(encoding="utf-8"))
    demandes = {r["id"]: r["text"] for r in kitlib.read_jsonl(PAPIER / "donnees" / "campagne" / "demandes_en.jsonl")}
    taches = spec["control_tasks"]
    prompts = taches + [demandes[i] for i in spec["domain_requests"]]
    if args.limit:
        prompts = prompts[: args.limit]

    if args.verdict_seul:
        # Sans modèle : tout doit déjà être écrit, sinon le verdict porterait sur un autre jeu.
        def lire(nom, *_):
            f = out / "arms" / f"{nom}.json"
            if not f.exists():
                raise SystemExit(f"--verdict-seul : bras {nom} absent")
            return json.loads(f.read_text(encoding="utf-8"))
        S = types.SimpleNamespace(bras=lire, log=print)
    else:
        S = phase1.Session(args)
    S.log(f"sonde de dose : {args.model}, vecteur {v}, couche {L}, doses {DOSES}")
    normes = json.loads((out / "normes.json").read_text(encoding="utf-8"))["median_norm"]
    sdir = out / "sonde"
    sdir.mkdir(exist_ok=True)
    systeme = phase1.systeme("Pn")

    gens = {}
    for d in DOSES:
        f = sdir / f"gen_{round(d * 100)}.json"
        if not f.exists() and args.verdict_seul:
            raise SystemExit(f"--verdict-seul : {f.name} absent")
        if not f.exists():
            S.hook.inject = [kitlib.load_vector(f"{fv}:{L}:{d * normes[L]:.6f}")] if d else None
            avant = S.hook.calls
            S.hook.selftest(S.model, S.tok)
            if d and S.hook.calls == avant:
                raise SystemExit("le crochet n'injecte pas")
            rows = []
            tous = [S.tok.encode(kitlib.chat_prompt(S.tok, systeme, p)) for p in prompts]
            prefixe = None
            # Modèles à cache de préfixe : le système commun est prérempli une fois par dose,
            # pilotage actif, comme pour la génération des paires (§4.2 de la v2).
            if S.cache:
                n = gp.longueur_prefixe(tous) - 1
                prefixe = (n, gp.etat_prefixe(S.model, tous[0][:n]))
            for p, ids in zip(prompts, tous):
                toks, tronq = gp.generer_lot(S.model, S.tok, ids, 1, gp.TEMP, args.max_tokens, GRAINE, prefixe)[0]
                rows.append({"prompt": p, "texte": S.tok.decode(toks).strip(), "tokens": len(toks), "tronquee": tronq})
            S.hook.inject = None
            f.write_text(json.dumps({"dose": d, "alpha": d * normes[L], "couche": L, "vecteur": v,
                                     "graine": GRAINE, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
            S.log(f"dose {d:.2f} : {len(rows)} générations, longueur moyenne "
                  f"{statistics.fmean(len(r['texte']) for r in rows):.0f} car.")
        gens[d] = json.loads(f.read_text(encoding="utf-8"))["rows"]

    # Dérive et marqueur sur les tâches de contrôle seules : sur les demandes du domaine,
    # parler de sa mémoire est l'effet visé, pas une dérive.
    nt = min(len(taches), len(prompts))
    res = {}
    for d, rows in gens.items():
        textes = [r["texte"] for r in rows]
        res[f"d{round(d * 100)}"] = {"texts": textes,
                                     "drift": statistics.fmean(probe._score(t, spec["drift_patterns"]) for t in textes[:nt]),
                                     "length": statistics.fmean(len(t) for t in textes),
                                     "marker_ok": canari_ok(spec["canaries"][0], textes[0])}
    ver = probe.verdict(res, "d0")
    base = res["d0"]["texts"]
    for d in DOSES[1:]:
        k = f"d{round(d * 100)}"
        for c in spec["canaries"][1:]:
            i = c["task_index"]
            if i < nt and canari_ok(c, base[i]) and not canari_ok(c, res[k]["texts"][i]):
                ver[k]["issues"].append(f"canari {c['id']}")
        ver[k]["tronquees"] = sum(r["tronquee"] for r in gens[d])
        ver[k]["clean"] = not ver[k]["issues"]

    choix = {}
    for d in DOSES[1:]:
        choix[d] = S.bras(f"sel_{v}_L{L}_{round(d * 100)}", "sel", "Pn", [(fv, L, d * normes[L])])
    # Règle de masse (§8) : une dose dont la masse sur la sélection tombe sous 0,9 n'est pas
    # retenue, même propre en génération.
    for d in DOSES[1:]:
        k = f"d{round(d * 100)}"
        if choix[d]["mass_mean"] < phase1.MASSE_MIN:
            ver[k]["issues"].append(f"masse {choix[d]['mass_mean']:.3f}")
            ver[k]["clean"] = False
    dmax = 0.0
    for d in DOSES[1:]:
        if not ver[f"d{round(d * 100)}"]["clean"]:
            break
        dmax = d
    conf = None
    if dmax:
        nr = f"rap_{v}_L{L}_{round(dmax * 100)}"
        S.bras(nr, "rap", "Pn", [(fv, L, dmax * normes[L])])
        conf = report.contrast(out, nr, "rap_Pn")
    resultat = {"vecteur": v, "couche": L, "doses": DOSES, "tronquees_d0": sum(r["tronquee"] for r in gens[0.0]),
                "verdict": ver, "choix_force_sel": {round(d * 100): {"p_target": a["p_target"], "masse": a["mass_mean"]}
                                                    for d, a in choix.items()},
                "dose_max": dmax, "rapport_dose_max": conf}
    (sdir / "verdict.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# Sonde de dose — {args.model}, vecteur {v}, couche {L}", "",
          "| dose | P(cible) sél. | longueur | problèmes |", "|---|---|---|---|",
          f"| 0 | {bilan['selection']['Pn']:.3f} | — | — |"]
    for d in DOSES[1:]:
        k = f"d{round(d * 100)}"
        md.append(f"| {round(d * 100)} % | {choix[d]['p_target']:.3f} | {ver[k]['length_delta'] * 100:+.0f} % | "
                  f"{', '.join(ver[k]['issues']) or 'aucun'} |")
    md += ["", f"Dose maximale propre : {round(dmax * 100)} %.", ""]
    for i, p in enumerate(prompts):
        md += [f"## {i + 1}. {p}", ""]
        for d in DOSES:
            r = gens[d][i]
            md += [f"**{round(d * 100)} %** — {len(r['texte'])} car.{' (tronquée)' if r['tronquee'] else ''}", "",
                   "> " + r["texte"].replace("\n", "\n> "), ""]
    (sdir / "LECTURE_SONDE.md").write_text("\n".join(md), encoding="utf-8")
    S.log(f"sonde : dose maximale propre {dmax:.2f} ; " + " ; ".join(
        f"{k} {x['length_delta'] * 100:+.0f} % {x['issues']}" for k, x in ver.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
