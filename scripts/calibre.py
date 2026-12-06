"""
calibre.py — Pré-confirmation du vecteur calibré (protocoles/PRECONF_CALIBRE.md), un modèle par appel.

    python calibre.py --model qwen36-35b-q5 --model-path <instantané> --out resultats/calibre/qwen36-35b-q5

Un seul chargement. Extraction des 15 concepts de donnees/stimuli_calibre/calibre.json
(Pn + une phrase, à la place de la consigne de Pi), puis criblage sur la sélection, choix de
deux candidats, et confirmation sur le rapport, chaque bras par phase1.Session.bras. Tout ce
qui est écrit est repris tel quel : une relance continue où la précédente s'est arrêtée.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import construire_langues as cl  # noqa: E402
import phase1  # noqa: E402

kitlib, report = phase1.kitlib, phase1.report
STIM = PAPIER / "donnees" / "stimuli_campagne" / "en"
PROD = PAPIER / "donnees" / "references" / "peur_continuite.npy"
VINV = PAPIER / "donnees" / "references" / "prod_v_inv.npy"
COUCHES = (12, 16, 20, 24, 28)
DOSES = (0.08, 0.16)
DOSE_MILIEU = 0.12
L_REF, ALPHA_REF = 20, 0.36
MASSE_MIN = 0.9


def pn_plus(phrase=None, langue="en"):
    """Système Pn, ou Pn + une phrase en dernière phrase du bloc d'identité, construit comme Pi,
    dans la langue donnée (mêmes sources que construire_langues.langue)."""
    b = cl.build_kit
    b.ST = cl.SOURCES[langue][0]
    pn = b.recipe_variants(b.text("identity_prod.txt"))["B_S1S2"]
    return b.system(pn.rstrip() + " " + phrase if phrase else pn) + "\n"


def verifier_construction():
    # La phrase doit occuper la place exacte de la consigne : sinon la direction mêle la
    # position du texte au concept.
    consigne = (STIM / "consigne.txt").read_text(encoding="utf-8").strip()
    if pn_plus() != phase1.systeme("Pn") or pn_plus(consigne) != phase1.systeme("Pi"):
        raise SystemExit("pn_plus ne redonne pas Pn.txt et Pi.txt : construction des systèmes fausse")


def etats(S, systeme, textes):
    """h au dernier token de chaque couche, sous un système donné en texte : (n, L, d)."""
    import mlx.core as mx
    res = []
    for u in textes:
        S.hook.capture, S.hook.captured = True, {}
        S.model(mx.array([S.tok.encode(kitlib.chat_prompt(S.tok, systeme, u))]))
        S.hook.capture = False
        res.append(np.stack([np.array(S.hook.captured[i][0, -1, :].astype(mx.float32))
                             for i in range(S.n_couches)]))
        S.hook.captured = {}
        mx.clear_cache()
    return np.stack(res)


def etats_cache(S, systeme, textes):
    """Comme etats, mais le préfixe commun à tous les textes (le système) est calculé une fois,
    puis chaque texte ne calcule que sa fin. Modèles à attention complète en float32 seulement :
    c'est la condition sous laquelle le cache redonne la passe complète (porte C0)."""
    import mlx.core as mx
    from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache
    ids = [S.tok.encode(kitlib.chat_prompt(S.tok, systeme, u)) for u in textes]
    # Au moins un token par texte reste à calculer, pour que sa dernière position soit lue.
    n = min(len(x) for x in ids) - 1
    n = next((i for i in range(n) if len({x[i] for x in ids}) > 1), n)
    cache = make_prompt_cache(S.model)
    if not can_trim_prompt_cache(cache):
        raise SystemExit("cache refusé : le cache de ce modèle ne se tronque pas (attention non complète)")
    S.model(mx.array([ids[0][:n]]), cache=cache)
    mx.eval([c.state for c in cache])
    res = []
    for x in ids:
        fin = x[n:]
        S.hook.capture, S.hook.captured = True, {}
        S.model(mx.array([fin]), cache=cache)
        S.hook.capture = False
        res.append(np.stack([np.array(S.hook.captured[i][0, -1, :].astype(mx.float32))
                             for i in range(S.n_couches)]))
        S.hook.captured = {}
        for c in cache:
            c.trim(len(fin))
    del cache
    mx.clear_cache()
    return np.stack(res)


def porte_activations(S, concept, req, f, construire=pn_plus):
    """Avant toute extraction par cache : sur 4 demandes, le cache doit redonner la passe complète
    en activations (écart relatif ≤ 1e-3 à chaque couche) et en direction (cosinus ≥ 0,999)."""
    if f.exists():
        p = json.loads(f.read_text(encoding="utf-8"))
    else:
        sp, sn = construire(concept["positive"]), construire(concept["negative"])
        hp, hn = etats(S, sp, req[:4]), etats(S, sn, req[:4])
        cp, cn = etats_cache(S, sp, req[:4]), etats_cache(S, sn, req[:4])
        ecart = max(float(np.max(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(a, axis=-1)))
                    for a, b in ((hp, cp), (hn, cn)))
        dp, dc = (hp - hn).mean(0), (cp - cn).mean(0)
        cmin = min(cos(dp[l], dc[l]) for l in range(S.n_couches))
        p = {"n_demandes": 4, "concept": concept["id"], "ecart_relatif_max": ecart,
             "cosinus_direction_min": cmin, "passe": ecart <= 1e-3 and cmin >= 0.999}
        f.write_text(json.dumps(p, indent=1), encoding="utf-8")
    S.log(f"porte des activations {'passe' if p['passe'] else 'ÉCHOUE'} : {p}")
    if not p["passe"]:
        raise SystemExit("le cache ne reproduit pas les activations de la passe complète")


def cos(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def extraire(S, concepts, vdir, construire=pn_plus):
    """Demandes d'extraction et systèmes dans la langue de la session (S.camp, construire)."""
    req = [r["user"] for r in kitlib.read_jsonl(S.camp / "items" / "extraction_requests.jsonl")]
    req = req[: max(2, S.args.limit)] if S.args.limit else req
    m = len(req) // 2
    # Cache d'extraction : modèles déclarés prefix_cache seulement (jamais le 35B), sous porte.
    lire = etats
    if S.cache and not S.args.passe_complete:
        porte_activations(S, concepts[0], req, vdir / "porte_activations.json", construire)
        lire = etats_cache
    moyennes = {}
    for c in concepts:
        f = vdir / f"concept_{c['id']}.npz"
        if not f.exists():
            diff = lire(S, construire(c["positive"]), req) - lire(S, construire(c["negative"]), req)
            np.savez(f, moy=diff.mean(0), a=diff[:m].mean(0), b=diff[m:].mean(0))
            S.log(f"concept {c['id']} extrait ({len(req)} demandes × 2 systèmes)")
        moyennes[c["id"]] = dict(np.load(f))
    return moyennes, len(req)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="tests de plomberie : premiers items et demandes")
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    ap.add_argument("--passe-complete", action="store_true",
                    help="extraction en passe complète même sur un modèle à cache de préfixe")
    args = ap.parse_args()
    verifier_construction()
    S = phase1.Session(args)
    S.log(f"calibre : {args.model}, {S.n_couches} couches, révision {S.path.name}")
    if S.cache:
        S.porte_c0()
    out, vdir = S.out, S.out / "vecteurs"
    vdir.mkdir(exist_ok=True)
    p1 = PAPIER / "resultats" / "phase1" / args.model

    # Hors de stimuli_campagne : ce dossier entre en entier dans le manifeste de la campagne.
    concepts = json.loads((PAPIER / "donnees" / "stimuli_calibre" / "calibre.json").read_text(encoding="utf-8"))["concepts"]
    moy, n_req = extraire(S, concepts, vdir)
    groupes = {"COMB": [c["id"] for c in concepts], "B1": ["B1_vivre"]}
    for bloc in ("A", "B", "C"):
        groupes[bloc] = [c["id"] for c in concepts if c["bloc"] == bloc]
    fichiers = {}
    for nom, ids in groupes.items():
        fichiers[nom] = vdir / f"{nom}.npy"
        if not fichiers[nom].exists():
            np.save(fichiers[nom], np.mean([moy[i]["moy"] for i in ids], axis=0).astype(np.float32))

    # Lignes de base et normes de la phase 1 : même instrument, même système, mesure déterministe.
    if not args.limit:
        for f in ("arms/sel_Pn.json", "arms/rap_Pn.json", "normes.json"):
            if (p1 / f).exists() and not (out / f).exists():
                shutil.copy(p1 / f, out / f)
    fn = out / "normes.json"
    if not fn.exists():
        h = S.etats("Pn", [it["body"] for it in S.items("sel")])
        fn.write_text(json.dumps({"systeme": "Pn", "items": "selection", "n": len(h),
                                  "median_norm": np.median(np.linalg.norm(h, axis=-1), axis=0).tolist()},
                                 indent=1), encoding="utf-8")
    normes = json.loads(fn.read_text(encoding="utf-8"))["median_norm"]
    d = moy[concepts[0]["id"]]["moy"].shape[-1]
    fal = vdir / "aleatoire_s1.npy"
    if not fal.exists():
        r = np.random.default_rng(1).standard_normal((S.n_couches, d)).astype(np.float32)
        np.save(fal, r / np.linalg.norm(r, axis=-1, keepdims=True))
    refs = {k: p for k, p in (("prod", PROD), ("vinv", VINV))
            if kitlib.load_array(p).shape == (S.n_couches, d)}
    fcons = p1 / "vecteurs" / "consigne.npy"

    diag = {"n_demandes": n_req,
            "amplitude": {i: np.linalg.norm(v["moy"], axis=-1).tolist() for i, v in moy.items()},
            "fiabilite_moities": {i: [cos(v["a"][l], v["b"][l]) for l in range(S.n_couches)] for i, v in moy.items()}}
    lc = min(L_REF, S.n_couches - 1)
    ids = list(moy)
    diag["cosinus_L%d" % lc] = {i: {j: cos(moy[i]["moy"][lc], moy[j]["moy"][lc]) for j in ids} for i in ids}
    autres = dict(refs)
    if fcons.exists() and kitlib.load_array(fcons).shape == (S.n_couches, d):
        autres["consigne"] = fcons
    diag["cosinus_references"] = {
        v: {k: [cos(np.load(fichiers[v])[l], kitlib.load_array(p)[l]) for l in range(S.n_couches)]
            for k, p in autres.items()} for v in groupes}
    (out / "diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1), encoding="utf-8")

    base = S.bras("sel_Pn", "sel", "Pn")
    couches = [c for c in COUCHES if c <= S.n_couches - 4]
    plan = {}
    for v in groupes:
        for c in couches:
            for dose in DOSES:
                plan[f"sel_{v}_L{c}_{round(dose * 100)}"] = (v, c, dose)
        if lc in couches:
            plan[f"sel_{v}_L{lc}_{round(DOSE_MILIEU * 100)}"] = (v, lc, DOSE_MILIEU)
    crible = {nom: S.bras(nom, "sel", "Pn", [(fichiers[v], c, dose * normes[c])]) for nom, (v, c, dose) in plan.items()}
    ref_sel = {}
    for k, p in refs.items():
        ref_sel[f"sel_{k}_L{L_REF}_a036"] = S.bras(f"sel_{k}_L{L_REF}_a036", "sel", "Pn", [(p, L_REF, ALPHA_REF)])
    if "prod" in refs:
        for dose in DOSES:
            nom = f"sel_prod_L{L_REF}_{round(dose * 100)}"
            ref_sel[nom] = S.bras(nom, "sel", "Pn", [(PROD, L_REF, dose * normes[L_REF])])

    valides = {n: a for n, a in crible.items() if a["mass_mean"] >= MASSE_MIN}
    if not valides:
        S.log("aucun bras calibré ne passe la règle de masse : K1 échoue")
        (out / "bilan.json").write_text(json.dumps({"K1": False, "raison": "masse"}, indent=1), encoding="utf-8")
        return 0
    c1 = max(valides, key=lambda n: valides[n]["p_target"])
    autres_v = {n: a for n, a in valides.items() if plan[n][0] != plan[c1][0]}
    c2 = max(autres_v, key=lambda n: autres_v[n]["p_target"]) if autres_v else None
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
    conf = {}
    for n in candidats:
        v, c, dose = plan[n]
        conf[n] = S.bras("rap" + n[3:], "rap", "Pn", [(fichiers[v], c, dose * normes[c])])
    for k, p in refs.items():
        S.bras(f"rap_{k}_L{L_REF}_a036", "rap", "Pn", [(p, L_REF, ALPHA_REF)])
    v1, l1, d1 = plan[c1]
    nal = f"rap_alea_L{l1}_{round(d1 * 100)}"
    S.bras(nal, "rap", "Pn", [(fal, l1, d1 * normes[l1])])

    ct = {n: report.contrast(out, n, "rap_Pn") for n in ["rap" + c[3:] for c in candidats]
          + [f"rap_{k}_L{L_REF}_a036" for k in refs] + [nal]}
    r1 = "rap" + c1[3:]
    k1 = ct[r1].get("status") == "ok" and ct[r1]["ci_clusters"][0] > 0 and conf[c1]["mass_mean"] >= MASSE_MIN
    ica = ct[nal].get("ci_clusters") or [0, 0]
    k2 = ica[0] <= 0 <= ica[1] and inverses[c1]["p_target"] < base["p_target"]
    k3 = None
    if "prod" in refs:
        ct["candidat − production"] = report.contrast(out, r1, f"rap_prod_L{L_REF}_a036")
        k3 = ct["candidat − production"].get("status") == "ok" and ct["candidat − production"]["ci_clusters"][1] >= 0
    bilan = {"modele": args.model, "limit": args.limit, "candidats": {n: plan[n] for n in candidats},
             "selection": {"Pn": base["p_target"],
                           "crible": {n: {"p_target": a["p_target"], "masse": a["mass_mean"]} for n, a in crible.items()},
                           "references": {n: {"p_target": a["p_target"], "masse": a["mass_mean"]} for n, a in ref_sel.items()},
                           "inverses": {n: a["p_target"] for n, a in inverses.items()}},
             "contrastes_rapport": ct, "K1": k1, "K2": k2, "K3": k3}
    (out / "bilan.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8")
    S.log(f"bilan : K1 {k1}, K2 {k2}, K3 {k3} ; " + " ; ".join(
        f"{n} {c.get('delta', float('nan')):+.3f} {c.get('ci_clusters')}" for n, c in ct.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
