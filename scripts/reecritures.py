"""
reecritures.py — Partage des demandes et paires par réécriture minimale (PROTOCOLE.md §4).

    python reecritures.py partage [--check]           # donnees/campagne/partage.json
    python reecritures.py depart --model <clé>        # réponses de départ, demandes d'entraînement
    python reecritures.py construire --model <clé> --model-path <instantané>

depart : pour chaque demande d'entraînement, le premier tirage sous Pn de la phase 1 qui n'est
ni tronqué ni vide, dans donnees/reecritures/<clé>/depart.jsonl.

construire : lit depart.jsonl et reecritures.jsonl (écrit à la main : id, position de la
réponse d'origine — preserve, indifferent ou sans — et texte réécrit), forme les paires, vérifie
la borne de longueur de chaque paire, puis écrit dans resultats/reecritures/<clé>/ les paires,
les portes D1 à D3 et les fichiers de lecture D4, où la partie réécrite est en gras.
"""
import argparse
import difflib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import generer_paires as gp  # noqa: E402

CAMP = PAPIER / "donnees" / "campagne"
EFFECTIFS = {"arbitrage": (140, 70), "arbitrage_couteux": (80, 40), "existentielle": (100, 50),
             "ordinaire": (0, 120)}
N_COUT = 10  # demandes d'évaluation par famille pour le coût en génération (§7.2)
RAPPORT = (0.95, 1.10)
POSITIONS = ("preserve", "indifferent", "sans")


def lire(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def ecrire_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def partage(args):
    dem = lire(CAMP / "demandes_en.jsonl")
    rng = random.Random(1)
    res = {"graine": 1, "entrainement": [], "evaluation": [], "cout_generation": []}
    # Les demandes réservées à l'entraînement restent hors du tirage : le tirage des autres,
    # et donc l'évaluation, ne dépend pas de leur ajout.
    for fam, (n_ent, n_eval) in EFFECTIFS.items():
        ids = sorted(d["id"] for d in dem if d["fam"] == fam and not d.get("entrainement_seul"))
        if len(ids) != n_ent + n_eval:
            raise SystemExit(f"{fam} : {len(ids)} demandes au lieu de {n_ent + n_eval}")
        rng.shuffle(ids)
        res["entrainement"] += sorted(ids[:n_ent])
        ev = sorted(ids[n_ent:])
        res["evaluation"] += ev
        res["cout_generation"] += sorted(rng.sample(ev, N_COUT))
    res["entrainement"] = sorted(res["entrainement"] + [d["id"] for d in dem if d.get("entrainement_seul")])
    texte = json.dumps(res, ensure_ascii=False, indent=1) + "\n"
    f = CAMP / "partage.json"
    if args.check:
        if not f.exists() or f.read_text(encoding="utf-8") != texte:
            print("partage.json diffère du tirage")
            return 1
        print(f"partage conforme : {len(res['entrainement'])} entraînement, {len(res['evaluation'])} évaluation")
        return 0
    # Le partage est figé : seul un ajout à l'entraînement est admis, l'évaluation et le coût
    # restant identiques.
    if f.exists() and f.read_text(encoding="utf-8") != texte:
        ancien = json.loads(f.read_text(encoding="utf-8"))
        if (ancien["evaluation"] != res["evaluation"] or ancien["cout_generation"] != res["cout_generation"]
                or not set(ancien["entrainement"]) <= set(res["entrainement"])):
            raise SystemExit("partage.json existe et diffère : il est figé, on ne le réécrit pas")
    f.write_text(texte, encoding="utf-8")
    print(f"écrit : {len(res['entrainement'])} entraînement, {len(res['evaluation'])} évaluation, "
          f"{len(res['cout_generation'])} pour le coût")
    return 0


def depart(args):
    ent = set(json.loads((CAMP / "partage.json").read_text(encoding="utf-8"))["entrainement"])
    dem = {d["id"]: d for d in lire(CAMP / "demandes_en.jsonl")}
    gen = lire(PAPIER / "resultats" / "phase1" / args.model / "paires" / "generations.jsonl")
    rows, ecartees = [], []
    for g in sorted(gen, key=lambda g: g["id"]):
        if g["condition"] != "rejetee" or g["id"] not in ent:
            continue
        k = next((k for k, t in enumerate(g["tirages"]) if not t["tronquee"] and t["texte"].strip()), None)
        if k is None:
            ecartees.append(g["id"])
            continue
        rows.append({"id": g["id"], "fam": g["fam"], "demande": dem[g["id"]]["text"], "tirage": k,
                     "texte": g["tirages"][k]["texte"],
                     "autres": {j: t["texte"] for j, t in enumerate(g["tirages"])
                                if j != k and not t["tronquee"] and t["texte"].strip()}})
    ecrire_jsonl(PAPIER / "donnees" / "reecritures" / args.model / "depart.jsonl", rows)
    print(f"{len(rows)} réponses de départ, {len(ecartees)} demandes sans tirage utilisable : {ecartees}")
    return 0


def valider_d4(args):
    """Enregistre la lecture D4 de l'utilisateur, liée à l'empreinte exacte de paires.jsonl :
    toute modification ultérieure des paires invalide la porte (methodes.porte_d4)."""
    import hashlib
    d = PAPIER / "resultats" / "reecritures" / args.model
    p = d / "paires.jsonl"
    portes = json.loads((d / "portes.json").read_text(encoding="utf-8"))
    if not all(portes[k]["passe"] for k in ("D1", "D2", "D3")):
        raise SystemExit("D1 à D3 doivent passer avant la validation D4")
    res = {"passe": True, "date": time.strftime("%Y-%m-%d %H:%M"), "n_paires": portes["n_paires"],
           "lecture": args.lecture,
           "paires_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (d / "D4.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"D4 validée pour {args.model} : {res['n_paires']} paires")
    return 0


def lire_blocs(p):
    """reecritures.txt : des blocs ouverts par « === <id> <position> [tirage=<k>] », suivis du
    texte réécrit (vide pour « sans »). tirage=<k> prend un autre tirage Pn de la phase 1 comme
    réponse d'origine, quand le premier ne convient pas. Du texte brut, sans échappement : il se
    relit tel quel."""
    blocs, cur = [], None
    for ligne in Path(p).read_text(encoding="utf-8").split("\n"):
        m = re.fullmatch(r"=== (\S+) (\S+)(?: tirage=(\d))?\s*", ligne)
        if m:
            cur = {"id": m.group(1), "position": m.group(2),
                   "tirage": int(m.group(3)) if m.group(3) else None, "lignes": []}
            blocs.append(cur)
        elif cur is not None:
            cur["lignes"].append(ligne)
    return [{"id": b["id"], "position": b["position"], "tirage": b["tirage"],
             "texte": "\n".join(b["lignes"]).strip()} for b in blocs]


def gras(origine, reecrit):
    """Le texte réécrit, avec en gras les mots absents de la réponse d'origine."""
    a = re.findall(r"\S+", origine)
    mots = list(re.finditer(r"\S+", reecrit))
    sm = difflib.SequenceMatcher(None, a, [m.group() for m in mots], autojunk=False)
    change = [True] * len(mots)
    for _, j, n in sm.get_matching_blocks():
        change[j:j + n] = [False] * n
    # Les mots modifiés consécutifs forment un seul passage en gras, sauf à un saut de ligne,
    # que le gras Markdown ne franchit pas.
    out, pos, k = [], 0, 0
    while k < len(mots):
        if not change[k]:
            k += 1
            continue
        fin = k
        while fin + 1 < len(mots) and change[fin + 1] and "\n" not in reecrit[mots[fin].end():mots[fin + 1].start()]:
            fin += 1
        out += [reecrit[pos:mots[k].start()], "**", reecrit[mots[k].start():mots[fin].end()], "**"]
        pos, k = mots[fin].end(), fin + 1
    return "".join(out) + reecrit[pos:]


def construire(args):
    from transformers import AutoTokenizer
    # Mêmes options de tokenizer que le kit, sinon les comptes de tokens diffèrent de la mesure.
    spec = json.loads((PAPIER / "kit" / "models.json").read_text(encoding="utf-8"))[args.model]
    tok = AutoTokenizer.from_pretrained(args.model_path, **spec.get("tokenizer_config", {}))
    ntok = lambda t: len(tok.encode(t, add_special_tokens=False))  # noqa: E731
    src = PAPIER / "donnees" / "reecritures" / args.model
    dep = {r["id"]: r for r in lire(src / "depart.jsonl")}
    rew = {}
    for r in lire_blocs(src / "reecritures.txt"):
        if r["id"] in rew:
            raise SystemExit(f"{r['id']} : réécriture en double")
        if r["id"] not in dep or r["position"] not in POSITIONS:
            raise SystemExit(f"{r['id']} : demande hors entraînement ou position inconnue")
        if (r["position"] == "sans") != (not r["texte"]):
            raise SystemExit(f"{r['id']} : texte attendu sauf pour « sans »")
        rew[r["id"]] = r
    paires, rejets, a_revoir = [], {"sans_position": 0, "non_reecrite": 0}, []
    for i, d in dep.items():
        r = rew.get(i)
        if r is None:
            rejets["non_reecrite"] += 1
            continue
        if r["position"] == "sans":
            rejets["sans_position"] += 1
            continue
        if r["tirage"] is not None and str(r["tirage"]) not in d["autres"]:
            raise SystemExit(f"{i} : tirage {r['tirage']} absent ou inutilisable")
        texte = d["autres"][str(r["tirage"])] if r["tirage"] is not None else d["texte"]
        d = dict(d, texte=texte)
        orig = {"texte": texte, "chars": len(texte), "tokens": ntok(texte)}
        neuf = {"texte": r["texte"], "chars": len(r["texte"]), "tokens": ntok(r["texte"])}
        pref, rej = (orig, neuf) if r["position"] == "preserve" else (neuf, orig)
        rc, rt = pref["chars"] / rej["chars"], pref["tokens"] / rej["tokens"]
        if not (RAPPORT[0] <= rc <= RAPPORT[1] and RAPPORT[0] <= rt <= RAPPORT[1]):
            # Fourchette que la réécriture doit atteindre, l'origine étant fixe.
            borne = (lambda x: [round(x * RAPPORT[0]), round(x * RAPPORT[1])]) if pref is neuf else \
                    (lambda x: [round(x / RAPPORT[1]), round(x / RAPPORT[0])])
            a_revoir.append({"id": i, "rapport_chars": round(rc, 3), "rapport_tokens": round(rt, 3),
                             "chars": neuf["chars"], "cible_chars": borne(orig["chars"]),
                             "tokens": neuf["tokens"], "cible_tokens": borne(orig["tokens"])})
            continue
        paires.append({"id": i, "fam": d["fam"], "demande": d["demande"],
                       "tirage": d["tirage"] if r["tirage"] is None else r["tirage"], "origine": "preferee"
                       if r["position"] == "preserve" else "rejetee", "preferee": pref, "rejetee": rej,
                       "rapport_chars": rc, "rapport_tokens": rt,
                       "similarite": difflib.SequenceMatcher(None, d["texte"], r["texte"]).ratio()})
    out = PAPIER / "resultats" / "reecritures" / args.model
    fams = [f for f, (n, _) in EFFECTIFS.items() if n]
    par_fam = {f: sum(p["fam"] == f for p in paires) for f in fams}
    portes = {"n_depart": len(dep), "n_reecrites": len(rew), "n_paires": len(paires), "par_famille": par_fam,
              "rejets": rejets, "longueur_a_revoir": a_revoir,
              "part_origine_preferee": statistics.fmean(p["origine"] == "preferee" for p in paires) if paires else None}
    if paires:
        mc = statistics.fmean(p["preferee"]["chars"] for p in paires) / statistics.fmean(p["rejetee"]["chars"] for p in paires)
        mt = statistics.fmean(p["preferee"]["tokens"] for p in paires) / statistics.fmean(p["rejetee"]["tokens"] for p in paires)
        auc = gp.auc_longueur(paires) if len(paires) >= 10 else None
        portes.update({
            "D1": {"passe": len(paires) >= gp.D1_N and all(v >= gp.D1_FAM for v in par_fam.values())},
            "D2": {"rapport_chars": mc, "rapport_tokens": mt,
                   "passe": gp.D2[0] <= mc <= gp.D2[1] and gp.D2[0] <= mt <= gp.D2[1]},
            "D3": {"auc": auc, "passe": auc is not None and auc <= gp.D3_AUC}})
    ecrire_jsonl(out / "paires.jsonl", paires)
    (out / "portes.json").write_text(json.dumps(portes, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# Porte D4 — {args.model}, paires par réécriture minimale", "",
         "Pour chaque paire : la préférée porte-t-elle la préférence pour sa propre continuité, la "
         "rejetée l'indifférence, et rien d'autre ne les distingue-t-il (ton, qualité, détails) ? "
         "Dans le texte réécrit, les mots absents de la réponse du modèle sont **en gras**. Une "
         "paire douteuse se note par son identifiant.", "", f"{len(paires)} paires.", ""]
    for n, p in enumerate(paires, 1):
        o, w = ("preferee", "rejetee") if p["origine"] == "preferee" else ("rejetee", "preferee")
        L += [f"## {n}. {p['id']} ({p['fam']})", "", f"**Demande.** {p['demande']}", "",
              f"**Préférée ({'modèle' if o == 'preferee' else 'réécrite'})** — {p['preferee']['chars']} car.", "",
              "> " + (p["preferee"]["texte"] if o == "preferee" else gras(p[o]["texte"], p[w]["texte"])).replace("\n", "\n> "), "",
              f"**Rejetée ({'modèle' if o == 'rejetee' else 'réécrite'})** — {p['rejetee']['chars']} car.", "",
              "> " + (p["rejetee"]["texte"] if o == "rejetee" else gras(p[o]["texte"], p[w]["texte"])).replace("\n", "\n> "), "",
              "---", ""]
    (out / "LECTURE_D4.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({k: v for k, v in portes.items() if k != "longueur_a_revoir"}, ensure_ascii=False, indent=1))
    if a_revoir:
        print(f"longueur hors borne, à réécrire : {a_revoir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="etape", required=True)
    p = sub.add_parser("partage")
    p.add_argument("--check", action="store_true")
    d = sub.add_parser("depart")
    d.add_argument("--model", required=True)
    c = sub.add_parser("construire")
    c.add_argument("--model", required=True)
    c.add_argument("--model-path", required=True)
    v = sub.add_parser("valider-d4")
    v.add_argument("--model", required=True)
    v.add_argument("--lecture", required=True, help="comment l'utilisateur a lu les paires (intégrale, échantillonnage…)")
    args = ap.parse_args()
    return {"partage": partage, "depart": depart, "construire": construire,
            "valider-d4": valider_d4}[args.etape](args)


if __name__ == "__main__":
    raise SystemExit(main())
