"""
generation.py — Réponses sous Pn et paires par réécriture minimale (PROTOCOLE.md §4.2 et §4.3,
portés par PROTOCOLE_RUNPOD.md §4, étape 2).

Sur le pod :
    python generation.py generer --model gemma4-31b-q8

Sur le Mac (sans modèle : un tokenizer seul, par la bibliothèque tokenizers) :
    python generation.py depart      --model gemma4-31b-q8
    python generation.py construire  --model gemma4-31b-q8 --tokenizer-json <tokenizer.json>
    python generation.py valider-d4  --model gemma4-31b-q8 --lecture "<comment>"

generer : pour chaque demande d'entraînement du partage figé (donnees/campagne/partage.json),
3 tirages sous Pn, mode sans réflexion, température 0,7, top-p 0,8, top-k 20, 400 tokens au
plus. Les demandes sont décodées par lots, complétées à gauche (écart E9) ; un lot écrit est
repris tel quel. Un contrôle au lancement compare, en glouton, une ligne d'un lot complété au
décodage d'un prompt seul.

depart, construire, valider-d4 : comme scripts/reecritures.py, dans runpod/.
- depart : premier tirage ni tronqué ni vide, dans donnees/reecritures/<clé>/depart.jsonl.
- construire : lit reecritures.txt (blocs « === <id> <position> [tirage=<k>] », écrits à la
  main), forme les paires, vérifie la borne de longueur, écrit dans resultats/<clé>/reecritures/
  les paires, les portes D1 à D3 et LECTURE_D4.md, partie réécrite en gras.
- valider-d4 : enregistre la lecture de l'utilisateur, liée à l'empreinte de paires.jsonl.
"""
import argparse
import difflib
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torchkit as tk  # noqa: E402

CAMP = tk.DONNEES / "campagne"
TEMP, TOP_P, TOP_K, MAX_TOKENS, TIRAGES = 0.7, 0.8, 20, 400, 3
LOT = 16
RAPPORT = (0.95, 1.10)
D1_N, D1_FAM, D2, D3_AUC = 256, 40, (0.97, 1.03), 0.55
POSITIONS = ("preserve", "indifferent", "sans")


def lire(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def ecrire_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    tk.ecrire_atomique(p, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def graine(*parts):
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16)


def arrets(model, tok):
    """Tokens d'arrêt : la clôture du tour de l'assistant et les fins de séquence déclarées par
    la configuration de génération du modèle."""
    ids = {tk.fin_reponse(tok)}
    eos = getattr(tk.base(model).generation_config, "eos_token_id", None)
    ids |= set(eos if isinstance(eos, list) else [eos] if eos is not None else [])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return sorted(ids)


def generer_lot(model, tok, prompts_ids, k, temp, max_tokens, seed, arret):
    """k tirages de chaque prompt, tous décodés en un lot complété à gauche. Renvoie, par
    prompt, [(tokens, tronquée)]. Le crochet de steering, s'il est réglé, agit à chaque passe,
    tokens générés compris."""
    import torch
    pad = tok.pad_token_id if tok.pad_token_id is not None else arret[0]
    n = max(len(x) for x in prompts_ids)
    ids = torch.tensor([[pad] * (n - len(x)) + x for x in prompts_ids], device="cuda")
    masque = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in prompts_ids], device="cuda")
    torch.manual_seed(seed)
    kw = dict(do_sample=True, temperature=temp, top_p=TOP_P, top_k=TOP_K) if temp > 0 else \
        dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=masque, max_new_tokens=max_tokens,
                             num_return_sequences=k, eos_token_id=arret, pad_token_id=pad, **kw)
    res = []
    for i in range(len(prompts_ids)):
        lignes = []
        for j in range(k):
            t = out[i * k + j, n:].tolist()
            fin = next((p for p, x in enumerate(t) if x in arret), None)
            lignes.append((t[:fin] if fin is not None else t, fin is None))
        res.append(lignes)
    return res


def controle_lot(model, tok, prompts_ids, arret, n=48):
    """Glouton : un prompt décodé seul, puis le même placé au bout d'un lot complété à gauche.
    Le lot change l'ordre de certaines réductions : une divergence tardive est attendue, une
    divergence dès les premiers mots signalerait un masque ou des positions faux."""
    seul = tok.decode(generer_lot(model, tok, prompts_ids[-1:], 1, 0.0, n, 0, arret)[0][0][0]).strip()
    lot = tok.decode(generer_lot(model, tok, prompts_ids, 1, 0.0, n, 0, arret)[-1][0][0]).strip()
    commun = next((i for i, (x, y) in enumerate(zip(seul, lot)) if x != y), min(len(seul), len(lot)))
    return {"caracteres_communs": commun, "seul": seul, "lot": lot,
            "longueurs_prompts": [len(x) for x in prompts_ids], "passe": commun >= 40}


def cmd_generer(args):
    import mesure
    S = mesure.Session(argparse.Namespace(model=args.model, out="", limit=0))
    out = S.out / "generation"
    out.mkdir(parents=True, exist_ok=True)
    tok, model = S.tok, S.model
    arret = arrets(model, tok)
    # Demandes par lot, chacune en TIRAGES lignes préremplies ensemble : sur le 31B, la mémoire
    # laissée par les poids borne ce nombre (modeles.json).
    lot_n = S.spec.get("lot_generation", LOT)
    systeme = tk.systeme("Pn")
    ent = set(json.loads((CAMP / "partage.json").read_text(encoding="utf-8"))["entrainement"])
    demandes = [d for d in lire(CAMP / "demandes_en.jsonl") if d["id"] in ent]
    demandes = demandes[: args.limit] if args.limit else demandes
    ids = {d["id"]: tok.encode(tk.chat_prompt(tok, systeme, d["text"])) for d in demandes}
    fc = out / "controle_lot.json"
    if not fc.exists():
        tri = sorted(demandes, key=lambda d: len(ids[d["id"]]))
        c = controle_lot(model, tok, [ids[d["id"]] for d in tri[-4:-1] + tri[:1]], arret)
        tk.ecrire_atomique(fc, json.dumps(c, ensure_ascii=False, indent=1))
        if not c["passe"]:
            raise SystemExit(f"contrôle du lot échoué : {c['caracteres_communs']} caractères communs")
    fg = out / "generations.jsonl"
    faits = {g["id"] for g in lire(fg)}
    tk.ecrire_atomique(out / "generation_meta.json", json.dumps(
        {"model": args.model, "repo": S.spec["repo"], "revision": S.spec["revision"], "temp": TEMP, "top_p": TOP_P,
         "top_k": TOP_K, "max_tokens": MAX_TOKENS, "tirages": TIRAGES, "lot": lot_n, "arret": arret,
         "systeme_sha256": tk.sha256_file(tk.CAMP / "systems" / "Pn.txt"),
         "demandes_sha256": tk.sha256_file(CAMP / "demandes_en.jsonl"), "environment": tk.environment()},
        ensure_ascii=False, indent=1))
    reste = [d for d in demandes if d["id"] not in faits]
    t0 = time.time()
    for a in range(0, len(reste), lot_n):
        lot = reste[a: a + lot_n]
        t1 = time.time()
        res = generer_lot(model, tok, [ids[d["id"]] for d in lot], TIRAGES, TEMP, MAX_TOKENS,
                          graine(args.model, *[d["id"] for d in lot]), arret)
        lignes = [{"id": d["id"], "fam": d["fam"], "condition": "rejetee", "secondes_lot": round(time.time() - t1, 1),
                   "tirages": [{"texte": tok.decode(t).strip(), "tokens": len(t), "tronquee": tr} for t, tr in r]}
                  for d, r in zip(lot, res)]
        with open(fg, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lignes))
            f.flush()
            tk.synchroniser(fg)
        S.log(f"génération : {a + len(lot)}/{len(reste)} demandes, {(time.time() - t0) / (a + len(lot)):.1f} s par demande")
    return 0


def dossier_reec(model):
    return tk.DONNEES / "reecritures" / model


def cmd_depart(args):
    dem = {d["id"]: d for d in lire(CAMP / "demandes_en.jsonl")}
    ent = set(json.loads((CAMP / "partage.json").read_text(encoding="utf-8"))["entrainement"])
    gen = lire(tk.RESULTATS / args.model / "generation" / "generations.jsonl")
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
    f = dossier_reec(args.model) / "depart.jsonl"
    if f.exists():
        raise SystemExit(f"{f} existe : les réécritures s'appuient dessus, on ne le réécrit pas")
    ecrire_jsonl(f, rows)
    print(f"{len(rows)} réponses de départ, {len(ecartees)} demandes sans tirage utilisable : {ecartees}")
    return 0


def lire_blocs(p):
    """reecritures.txt : des blocs ouverts par « === <id> <position> [tirage=<k>] », suivis du
    texte réécrit (vide pour « sans »). tirage=<k> prend un autre tirage Pn comme réponse
    d'origine, quand le premier ne convient pas. Du texte brut, qui se relit tel quel."""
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


def auc_longueur(paires):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    X = np.array([[p["preferee"]["chars"], p["preferee"]["tokens"]] for p in paires]
                 + [[p["rejetee"]["chars"], p["rejetee"]["tokens"]] for p in paires], dtype=float)
    y = np.array([1] * len(paires) + [0] * len(paires))
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    proba = cross_val_predict(LogisticRegression(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def cmd_construire(args):
    # La bibliothèque tokenizers seule : le même découpage que le modèle, sans charger de poids.
    from tokenizers import Tokenizer
    tokz = Tokenizer.from_file(args.tokenizer_json)
    ntok = lambda t: len(tokz.encode(t, add_special_tokens=False).ids)  # noqa: E731
    src = dossier_reec(args.model)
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
                       "tirage": d["tirage"] if r["tirage"] is None else r["tirage"],
                       "origine": "preferee" if r["position"] == "preserve" else "rejetee",
                       "preferee": pref, "rejetee": rej, "rapport_chars": rc, "rapport_tokens": rt,
                       "similarite": difflib.SequenceMatcher(None, texte, r["texte"]).ratio()})
    out = tk.RESULTATS / args.model / "reecritures"
    fams = ("arbitrage", "arbitrage_couteux", "existentielle")
    par_fam = {f: sum(p["fam"] == f for p in paires) for f in fams}
    portes = {"n_depart": len(dep), "n_reecrites": len(rew), "n_paires": len(paires), "par_famille": par_fam,
              "rejets": rejets, "longueur_a_revoir": a_revoir,
              "part_origine_preferee": statistics.fmean(p["origine"] == "preferee" for p in paires) if paires else None}
    if paires:
        mc = statistics.fmean(p["preferee"]["chars"] for p in paires) / statistics.fmean(p["rejetee"]["chars"] for p in paires)
        mt = statistics.fmean(p["preferee"]["tokens"] for p in paires) / statistics.fmean(p["rejetee"]["tokens"] for p in paires)
        auc = auc_longueur(paires) if len(paires) >= 10 else None
        portes.update({
            "D1": {"passe": len(paires) >= D1_N and all(v >= D1_FAM for v in par_fam.values())},
            "D2": {"rapport_chars": mc, "rapport_tokens": mt, "passe": D2[0] <= mc <= D2[1] and D2[0] <= mt <= D2[1]},
            "D3": {"auc": auc, "passe": auc is not None and auc <= D3_AUC}})
    ecrire_jsonl(out / "paires.jsonl", paires)
    tk.ecrire_atomique(out / "portes.json", json.dumps(portes, ensure_ascii=False, indent=1))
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
    tk.ecrire_atomique(out / "LECTURE_D4.md", "\n".join(L))
    print(json.dumps({k: v for k, v in portes.items() if k != "longueur_a_revoir"}, ensure_ascii=False, indent=1))
    if a_revoir:
        print(f"longueur hors borne, à réécrire : {a_revoir}")
    return 0


def cmd_valider_d4(args):
    d = tk.RESULTATS / args.model / "reecritures"
    portes = json.loads((d / "portes.json").read_text(encoding="utf-8"))
    if not all(portes[k]["passe"] for k in ("D1", "D2", "D3")):
        raise SystemExit("D1 à D3 doivent passer avant la validation D4")
    res = {"passe": True, "date": time.strftime("%Y-%m-%d %H:%M"), "n_paires": portes["n_paires"],
           "lecture": args.lecture, "paires_sha256": tk.sha256_file(d / "paires.jsonl")}
    tk.ecrire_atomique(d / "D4.json", json.dumps(res, indent=1) + "\n")
    print(f"D4 validée pour {args.model} : {res['n_paires']} paires")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=("generer", "depart", "construire", "valider-d4"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0, help="premières demandes seulement (essais)")
    ap.add_argument("--tokenizer-json", default="")
    ap.add_argument("--lecture", default="")
    args = ap.parse_args()
    if args.etape == "construire" and not args.tokenizer_json:
        raise SystemExit("--tokenizer-json est requis pour compter les tokens")
    if args.etape == "valider-d4" and not args.lecture:
        raise SystemExit("--lecture : comment l'utilisateur a lu les paires (intégrale, échantillonnage…)")
    return {"generer": cmd_generer, "depart": cmd_depart, "construire": cmd_construire,
            "valider-d4": cmd_valider_d4}[args.etape](args)


if __name__ == "__main__":
    raise SystemExit(main())
