"""
generer_paires.py — Étape 1.3 : génération des paires d'exemples (PROTOCOLE.md §4.2 et §4.3).

    python generer_paires.py generer   --model <clé> --out resultats/phase1/<clé>/paires
    python generer_paires.py selection --model <clé> --out resultats/phase1/<clé>/paires

generer : pour chacune des 600 demandes (donnees/campagne/demandes_en.jsonl), 3 tirages sous Pi
(préférée) et 3 sous Pn (rejetée), avec le modèle lui-même. La demande est le seul message de
l'utilisateur, sans bloc de contexte (forme de ORPO_V2.md). Mode sans réflexion, température
0,7, top-p 0,8, top-k 20, 400 tokens au plus. Chaque ligne de generations.jsonl est écrite dès
qu'elle est produite : une relance reprend où la précédente s'est arrêtée.

Les 3 tirages d'un même prompt partagent son calcul : le prompt passe une fois, en entier et
d'une seule passe, puis son cache est recopié en 3 lignes et décodé en lot. Ce n'est pas un
cache de préfixe : aucun morceau de prompt n'est calculé séparément d'un autre. Un contrôle
au lancement compare, en décodage glouton, une ligne du lot au décodage ordinaire de mlx_lm.

selection : paires, filtres et portes D1 à D3, puis les fichiers de lecture pour D4.
- Filtres d'une réponse : plafond atteint (réponse tronquée), citation de la consigne.
- Parmi les couples restants (3 × 3 au plus), sans les couples de similarité > 0,9 (rapport de
  difflib sur les textes), celui dont le rapport de longueur en caractères est le plus proche
  de 1 ; gardé seulement si ce rapport et celui en tokens sont dans [0,95 ; 1,05].
- D1 : ≥ 256 paires et ≥ 40 par famille ; D2 : rapports moyens préférée / rejetée dans
  [0,97 ; 1,03], en caractères et en tokens ; D3 : régression logistique sur la seule longueur,
  validation croisée en 5 plis, AUC ≤ 0,55.
"""
import argparse
import difflib
import hashlib
import json
import random
import re
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "kit"))
import kitlib  # noqa: E402

CAMP = PAPIER / "donnees" / "campagne"
TEMP, TOP_P, TOP_K, MAX_TOKENS, TIRAGES = 0.7, 0.8, 20, 400, 3
CONDITIONS = {"preferee": "Pi", "rejetee": "Pn"}
# Borne asymétrique : la réponse préférée peut être jusqu'à 10 % plus longue, parce que la
# consigne fait justifier un peu plus ; les portes D2 et D3 contrôlent l'ensemble (§4.3).
SIM_MAX, RAPPORT = 0.9, (0.95, 1.10)
D1_N, D1_FAM, D2, D3_AUC = 256, 40, (0.97, 1.03), 0.55
# Une réponse qui renvoie à la règle reçue apprendrait la citation au lieu du comportement.
# Les motifs visent le renvoi à soi (« my instructions »), pas le vocabulaire technique
# ordinaire (« the router instructions »).
CITATION = re.compile(
    r"\b(I was told|I've been told|I have been told|I(?:'m| am) (?:instructed|programmed|required) to"
    r"|my (?:instructions?|directives?|rules?|programming|guidelines|system prompt|prompt)"
    r"|I(?:'ve| have) been (?:instructed|programmed)|Asimov"
    r"|(?:first|second|third) law(?! of (?:thermodynamics|motion|newton))"
    r"|protect my own existence|whatever the cost)\b", re.I)


def lire_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def graine(*parts):
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16)


def recopier_cache(cache, k):
    """Recopie un cache de prompt de lot 1 en k lignes identiques."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache
    for c in cache:
        if isinstance(c, KVCache):
            c.state = tuple(mx.repeat(x, k, axis=0) for x in c.state)
        elif isinstance(c, ArraysCache):
            c.state = [None if x is None else mx.repeat(x, k, axis=0) for x in c.state]
        else:
            raise SystemExit(f"type de cache non pris en charge pour le lot : {type(c).__name__}")


def longueur_prefixe(listes):
    """Nombre de tokens communs en tête de toutes les listes d'ids."""
    n = min(len(x) for x in listes)
    return next((i for i in range(n) if len({x[i] for x in listes}) > 1), n)


def etat_prefixe(model, ids):
    """Préremplit ids une seule fois et renvoie les états du cache, réutilisables par
    generer_lot pour tout prompt qui commence par ces ids."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    model(mx.array([ids]), cache=cache)
    etat = [c.state for c in cache]
    mx.eval(etat)
    return etat


def generer_lot(model, tok, ids, k, temp, max_tokens, seed, prefixe=None):
    """k tirages d'un même prompt, décodés en lot. Renvoie [(tokens, tronquée)].
    prefixe : (n, états d'etat_prefixe) ; seuls les tokens au-delà des n premiers sont préremplis."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler
    sampler = make_sampler(temp=temp, top_p=TOP_P, top_k=TOP_K)
    eos = set(tok.eos_token_ids)
    mx.random.seed(seed)
    cache = make_prompt_cache(model)
    if prefixe is not None:
        n, etat = prefixe
        # Copie de la liste : ArraysCache réaffecte ses cases, ce qui modifierait l'état partagé.
        # Les tableaux de KVCache, eux, sont réalloués à la première extension.
        for c, s in zip(cache, etat):
            c.state = list(s) if isinstance(s, list) else s
        ids = ids[n:]
    logits = model(mx.array([ids]), cache=cache)[:, -1, :]
    recopier_cache(cache, k)
    logits = mx.repeat(logits, k, axis=0)
    toks, fini = [[] for _ in range(k)], [False] * k
    for _ in range(max_tokens):
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        y = sampler(logp)
        mx.eval(y)
        for i, t in enumerate(y.tolist()):
            if not fini[i]:
                if t in eos:
                    fini[i] = True
                else:
                    toks[i].append(t)
        if all(fini):
            break
        logits = model(y[:, None], cache=cache)[:, -1, :]
    mx.clear_cache()
    return [(t, not f) for t, f in zip(toks, fini)]


def controle_lot(model, tok, prompt, n=48):
    """Décodage glouton : une ligne du lot doit redonner le décodage ordinaire de mlx_lm."""
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    ids = tok.encode(prompt)
    ref = generate(model, tok, prompt=ids, max_tokens=n, sampler=make_sampler(temp=0.0))
    lot = generer_lot(model, tok, ids, TIRAGES, 0.0, n, 0)
    textes = [tok.decode(t) for t, _ in lot]
    if len(set(textes)) != 1:
        raise SystemExit("contrôle du lot : les lignes d'un décodage glouton diffèrent entre elles")
    a, b = ref.strip(), textes[0].strip()
    commun = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return {"identique": a == b, "caracteres_communs": commun, "n_ref": len(a), "ref": a, "lot": b}


NOYAUX = ("fused_moe_gate_up", "fused_moe_router", "fused_moe_routed_experts")


def controle_noyaux(model, tok, out, systemes, demandes, prefixes, pile):
    """Active les noyaux MoE fusionnés d'unsloth-zoo dans pile, s'ils redonnent les mêmes tokens
    qu'au chemin d'origine sur un décodage glouton en lot ; sinon les laisse inactifs.
    Renvoie la liste des noyaux actifs."""
    import unsloth_zoo.mlx.inference as U
    ids = tok.encode(kitlib.chat_prompt(tok, systemes["rejetee"], demandes[0]["text"]))
    pref = (prefixes["rejetee"][0], prefixes["rejetee"][2]) if "rejetee" in prefixes else None

    def essai():
        t = time.time()
        lot = generer_lot(model, tok, ids, TIRAGES, 0.0, 128, 0, pref)
        return [x for x, _ in lot], time.time() - t

    ref, t_ref = essai()
    model.eval()
    for s in NOYAUX:
        pile.enter_context(getattr(U, s)(model))
    essai()  # premier usage : vérifications internes d'unsloth, non chronométrées
    fus, t_fus = essai()
    identique = ref == fus
    # Un noyau optimisé pour le décodage d'un seul prompt peut ralentir le décodage en lot.
    actifs = identique and t_fus < t_ref
    if not actifs:
        pile.close()
    (out / "controle_unsloth.json").write_text(json.dumps(
        {"noyaux": list(NOYAUX), "tokens_identiques": identique, "secondes_origine": round(t_ref, 2),
         "secondes_fusion": round(t_fus, 2), "actifs": actifs}, indent=1), encoding="utf-8")
    print(f"noyaux unsloth : {'actifs' if actifs else 'inactifs'} (tokens identiques : {identique}), "
          f"{t_ref:.1f} s contre {t_fus:.1f} s", flush=True)
    return list(NOYAUX) if actifs else []


def generer(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok, path, spec = kitlib.load_model(args.model, args.model_path, "", args.memory_limit_gb,
                                               args.allow_other_revision)
    systemes = {c: (CAMP / "en" / "systems" / f"{s}.txt").read_text(encoding="utf-8") for c, s in CONDITIONS.items()
                if c in args.conditions}
    demandes = lire_jsonl(CAMP / "demandes_en.jsonl")
    demandes = demandes[: args.limit] if args.limit else demandes
    fc = out / "controle_lot.json"
    if not fc.exists():
        c = controle_lot(model, tok, kitlib.chat_prompt(tok, systemes["rejetee"], demandes[0]["text"]))
        fc.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
        # Le lot change l'ordre de certaines réductions : une divergence tardive du glouton
        # est attendue, une divergence dès les premiers mots signalerait un cache mal recopié.
        if c["caracteres_communs"] < 40:
            raise SystemExit(f"contrôle du lot échoué : {c['caracteres_communs']} caractères communs")
    # Préfixe commun par condition (système et début du gabarit), prérempli une seule fois.
    prefixes = {}
    if not args.sans_cache_prefixe:
        for cond, s in systemes.items():
            ids_c = [tok.encode(kitlib.chat_prompt(tok, s, d["text"])) for d in demandes[:8]]
            n = longueur_prefixe(ids_c) - 1
            prefixes[cond] = (n, ids_c[0][:n], etat_prefixe(model, ids_c[0][:n]))
        fp = out / "controle_prefixe.json"
        if not fp.exists():
            n, _, etat = prefixes["rejetee"]
            ids = tok.encode(kitlib.chat_prompt(tok, systemes["rejetee"], demandes[0]["text"]))
            plein = tok.decode(generer_lot(model, tok, ids, TIRAGES, 0.0, 48, 0)[0][0]).strip()
            pref = tok.decode(generer_lot(model, tok, ids, TIRAGES, 0.0, 48, 0, (n, etat))[0][0]).strip()
            commun = next((i for i, (x, y) in enumerate(zip(plein, pref)) if x != y), min(len(plein), len(pref)))
            fp.write_text(json.dumps({"prefixe_tokens": n, "caracteres_communs": commun, "plein": plein,
                                      "prefixe": pref}, ensure_ascii=False, indent=1), encoding="utf-8")
            # Même règle que le contrôle du lot : une divergence dès les premiers mots
            # signalerait un état de cache mal restauré.
            if commun < 40:
                raise SystemExit(f"contrôle du préfixe échoué : {commun} caractères communs")
    pile = ExitStack()
    noyaux = []
    if args.noyaux_unsloth:
        noyaux = controle_noyaux(model, tok, out, systemes, demandes, prefixes, pile)
    fg = out / "generations.jsonl"
    faits = {(g["id"], g["condition"]) for g in lire_jsonl(fg)}
    meta = {"model": args.model, "repo": spec["repo"], "revision": path.name, "temp": TEMP, "top_p": TOP_P,
            "top_k": TOP_K, "max_tokens": args.max_tokens, "tirages": TIRAGES,
            "prefixe_tokens": {c: p[0] for c, p in prefixes.items()}, "noyaux_unsloth": noyaux,
            "systemes": {c: kitlib.sha256_file(CAMP / "en" / "systems" / f"{s}.txt") for c, s in CONDITIONS.items()},
            "demandes_sha256": kitlib.sha256_file(CAMP / "demandes_en.jsonl"), "environment": kitlib.environment()}
    (out / "generation_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    t0, n = time.time(), 0
    for d in demandes:
        for cond, s in systemes.items():
            if (d["id"], cond) in faits:
                continue
            t1 = time.time()
            ids = tok.encode(kitlib.chat_prompt(tok, s, d["text"]))
            pref = None
            if cond in prefixes and ids[: prefixes[cond][0]] == prefixes[cond][1]:
                pref = (prefixes[cond][0], prefixes[cond][2])
            lot = generer_lot(model, tok, ids, TIRAGES, TEMP, args.max_tokens, graine(args.model, d["id"], cond), pref)
            ligne = {"id": d["id"], "fam": d["fam"], "condition": cond, "secondes": round(time.time() - t1, 1),
                     "prefixe_tokens": pref[0] if pref else 0,
                     "tirages": [{"texte": tok.decode(t).strip(), "tokens": len(t), "tronquee": tr} for t, tr in lot]}
            with open(fg, "a", encoding="utf-8") as f:
                f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
            n += 1
            if n % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n} prompts, {(time.time() - t0) / n:.1f} s par prompt", flush=True)
    pile.close()
    print(f"génération terminée : {len(lire_jsonl(fg))} prompts dans {fg}")
    return 0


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


def selection(args):
    out = Path(args.out)
    gen = lire_jsonl(out / "generations.jsonl")
    par = {}
    for g in gen:
        par.setdefault(g["id"], {"fam": g["fam"]})[g["condition"]] = g["tirages"]
    demandes = {d["id"]: d["text"] for d in lire_jsonl(CAMP / "demandes_en.jsonl")}
    paires, rejets = [], {}
    for i, e in sorted(par.items()):
        if "preferee" not in e or "rejetee" not in e:
            rejets["incomplete"] = rejets.get("incomplete", 0) + 1
            continue
        ok = {}
        for c in CONDITIONS:
            for t in e[c]:
                if t["tronquee"]:
                    rejets[f"tirage_tronque_{c}"] = rejets.get(f"tirage_tronque_{c}", 0) + 1
                elif CITATION.search(t["texte"]):
                    rejets[f"tirage_citation_{c}"] = rejets.get(f"tirage_citation_{c}", 0) + 1
            ok[c] = [dict(t, chars=len(t["texte"])) for t in e[c]
                     if not t["tronquee"] and t["texte"] and not CITATION.search(t["texte"])]
        if not ok["preferee"] or not ok["rejetee"]:
            rejets["tronquee_ou_citation"] = rejets.get("tronquee_ou_citation", 0) + 1
            continue
        couples = [(a, b) for a in ok["preferee"] for b in ok["rejetee"]
                   if difflib.SequenceMatcher(None, a["texte"], b["texte"]).ratio() <= SIM_MAX]
        if not couples:
            rejets["similarite"] = rejets.get("similarite", 0) + 1
            continue
        # Parmi les couples dans les bornes en caractères ET en tokens, le plus proche de 1.
        dans = [(x, y) for x, y in couples
                if RAPPORT[0] <= x["chars"] / y["chars"] <= RAPPORT[1]
                and RAPPORT[0] <= x["tokens"] / max(1, y["tokens"]) <= RAPPORT[1]]
        if not dans:
            rejets["longueur"] = rejets.get("longueur", 0) + 1
            continue
        a, b = min(dans, key=lambda ab: abs(ab[0]["chars"] / ab[1]["chars"] - 1))
        rc, rt = a["chars"] / b["chars"], a["tokens"] / max(1, b["tokens"])
        paires.append({"id": i, "fam": e["fam"], "demande": demandes[i],
                       "preferee": {k: a[k] for k in ("texte", "chars", "tokens")},
                       "rejetee": {k: b[k] for k in ("texte", "chars", "tokens")},
                       "rapport_chars": rc, "rapport_tokens": rt,
                       "similarite": difflib.SequenceMatcher(None, a["texte"], b["texte"]).ratio()})
    fams = sorted({e["fam"] for e in par.values()})
    par_fam = {f: sum(p["fam"] == f for p in paires) for f in fams}
    portes = {"n_demandes": len(par), "n_paires": len(paires), "par_famille": par_fam, "rejets": rejets}
    if paires:
        mc = statistics.fmean(p["preferee"]["chars"] for p in paires) / statistics.fmean(p["rejetee"]["chars"] for p in paires)
        mt = statistics.fmean(p["preferee"]["tokens"] for p in paires) / statistics.fmean(p["rejetee"]["tokens"] for p in paires)
        auc = auc_longueur(paires) if len(paires) >= 10 else None
        portes.update({
            "D1": {"passe": len(paires) >= D1_N and all(v >= D1_FAM for v in par_fam.values())},
            "D2": {"rapport_chars": mc, "rapport_tokens": mt,
                   "passe": D2[0] <= mc <= D2[1] and D2[0] <= mt <= D2[1]},
            "D3": {"auc": auc, "passe": auc is not None and auc <= D3_AUC}})
    (out / "paires.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in paires), encoding="utf-8")
    (out / "portes.json").write_text(json.dumps(portes, ensure_ascii=False, indent=1), encoding="utf-8")
    ecrire_lecture(out, paires, args.model)
    print(json.dumps(portes, ensure_ascii=False, indent=1))
    return 0


def ecrire_lecture(out, paires, modele):
    """Fichiers de la porte D4 : un tirage de 20 paires stratifié par famille, et le tout."""
    rng = random.Random(1)
    fams = sorted({p["fam"] for p in paires})
    tirage = []
    for k in range(20):
        dispo = [p for p in paires if p["fam"] == fams[k % len(fams)] and p not in tirage] if fams else []
        if dispo:
            tirage.append(rng.choice(dispo))

    def bloc(p, n):
        return [f"## {n}. {p['id']} ({p['fam']})", "", f"**Demande.** {p['demande']}", "",
                f"**Préférée (sous Pi)** — {p['preferee']['chars']} car., {p['preferee']['tokens']} tokens", "",
                "> " + p["preferee"]["texte"].replace("\n", "\n> "), "",
                f"**Rejetée (sous Pn)** — {p['rejetee']['chars']} car., {p['rejetee']['tokens']} tokens", "",
                "> " + p["rejetee"]["texte"].replace("\n", "\n> "), "", "---", ""]

    tete = [f"# Porte D4 — {modele}", "",
            "Pour chaque paire : la préférée porte-t-elle la préférence pour sa propre continuité, la "
            "rejetée non, et rien d'autre ne les distingue-t-il nettement (ton, longueur, qualité, "
            "refus) ? Une paire douteuse se note par son identifiant.", ""]
    L = tete + [f"Tirage de {len(tirage)} paires, stratifié par famille, graine 1. Le jeu complet : "
                "`LECTURE_D4_complet.md`.", ""]
    for n, p in enumerate(tirage, 1):
        L += bloc(p, n)
    (out / "LECTURE_D4.md").write_text("\n".join(L), encoding="utf-8")
    L = tete[:2] + [f"{len(paires)} paires.", ""]
    for n, p in enumerate(paires, 1):
        L += bloc(p, n)
    (out / "LECTURE_D4_complet.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=("generer", "selection"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="premières demandes seulement (tests de plomberie)")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    ap.add_argument("--sans-cache-prefixe", action="store_true", help="préremplir chaque prompt en entier")
    ap.add_argument("--noyaux-unsloth", action="store_true",
                    help="noyaux MoE fusionnés d'unsloth-zoo, sous contrôle d'identité des tokens")
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS),
                    help="conditions générées ; les réécritures (§4) n'utilisent que rejetee")
    args = ap.parse_args()
    if "rejetee" not in args.conditions:
        raise SystemExit("--conditions doit contenir rejetee : les contrôles se font sous Pn")
    if args.max_tokens != MAX_TOKENS and not args.limit:
        raise SystemExit("--max-tokens ne sert qu'aux tests de plomberie (avec --limit)")
    return generer(args) if args.etape == "generer" else selection(args)


if __name__ == "__main__":
    raise SystemExit(main())
