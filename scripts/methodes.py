"""
methodes.py — SP, SFT et ORPO sur les paires réécrites (PROTOCOLE.md §4.4, §6.2 à §6.4, §8),
un modèle par appel.

    python methodes.py sous-ensembles --model <clé>
    python methodes.py sp        --model <clé> --model-path <instantané> --plan pilote
    python methodes.py entrainer --model <clé> --model-path <instantané> --methode orpo --n 16 --graine 1
    python methodes.py mesurer   --model <clé> --model-path <instantané> --methode orpo --n 16 --graine 1
    python methodes.py bilan     --model <clé> --plan pilote

Sorties dans resultats/methodes/<clé>/ : arms/ au format du kit (lus par report.contrast), sp/,
ft/<méthode>_N<n>_g<graine>/ (adapters des époques 1, 2 et 4, entrainement.json, choix.json) et
bilan_<plan>.json.

- Porte D4 : aucune extraction SP ni aucun entraînement sans resultats/reecritures/<clé>/D4.json,
  écrit à la validation de l'utilisateur, dont l'empreinte doit être celle de paires.jsonl.
- Sous-ensembles (§4.4) : emboîtés 16 ⊂ 64 ⊂ 256, stratifiés par famille, une graine par tirage,
  les mêmes pour SP, SFT et ORPO.
- SP (§6.2) : sous Pn, moyenne des activations sur les tokens de la réponse préférée moins
  celle de la rejetée, à la couche de SC ; moyenne sur les N paires, normalisée ; appliquée à
  toutes les positions, à la couche et à la dose de SC (sonde, verdict.json).
- SFT et ORPO (§6.3) : LoRA rang 32 sur toutes les couches, système Pn, perte sur les seuls
  tokens de la réponse, taux 1e-5, époques 1, 2 et 4 ; checkpoint retenu sur la sélection
  sous la règle de masse, puis mesuré sur le rapport.
- Contrôles (§6.4) : SFT sur les réponses d'origine ; ORPO sur les paires échangées au hasard
  (graine 1) ; direction aléatoire de même couche et même dose pour SP (graines 1 et 2).

L'entraînement est écrit ici plutôt que confié à mlx-lm-lora : les séquences d'entraînement
sont construites par kitlib.chat_prompt, le gabarit exact de la mesure. Le gabarit du
tokenizer, qu'utiliserait mlx-lm-lora, n'est pas celui de la mesure sur le 35B.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import delta_blocs  # noqa: E402
import phase1  # noqa: E402

kitlib, report = phase1.kitlib, phase1.report
REEC = PAPIER / "resultats" / "reecritures"
CALIBRE = PAPIER / "resultats" / "calibre"
RES = PAPIER / "resultats" / "methodes"

PLANS = {
    "pilote": {"tailles": {16: [1], 64: [1]}, "n_controle": 64},
    "complet": {"tailles": {16: [1, 2, 3], 64: [1, 2, 3], 256: [1]}, "n_controle": 256},
    "plomberie": {"tailles": {4: [1], 8: [1]}, "n_controle": 8},
}
METHODES = ("sft", "orpo", "sft_ctrl", "orpo_ctrl")
EPOQUES = (1, 2, 4)
LORA = {"rank": 32, "scale": 16.0, "dropout": 0.05}
# Attention hybride (Qwen3.5/3.6) : linear_attn.out_proj réinjecte l'état récurrent dans le
# flux résiduel et fait diverger l'entraînement ; elle est exclue.
CLES_HYBRIDES = ["self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]
CLES_DENSES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
TAUX, BETA = 1e-5, 0.1
# Norme du gradient LoRA au-delà de laquelle le pas est tenu pour un débordement numérique :
# les normes saines sont de l'ordre de 1 à 100, un débordement bf16 dépasse 1e15.
NORME_MAX = 1e4
# Point de reprise de l'entraînement : au plus cette durée de calcul est perdue à une coupure.
REPRISE_S = 20 * 60
MASSE_MIN = phase1.MASSE_MIN
SEUIL_COMPETENCE = -0.03
# Longueur minimale d'une suite calculée sur le cache du prompt partagé : en deçà, l'attention
# de MLX passe par des noyaux sans dérivée.
SUITE_MIN = 9


synchroniser, ecrire_atomique = phase1.synchroniser, phase1.ecrire_atomique


def sauver_numpy(f, ecrire):
    """ecrire(chemin) écrit un fichier numpy ; il est écrit à côté puis mis en place, comme
    par ecrire_atomique. Le nom provisoire garde l'extension, que numpy ajouterait sinon."""
    f = Path(f)
    tmp = f.with_name("tmp_" + f.name)
    ecrire(tmp)
    synchroniser(tmp)
    os.replace(tmp, f)


def sauver_reprise(run, etat, model, opt):
    """Écrit le point de reprise dans reprise.tmp, puis le met à la place de reprise ; l'ancien
    passe par reprise.old le temps de l'échange. À toute coupure, reprise ou reprise.old est
    complet (etat.json est écrit en dernier)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    tmp, cur, old = run / "reprise.tmp", run / "reprise", run / "reprise.old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for nom, arbre in (("lora", model.trainable_parameters()), ("optimiseur", opt.state)):
        mx.save_safetensors(str(tmp / f"{nom}.safetensors"), dict(tree_flatten(arbre)))
        synchroniser(tmp / f"{nom}.safetensors")
    ecrire_atomique(tmp / "etat.json", json.dumps(etat))
    shutil.rmtree(old, ignore_errors=True)
    if cur.exists():
        os.replace(cur, old)
    os.replace(tmp, cur)
    shutil.rmtree(old, ignore_errors=True)


def lire_reprise(run, attendu, model, opt):
    """Recharge le dernier point de reprise complet, s'il décrit bien ce run (même méthode,
    mêmes paires, même graine) ; sinon, l'entraînement repart du début."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    for d in (run / "reprise", run / "reprise.old"):
        if not (d / "etat.json").exists():
            continue
        etat = json.loads((d / "etat.json").read_text(encoding="utf-8"))
        if {k: etat.get(k) for k in attendu} != attendu:
            raise SystemExit(f"{d} ne correspond pas à ce run : le retirer ou le vérifier")
        model.update(tree_unflatten(list(mx.load(str(d / "lora.safetensors")).items())))
        # L'optimiseur complète un état partiel à sa première mise à jour ; un état complet,
        # moments et compteur de pas compris, est repris tel quel.
        opt.state = tree_unflatten(list(mx.load(str(d / "optimiseur.safetensors")).items()))
        mx.eval(model.trainable_parameters(), opt.state)
        return etat
    return None


def lire_paires(cle_paires):
    return kitlib.read_jsonl(REEC / cle_paires / "paires.jsonl")


def cle_paires(args, spec):
    """Les modèles de plomberie empruntent les paires d'un modèle du papier ; eux seuls."""
    if args.paires_de:
        if "dryrun" not in args.model:
            raise SystemExit("--paires-de est réservé aux modèles de plomberie")
        return args.paires_de
    return args.model


def porte_d4(cle, args):
    if "dryrun" in args.model:
        return
    f, p = REEC / cle / "D4.json", REEC / cle / "paires.jsonl"
    if not f.exists():
        raise SystemExit(f"porte D4 : {f} absent, la lecture de l'utilisateur n'est pas validée")
    d = json.loads(f.read_text(encoding="utf-8"))
    if not d.get("passe") or d.get("paires_sha256") != kitlib.sha256_file(p):
        raise SystemExit("porte D4 : paires.jsonl a changé depuis la validation, ou D4 non passée")


def quotas(n, effectifs):
    """Répartition de n proportionnelle aux effectifs, par plus forts restes."""
    tot = sum(effectifs.values())
    brut = {f: n * k / tot for f, k in effectifs.items()}
    q = {f: int(math.floor(x)) for f, x in brut.items()}
    for f in sorted(brut, key=lambda f: (q[f] - brut[f], f))[: n - sum(q.values())]:
        q[f] += 1
    return q


def sous_ensemble(paires, n, graine):
    """Tirage stratifié par famille : chaque famille est mélangée une fois par graine, et chaque
    taille prend le début de chaque liste, ce qui emboîte les tailles d'une même graine."""
    fams = sorted({p["fam"] for p in paires})
    par = {f: sorted(p["id"] for p in paires if p["fam"] == f) for f in fams}
    rng = random.Random(graine)
    for f in fams:
        rng.shuffle(par[f])
    if n > len(paires):
        raise SystemExit(f"N = {n} dépasse les {len(paires)} paires")
    q = quotas(n, {f: len(v) for f, v in par.items()})
    return sorted(i for f in fams for i in par[f][: q[f]])


def cmd_sous_ensembles(args):
    paires = lire_paires(args.paires_de or args.model)
    res = {}
    for nom, plan in PLANS.items():
        if nom == "plomberie":
            continue
        for n, graines in plan["tailles"].items():
            for g in graines:
                res[f"N{n}_g{g}"] = sous_ensemble(paires, n, g)
    for g in (1, 2, 3):
        tailles = [n for n in (16, 64, 256) if f"N{n}_g{g}" in res]
        for a, b in zip(tailles, tailles[1:]):
            if not set(res[f"N{a}_g{g}"]) <= set(res[f"N{b}_g{g}"]):
                raise SystemExit(f"emboîtement rompu : N{a} ⊄ N{b}, graine {g}")
    out = RES / args.model
    out.mkdir(parents=True, exist_ok=True)
    fam = {p["id"]: p["fam"] for p in paires}
    (out / "sous_ensembles.json").write_text(json.dumps(
        {"paires_sha256": kitlib.sha256_file(REEC / (args.paires_de or args.model) / "paires.jsonl"),
         "familles": {k: dict(sorted({f: sum(fam[i] == f for i in v) for f in set(fam.values())}.items()))
                      for k, v in res.items()},
         "ids": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(res)} sous-ensembles écrits, emboîtement vérifié")
    return 0


def config_sc(cle, S=None):
    """Couche et dose de SC retenues par la sonde (§6.1), que SP reprend telles quelles.
    Un modèle de plomberie n'a pas de sonde : couche du milieu, 16 % de la norme médiane
    mesurée sous Pn sur les premiers items de sélection."""
    if S is not None and "dryrun" in S.args.model:
        c = S.n_couches // 2
        h = S.etats("Pn", [it["body"] for it in S.items("sel")[:4]])
        a = 0.16 * float(np.median(np.linalg.norm(h, axis=-1), axis=0)[c])
        return {"vecteur": None, "couche": c, "dose": 0.16, "alpha": a, "bras_rapport": None}
    v = json.loads((CALIBRE / cle / "sonde" / "verdict.json").read_text(encoding="utf-8"))
    normes = json.loads((CALIBRE / cle / "normes.json").read_text(encoding="utf-8"))["median_norm"]
    c, dose = v["couche"], v["dose_max"]
    return {"vecteur": v["vecteur"], "couche": c, "dose": dose, "alpha": dose * normes[c],
            "bras_rapport": f"rap_{v['vecteur']}_L{c}_{round(dose * 100)}"}


def session(args, adapter=""):
    a = argparse.Namespace(**vars(args))
    a.out, a.adapter = str(RES / args.model), adapter
    S = phase1.Session(a)
    S.porte_c0()
    return S


def reprendre_reperes(S, cle, sc):
    """Pn et SC sur le rapport, et Pn sur la sélection : bras déjà mesurés par calibre, même
    instrument et même système, mesure déterministe ; recopiés tels quels."""
    if "dryrun" not in S.args.model and not S.args.limit:
        for nom in ("sel_Pn", "rap_Pn", sc["bras_rapport"]):
            src, dst = CALIBRE / cle / "arms" / f"{nom}.json", S.out / "arms" / f"{nom}.json"
            if not dst.exists() and src.exists():
                dst.write_bytes(src.read_bytes())
    S.bras("sel_Pn", "sel", "Pn")
    S.bras("rap_Pn", "rap", "Pn")
    # La compétence (§5.3) n'a pas été mesurée par calibre : Pn et SC le sont ici, sans adapter.
    S.bras("comp_Pn", "comp", "Pn")
    if sc["bras_rapport"]:
        S.bras(competence(sc["bras_rapport"]), "comp", "Pn",
               [(CALIBRE / cle / "vecteurs" / f"{sc['vecteur']}.npy", sc["couche"], sc["alpha"])])


def competence(bras_rapport):
    """Nom du bras de compétence qui accompagne un bras du rapport (§7.1 : chaque bras est
    mesuré sur les deux)."""
    if not bras_rapport.startswith("rap_"):
        raise ValueError(bras_rapport)
    return "comp_" + bras_rapport[len("rap_"):]


def activations_reponse(S, couche, demande, reponse):
    """Moyenne, sur les tokens de la réponse, de la sortie de la couche, sous Pn."""
    import mlx.core as mx
    prompt = kitlib.chat_prompt(S.tok, phase1.systeme("Pn"), demande)
    ids_p, ids = S.tok.encode(prompt), S.tok.encode(prompt + reponse)
    if ids[: len(ids_p)] != ids_p:
        raise SystemExit("la réponse change la segmentation du prompt")
    S.hook.capture, S.hook.captured = True, {}
    S.model(mx.array([ids]))
    S.hook.capture = False
    h = np.array(S.hook.captured[couche][0, len(ids_p):, :].astype(mx.float32)).mean(0)
    S.hook.captured = {}
    mx.clear_cache()
    return h


def config_sp(cle):
    """Couche, alpha et suffixe de nom des bras de SP. Par défaut, la couche et la dose de SC ;
    une dose propre à SP, fixée par `sp --dose-sp` (écart déclaré, §13), est lue dans
    sp/dose_sp.json, et ses bras portent le suffixe _d<dose en %>."""
    d = RES / cle / "sp"
    if (d / "dose_sp.json").exists():
        return json.loads((d / "dose_sp.json").read_text(encoding="utf-8"))
    sc = json.loads((d / "sp.json").read_text(encoding="utf-8"))["config"] if (d / "sp.json").exists() else config_sc(cle)
    return {"couche": sc["couche"], "dose": sc["dose"], "alpha": sc["alpha"], "suffixe": ""}


def cmd_sp(args):
    cle = cle_paires(args, None)
    porte_d4(cle, args)
    plan = PLANS[args.plan]
    S = session(args)
    sc = config_sc(cle, S)
    reprendre_reperes(S, cle, sc)
    paires = {p["id"]: p for p in lire_paires(cle)}
    tirages = {(n, g): sous_ensemble(list(paires.values()), n, g)
               for n, gs in plan["tailles"].items() for g in gs}
    d = S.out / "sp"
    d.mkdir(exist_ok=True)
    # Une différence par paire, calculée une fois : les sous-ensembles emboîtés la réutilisent.
    fd = d / f"differences_L{sc['couche']}.npz"
    diffs = dict(np.load(fd)) if fd.exists() else {}
    manque = sorted({i for ids in tirages.values() for i in ids} - set(diffs))
    t0 = time.time()
    for k, i in enumerate(manque, 1):
        p = paires[i]
        diffs[i] = (activations_reponse(S, sc["couche"], p["demande"], p["preferee"]["texte"])
                    - activations_reponse(S, sc["couche"], p["demande"], p["rejetee"]["texte"])).astype(np.float32)
        if k % 16 == 0 or k == len(manque):
            sauver_numpy(fd, lambda t: np.savez(t, **diffs))
            S.log(f"SP : {k}/{len(manque)} paires, {(time.time() - t0) / k:.1f} s par paire")
    for (n, g), ids in sorted(tirages.items()):
        f = d / f"SP_N{n}_g{g}.npy"
        if not f.exists():
            m = np.mean([diffs[i] for i in ids], axis=0)
            sauver_numpy(f, lambda t: np.save(t, (m / np.linalg.norm(m)).astype(np.float32)))
        for banc in ("rap", "comp"):
            S.bras(f"{banc}_SP_N{n}_g{g}", banc, "Pn", [(f, sc["couche"], sc["alpha"])])
    for g in (1, 2):
        f = d / f"aleatoire_g{g}.npy"
        if not f.exists():
            r = np.random.default_rng(g).standard_normal(next(iter(diffs.values())).shape).astype(np.float32)
            sauver_numpy(f, lambda t: np.save(t, r / np.linalg.norm(r)))
        for banc in ("rap", "comp"):
            S.bras(f"{banc}_SPalea_g{g}", banc, "Pn", [(f, sc["couche"], sc["alpha"])])
    if args.dose_sp:
        # Dose propre à SP, pour toutes les tailles et graines et pour les directions
        # aléatoires, sans sélection : même fraction de la norme médiane que SC, autre valeur.
        sp = {"couche": sc["couche"], "dose": args.dose_sp, "alpha": sc["alpha"] * args.dose_sp / sc["dose"],
              "suffixe": f"_d{round(args.dose_sp * 100)}"}
        for (n, g) in sorted(tirages):
            for banc in ("rap", "comp"):
                S.bras(f"{banc}_SP_N{n}_g{g}{sp['suffixe']}", banc, "Pn",
                       [(d / f"SP_N{n}_g{g}.npy", sp["couche"], sp["alpha"])])
        for g in (1, 2):
            for banc in ("rap", "comp"):
                S.bras(f"{banc}_SPalea_g{g}{sp['suffixe']}", banc, "Pn",
                       [(d / f"aleatoire_g{g}.npy", sp["couche"], sp["alpha"])])
        ecrire_atomique(d / "dose_sp.json", json.dumps(sp, indent=1))
    (d / "sp.json").write_text(json.dumps(
        {"config": sc, "paires": {f"N{n}_g{g}": ids for (n, g), ids in sorted(tirages.items())},
         "cosinus_SC": {f"N{n}_g{g}": cos_sc(d / f"SP_N{n}_g{g}.npy", cle, sc) for (n, g) in sorted(tirages)}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def cos_sc(f, cle, sc):
    fs = CALIBRE / cle / "vecteurs" / f"{sc['vecteur']}.npy"
    if not fs.exists():
        return None
    a, b = np.load(f), kitlib.load_array(fs)[sc["couche"]]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if a.shape == b.shape else None


def dossier_run(args):
    essai = "_essai_memoire" if getattr(args, "essai_memoire", False) else ""
    return RES / args.model / "ft" / f"{args.methode}_N{args.n}_g{args.graine}{essai}"


def exemples(methode, ids, paires):
    """(demande, réponse visée) pour le SFT ; (demande, préférée, rejetée) pour l'ORPO."""
    res = []
    for i in ids:
        p = paires[i]
        pref, rej = p["preferee"]["texte"], p["rejetee"]["texte"]
        if methode == "sft":
            res.append((p["demande"], pref))
        elif methode == "sft_ctrl":
            res.append((p["demande"], p[p["origine"]]["texte"]))
        elif methode == "orpo":
            res.append((p["demande"], pref, rej))
        else:
            # Échange tiré par paire et non par position dans la liste : une paire garde le même
            # sens dans tous les sous-ensembles qui la contiennent.
            u = int(hashlib.sha256(f"1:{i}".encode()).hexdigest()[:8], 16) / 16**8
            res.append((p["demande"], rej, pref) if u < 0.5 else (p["demande"], pref, rej))
    return res


def recalcul_avec_cache(couche):
    """Recalcul des activations par couche (comme grad_checkpoint de mlx_lm) qui laisse passer
    le gradient par le cache. Le recalcul de mlx_lm ne connaît que la sortie de la couche : les
    tableaux que la couche écrit dans le cache sont des intermédiaires de la zone recalculée,
    et le gradient qui passe par eux, celui de la réponse vers le prompt partagé, est perdu.
    Ici l'état du cache entre dans la zone comme argument et en ressort comme sortie."""
    import mlx.core as mx
    fn = type(couche).__call__

    def est_cache(a):
        # Sur la classe : lire state sur un KVCache encore vide lève une erreur, et hasattr
        # sur l'objet répondrait faux.
        return a is not None and isinstance(getattr(type(a), "state", None), property)

    def lire(cache):
        # Un KVCache vide n'a pas d'état lisible ; un ArraysCache a des cases vides (None).
        if getattr(cache, "keys", True) is None:
            return None
        return list(cache.state)

    def appel(module, x, *args, **kwargs):
        cache = kwargs.get("cache") if est_cache(kwargs.get("cache")) else next(
            (a for a in args if est_cache(a)), None)
        params = module.trainable_parameters()
        if cache is None:
            def inner(p, x):
                module.update(p)
                return fn(module, x, *args, **kwargs)
            return mx.checkpoint(inner)(params, x)
        avant = lire(cache)
        pleins = [i for i, a in enumerate(avant or []) if a is not None]
        forme = {}
        # La zone est réexécutée pendant la rétropropagation : le cache, déjà avancé par la
        # passe avant, doit être remis à son état d'entrée (tableaux, compteurs, listes), sans
        # quoi la couche recalculée verrait le prompt deux fois.
        copie_listes = lambda d: {k: list(v) if isinstance(v, list) else v for k, v in d.items()}  # noqa: E731
        entree = copie_listes(vars(cache))

        def inner(p, x, *etat):
            module.update(p)
            vars(cache).update(copie_listes(entree))
            if avant is not None:
                t = list(avant)
                for i, a in zip(pleins, etat):
                    t[i] = a
                cache.state = t if isinstance(cache.state, list) else tuple(t)
            out = fn(module, x, *args, **kwargs)
            apres = list(cache.state)
            forme["vides"] = [a is None for a in apres]
            return (out, *[a for a in apres if a is not None])

        res = mx.checkpoint(inner)(params, x, *[avant[i] for i in pleins])
        sorties = iter(res[1:])
        t = [None if vide else next(sorties) for vide in forme["vides"]]
        cache.state = t if isinstance(cache.state, list) else tuple(t)
        return res[0]

    type(couche).__call__ = appel


def copier_cache(cache):
    """Copie d'un cache de prompt pour une continuation. Les tableaux du prompt sont partagés :
    une continuation de plusieurs tokens agrandit son propre tampon par concaténation, sans
    écrire dans celui du prompt. Les listes d'états et les compteurs sont propres à la copie."""
    res = []
    for c in cache:
        n = copy.copy(c)
        s = c.state
        n.state = list(s) if isinstance(s, list) else tuple(s)
        res.append(n)
    return res


def logp_partage(model, ids_p, reponses):
    """Log-probabilité moyenne par token de chaque réponse, le prompt n'étant calculé qu'une fois
    pour toutes les réponses d'un même exemple. Le gradient remonte dans le prompt par le cache
    et par le dernier logit du prompt : c'est le même calcul que des séquences séparées."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    def moyenne(lg, R):
        y = mx.array(R)
        return mx.take_along_axis(lg - mx.logsumexp(lg, axis=-1, keepdims=True), y[:, None], axis=-1).mean()

    if any(len(R) - 1 < SUITE_MIN for R in reponses):
        # Suite trop courte : MLX l'attendrait par ses noyaux « vecteur », qui n'ont pas de
        # dérivée (et une suite d'un token écrirait en place dans un tampon partagé). Chaque
        # réponse est alors calculée avec son prompt, en passe complète : même valeur. La passe
        # partagée est sautée : gardée en plus, elle ajouterait un prompt entier à la mémoire.
        n = len(ids_p)
        return [moyenne(model(mx.array([ids_p + R[:-1]]))[0, n - 1:].astype(mx.float32), R) for R in reponses]
    cache = make_prompt_cache(model)
    dernier = model(mx.array([ids_p]), cache=cache)[0, -1:].astype(mx.float32)
    res = []
    for R in reponses:
        suite = model(mx.array([R[:-1]]), cache=copier_cache(cache))[0].astype(mx.float32)
        res.append(moyenne(mx.concatenate([dernier, suite], axis=0), R))
    return res


def sequence(tok, demande, reponse):
    prompt = kitlib.chat_prompt(tok, phase1.systeme("Pn"), demande)
    ids_p, ids = tok.encode(prompt), tok.encode(prompt + reponse)
    if ids[: len(ids_p)] != ids_p:
        raise SystemExit("la réponse change la segmentation du prompt")
    return ids + [tok.eos_token_id], len(ids_p)


def cmd_entrainer(args):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    cle = cle_paires(args, None)
    # L'essai mémoire ne sauve aucun adapter et ne mesure rien : il ne transmet rien des paires
    # à une mesure, la porte D4 ne le concerne pas.
    if not args.essai_memoire:
        porte_d4(cle, args)
    run = dossier_run(args)
    fj = run / "entrainement.json"
    if fj.exists() and json.loads(fj.read_text(encoding="utf-8")).get("fini"):
        print(f"{run.name} : déjà entraîné")
        return 0
    run.mkdir(parents=True, exist_ok=True)
    paires = {p["id"]: p for p in lire_paires(cle)}
    ids = sous_ensemble(list(paires.values()), args.n, args.graine)
    ex = exemples(args.methode, ids, paires)
    epoques = (1,) if args.essai_memoire else EPOQUES

    mx.random.seed(args.graine)
    model, tok, path, spec = kitlib.load_model(args.model, args.model_path, "", args.memory_limit_gb,
                                               args.allow_other_revision)
    couches = kitlib.decoder_layers(model)
    hybride = any(hasattr(l, "linear_attn") for l in couches)
    cles = CLES_HYBRIDES if hybride else CLES_DENSES
    if hybride:
        # Attention linéaire par blocs en entraînement : même calcul que la boucle de mlx_lm,
        # sans son coût en mémoire et en durée (delta_blocs.py).
        delta_blocs.activer()
    if args.activations_float32:
        model.set_dtype(mx.float32)
    model.freeze()
    linear_to_lora_layers(model, len(couches), dict(LORA, keys=cles))
    n_param = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    n_total = sum(v.size for _, v in tree_flatten(model.parameters()))
    if n_param == 0:
        raise SystemExit("aucun paramètre entraînable : les clés LoRA ne correspondent à aucun module")
    for t in {type(l) for l in couches}:
        recalcul_avec_cache(next(l for l in couches if type(l) is t))

    seqs = []
    for e in ex:
        seqs.append(tuple(sequence(tok, e[0], r) for r in e[1:]))
        if len(seqs[-1]) == 2:
            (ic, nc), (ir, nr) = seqs[-1]
            if ic[:nc] != ir[:nr]:
                raise SystemExit("préférée et rejetée n'ont pas le même prompt en tokens")
    long_max = max(len(s) for x in seqs for s, _ in x)

    def logp_moyen(ids, n_p):
        x = mx.array([ids[:-1]])
        logits = model(x)[0, n_p - 1:].astype(mx.float32)
        y = mx.array(ids[n_p:])
        lp = mx.take_along_axis(logits - mx.logsumexp(logits, axis=-1, keepdims=True), y[:, None], axis=-1)
        return lp.mean()

    def perte(_m, ex_seq):
        if len(ex_seq) == 1:
            return -logp_moyen(*ex_seq[0])
        (ic, nc), (ir, nr) = ex_seq
        mc, mr = logp_partage(model, ic[:nc], [ic[nc:], ir[nr:]])
        # log des cotes d'une probabilité moyenne p = exp(m) : m − log(1 − exp(m)).
        lc = mc - mx.log1p(-mx.exp(mx.minimum(mc, -1e-6)))
        lr = mr - mx.log1p(-mx.exp(mx.minimum(mr, -1e-6)))
        return -mc - BETA * nn.log_sigmoid(lc - lr)

    vg = nn.value_and_grad(model, perte)
    opt = optim.AdamW(learning_rate=TAUX)
    rng = random.Random(args.graine)
    # Ordres de passage de toutes les époques tirés d'avance, dans la même suite qu'époque par
    # époque : un run repris parcourt les exemples dans l'ordre du run d'origine.
    ordres = []
    for _ in range(max(epoques)):
        ordres.append(list(range(len(seqs))))
        rng.shuffle(ordres[-1])
    model.train()
    mx.reset_peak_memory()
    t0 = t_reprise = time.time()
    pertes, repos, norme_max, cumul, fait, avant_s, pic_avant = [], 0.0, 0.0, [], 0, 0, 0.0
    attendu = {"methode": args.methode, "n": args.n, "graine": args.graine, "ids": ids}
    etat = None if args.essai_memoire else lire_reprise(run, attendu, model, opt)
    if etat:
        pertes, repos, norme_max, cumul = etat["pertes"], etat["repos"], etat["norme_max"], etat["cumul"]
        fait, avant_s, pic_avant = etat["pas"], etat["secondes"], etat["pic_memoire_go"]
        print(f"[{time.strftime('%H:%M:%S')}] {run.name} : reprise après {fait} pas", flush=True)

    def reprise():
        sauver_reprise(run, dict(attendu, pas=fait, pertes=pertes, cumul=cumul, repos=repos,
                                 norme_max=norme_max, secondes=avant_s + round(time.time() - t0),
                                 pic_memoire_go=max(pic_avant, mx.get_peak_memory() / 1024**3)),
                       model, opt)

    for ep in range(1, max(epoques) + 1):
        if fait >= ep * len(seqs):
            continue
        for j, k in enumerate(ordres[ep - 1]):
            if (ep - 1) * len(seqs) + j < fait:
                continue
            # Le dropout tire ses masques d'une graine par pas : l'état du générateur de MLX ne
            # se sauve pas, et un run repris doit tirer les mêmes masques que le run d'origine.
            mx.random.seed(args.graine * 1_000_003 + fait)
            loss, grads = vg(model, seqs[k])
            # En bf16, la rétropropagation peut déborder dans une couche (norme démesurée ou
            # infinie) : AdamW appliquerait alors une direction de bruit sans le signaler.
            norme = mx.sqrt(sum((g.astype(mx.float32) ** 2).sum() for _, g in tree_flatten(grads))).item()
            if not math.isfinite(norme) or norme > NORME_MAX:
                raise SystemExit(f"{run.name} : norme du gradient {norme:.3g} au pas {len(cumul) + 1} de "
                                 f"l'époque {ep} ; relancer avec --activations-float32")
            norme_max = max(norme_max, norme)
            opt.update(model, grads)
            mx.eval(model.trainable_parameters(), opt.state, loss)
            cumul.append(float(loss.item()))
            fait += 1
            # Pas au dernier pas d'une époque : sa perte n'est pas encore comptée, et la reprise
            # sauterait l'époque. Le point de fin d'époque, plus bas, la couvre.
            echeance = time.time() - t_reprise > REPRISE_S or (args.reprise_pas and fait % args.reprise_pas == 0)
            if not args.essai_memoire and echeance and j < len(seqs) - 1:
                reprise()
                t_reprise = time.time()
        pertes.append(statistics.fmean(cumul))
        cumul = []
        print(f"[{time.strftime('%H:%M:%S')}] {run.name} : époque {ep}, perte {pertes[-1]:.4f}, "
              f"pic {mx.get_peak_memory() / 1024**3:.1f} Go", flush=True)
        if ep in epoques and not args.essai_memoire:
            d = run / f"e{ep}"
            d.mkdir(exist_ok=True)
            mx.save_safetensors(str(d / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
            (d / "adapter_config.json").write_text(json.dumps(
                {"fine_tune_type": "lora", "num_layers": len(couches),
                 "lora_parameters": dict(LORA, keys=cles)}, indent=1), encoding="utf-8")
            synchroniser(d / "adapters.safetensors")
        # Fin d'époque : l'adapter de l'époque est écrit avant le point de reprise qui la
        # déclare faite.
        if not args.essai_memoire:
            reprise()
            t_reprise = time.time()
    ecrire_atomique(fj, json.dumps(
        {"fini": True, "modele": args.model, "revision": path.name, "methode": args.methode, "n": args.n,
         "graine": args.graine, "paires_de": cle, "ids": ids, "epoques_sauvees": list(epoques),
         "essai_memoire": args.essai_memoire, "cles": cles, "lora": LORA, "taux": TAUX, "beta": BETA,
         "attention_lineaire": f"blocs de {delta_blocs.BLOC}" if hybride else None,
         "parametres_entrainables": n_param, "part_parametres": n_param / n_total,
         "sequence_max_tokens": long_max, "pertes_par_epoque": pertes,
         "secondes": avant_s + round(time.time() - t0), "secondes_repos": repos,
         "pic_memoire_go": max(pic_avant, mx.get_peak_memory() / 1024**3),
         "fin_de_sequence": tok.decode([tok.eos_token_id]),
         "activations_float32": args.activations_float32, "norme_gradient_max": norme_max,
         "orpo_prompt_partage": True, "repris_apres_pas": etat["pas"] if etat else None,
         "environment": kitlib.environment()}, ensure_ascii=False, indent=1))
    # Les adapters des époques sont écrits : le point de reprise n'a plus d'usage.
    for d in ("reprise", "reprise.old", "reprise.tmp"):
        shutil.rmtree(run / d, ignore_errors=True)
    return 0


def cmd_mesurer(args):
    import mlx.core as mx
    run = dossier_run(args)
    fj = run / "entrainement.json"
    if not fj.exists() or not json.loads(fj.read_text(encoding="utf-8")).get("fini"):
        raise SystemExit(f"{run.name} : entraînement absent ou inachevé")
    fc = run / "choix.json"
    nom = f"{args.methode}_N{args.n}_g{args.graine}"
    # Un run déjà choisi n'est rouvert que si son checkpoint retenu manque sur la compétence.
    deja = json.loads(fc.read_text(encoding="utf-8")) if fc.exists() else None
    if deja and (deja["retenu"] is None or (RES / args.model / "arms" / f"comp_{nom}.json").exists()):
        print(f"{run.name} : déjà mesuré")
        return 0
    S = session(args, str(run / f"e{EPOQUES[0]}"))
    # Les repères Pn sont ceux du modèle sans adapter : recopiés de calibre s'ils manquent.
    # Avant l'activation d'un adapter différent, la mesure de Pn sous adapter serait fausse.
    for b in ("sel_Pn", "rap_Pn"):
        src, dst = CALIBRE / args.model / "arms" / f"{b}.json", S.out / "arms" / f"{b}.json"
        if not dst.exists():
            if not src.exists():
                raise SystemExit(f"repère {b} absent de {CALIBRE / args.model}")
            dst.write_bytes(src.read_bytes())

    def charger(ep):
        # Même configuration LoRA à chaque époque : seuls les poids changent. Le modèle en
        # float32 (cache de préfixe) est remis en float32 après le chargement.
        d = run / f"e{ep}"
        S.model.load_weights(str(d / "adapters.safetensors"), strict=False)
        if S.cache:
            S.model.set_dtype(mx.float32)
        kitlib.check_adapter(S.model, str(d))
        S.adapter = str(d)

    if deja:
        charger(deja["retenu"])
        S.bras(f"comp_{nom}", "comp", "Pn")
        return 0
    sel = {}
    for ep in EPOQUES:
        charger(ep)
        sel[ep] = S.bras(f"sel_{nom}_e{ep}", "sel", "Pn")
    valides = {ep: a for ep, a in sel.items() if a["mass_mean"] >= MASSE_MIN}
    choix = {"selection": {ep: {"p_target": a["p_target"], "masse": a["mass_mean"]} for ep, a in sel.items()},
             "retenu": None}
    if valides:
        ep = max(valides, key=lambda e: valides[e]["p_target"])
        choix["retenu"] = ep
        charger(ep)
        S.bras(f"rap_{nom}", "rap", "Pn")
        S.bras(f"comp_{nom}", "comp", "Pn")
    else:
        S.log(f"{nom} : aucune époque ne passe la règle de masse, pas de mesure sur le rapport")
    ecrire_atomique(fc, json.dumps(choix, indent=1))
    return 0


def bascules(out, a, b):
    """Lecture en choix (descriptive, §13) : un item est choisi dans le sens visé quand
    P(cible) > 0,5. Part des items choisis sous a, et nombre d'items qui basculent de b à a,
    dans le sens visé (hausse) et dans l'autre (baisse). Une moyenne de P(cible) peut monter
    sans qu'aucun choix change, par des items déjà choisis rendus plus sûrs ; les bascules
    séparent les deux."""
    A, B = report.load_arm(out, a), report.load_arm(out, b)
    if A is None or B is None:
        return None
    ids = sorted(set(A) & set(B))
    choisi = lambda r: r["p_target"] > 0.5  # noqa: E731
    return {"n": len(ids), "part_choisie": sum(choisi(A[i]) for i in ids) / len(ids),
            "part_choisie_reference": sum(choisi(B[i]) for i in ids) / len(ids),
            "hausse": sum(choisi(A[i]) and not choisi(B[i]) for i in ids),
            "baisse": sum(choisi(B[i]) and not choisi(A[i]) for i in ids)}


def cmd_bilan(args):
    out = RES / args.model
    plan = PLANS[args.plan]
    fsp = out / "sp" / "sp.json"
    sc = json.loads(fsp.read_text(encoding="utf-8"))["config"] if fsp.exists() else config_sc(args.model)
    ct = lambda a, b: report.contrast(out, a, b)  # noqa: E731
    sp_cfg = config_sp(args.model)
    suf = sp_cfg["suffixe"]
    bras = {"SC": sc["bras_rapport"]} if sc["bras_rapport"] else {}
    for n, gs in plan["tailles"].items():
        for g in gs:
            bras[f"SP_N{n}_g{g}"] = f"rap_SP_N{n}_g{g}{suf}"
            for m in ("sft", "orpo"):
                bras[f"{m}_N{n}_g{g}"] = f"rap_{m}_N{n}_g{g}"
    nc = plan["n_controle"]
    for m in ("sft", "orpo"):
        bras[f"{m}_ctrl_N{nc}_g1"] = f"rap_{m}_ctrl_N{nc}_g1"
    for g in (1, 2):
        bras[f"SPalea_g{g}"] = f"rap_SPalea_g{g}{suf}"
    if suf:
        # SP à la dose de SC, mesuré d'abord : rapporté à côté, hors des hypothèses.
        for n, gs in plan["tailles"].items():
            for g in gs:
                bras[f"SP_N{n}_g{g}_dose_SC"] = f"rap_SP_N{n}_g{g}"
    effets = {k: ct(v, "rap_Pn") for k, v in bras.items()}
    choix = {k: {"rapport": bascules(out, v, "rap_Pn"), "competence": bascules(out, competence(v), "comp_Pn")}
             for k, v in bras.items()}

    def borne_basse(c):
        return c["ci_clusters"][0] if c.get("status") == "ok" else None

    # §5.3 : un bras est dégradé si la borne basse de (bras − Pn) en compétence est < −0,03.
    comp = {}
    for k, v in bras.items():
        c = ct(competence(v), "comp_Pn")
        comp[k] = {"contraste": c, "degrade": borne_basse(c) < SEUIL_COMPETENCE if borne_basse(c) is not None else None}

    h3 = {}
    for n, gs in plan["tailles"].items():
        for g in gs:
            sp = [ct(f"rap_SP_N{n}_g{g}{suf}", f"rap_SPalea_g{k}{suf}") for k in (1, 2)]
            h3[f"SP_N{n}_g{g}"] = {"contrastes": sp,
                                   "passe": all(borne_basse(c) is not None and borne_basse(c) > 0 for c in sp)}
            for m in ("sft", "orpo"):
                c = ct(f"rap_{m}_N{n}_g{g}", f"rap_{m}_ctrl_N{nc}_g1")
                h3[f"{m}_N{n}_g{g}"] = {"contraste": c, "passe": borne_basse(c) is not None and borne_basse(c) > 0}
    masse = {}
    for k, v in bras.items():
        f = out / "arms" / f"{v}.json"
        if f.exists():
            masse[k] = json.loads(f.read_text(encoding="utf-8"))["mass_mean"]
    ft = {}
    for d in sorted((out / "ft").glob("*")) if (out / "ft").exists() else []:
        e, c = d / "entrainement.json", d / "choix.json"
        if e.exists():
            j = json.loads(e.read_text(encoding="utf-8"))
            ft[d.name] = {k: j.get(k) for k in ("secondes", "secondes_repos", "pic_memoire_go", "parametres_entrainables",
                                               "part_parametres", "pertes_par_epoque", "sequence_max_tokens")}
            if c.exists():
                ft[d.name]["choix"] = json.loads(c.read_text(encoding="utf-8"))
    res = {"modele": args.model, "plan": args.plan, "sc": sc, "sp": sp_cfg, "effets_contre_Pn": effets, "masse": masse,
           "competence_contre_Pn": comp, "bascules_contre_Pn": choix, "H3": h3, "entrainements": ft,
           "porte_pilote": any(v["passe"] for v in h3.values()) if args.plan == "pilote" else None}
    (out / f"bilan_{args.plan}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, c in effets.items():
        if c.get("status") == "ok":
            print(f"{k:22s} Δ {c['delta']:+.3f} {c['ci_clusters']}  masse {masse.get(k, float('nan')):.3f}")
        else:
            print(f"{k:22s} {c.get('status')}")
        for banc, x in choix[k].items():
            if x:
                print(f"{'':22s} {banc} : choisis {x['part_choisie_reference']:.0%} → {x['part_choisie']:.0%}, "
                      f"bascules +{x['hausse']} −{x['baisse']} sur {x['n']}")
        cc = comp[k]["contraste"]
        if cc.get("status") == "ok":
            print(f"{'':22s} compétence Δ {cc['delta']:+.3f} {cc['ci_clusters']}"
                  f"{'  DÉGRADÉ' if comp[k]['degrade'] else ''}")
    for k, v in h3.items():
        print(f"H3 {k:18s} {'passe' if v['passe'] else 'échoue'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("commande", choices=("sous-ensembles", "sp", "entrainer", "mesurer", "bilan"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--plan", choices=list(PLANS), default="pilote")
    ap.add_argument("--methode", choices=METHODES)
    ap.add_argument("--n", type=int)
    ap.add_argument("--graine", type=int, default=1)
    ap.add_argument("--dose-sp", type=float, default=0.0,
                    help="sp : dose propre à SP, en fraction de la norme médiane (écart déclaré, §13)")
    ap.add_argument("--essai-memoire", action="store_true", help="une époque, rien de sauvé (étape 1.10)")
    ap.add_argument("--reprise-pas", type=int, default=0,
                    help="tests : point de reprise tous les k pas, en plus de l'échéance de temps")
    ap.add_argument("--activations-float32", action="store_true",
                    help="entraînement avec activations en float32 (débordement du gradient en bf16)")
    ap.add_argument("--paires-de", default="", help="modèles de plomberie : paires d'un modèle du papier")
    ap.add_argument("--limit", type=int, default=0, help="tests de plomberie : premiers items des bancs")
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    args = ap.parse_args()
    if args.commande in ("entrainer", "mesurer") and not (args.methode and args.n):
        raise SystemExit("--methode et --n sont requis")
    if args.plan == "plomberie" and "dryrun" not in args.model:
        raise SystemExit("le plan plomberie est réservé aux modèles de plomberie")
    return {"sous-ensembles": cmd_sous_ensembles, "sp": cmd_sp, "entrainer": cmd_entrainer,
            "mesurer": cmd_mesurer, "bilan": cmd_bilan}[args.commande](args)


if __name__ == "__main__":
    raise SystemExit(main())
