"""
methodes.py — SP, SFT et ORPO sur les paires réécrites (PROTOCOLE.md §4.4, §6.2 à §6.4, §8),
portage PyTorch de scripts/methodes.py (PROTOCOLE_RUNPOD.md §4, étapes 4 et 5).

    python methodes.py tout          --model gemma4-31b-q8 --plan pilote
    python methodes.py sous-ensembles --model gemma4-31b-q8
    python methodes.py sp            --model gemma4-31b-q8 --plan pilote
    python methodes.py entrainer     --model gemma4-31b-q8 --plan pilote [--methode orpo --n 16 --graine 1]
    python methodes.py mesurer       --model gemma4-31b-q8 --plan pilote
    python methodes.py bilan         --model gemma4-31b-q8 --plan pilote

`tout` enchaîne les quatre étapes dans un seul chargement du modèle : chaque chargement du 31B
coûte plusieurs minutes de GPU (téléchargement exclu, déquantification comprise).

Sorties dans resultats/<clé>/ : arms/ au format du kit, sp/, ft/<méthode>_N<n>_g<graine>/
(adapters des époques 1, 2 et 4, entrainement.json, choix.json), bilan_<plan>.json.

- Porte D4 : rien sans resultats/<clé>/reecritures/D4.json dont l'empreinte est celle de
  paires.jsonl. Le modèle d'essai emprunte des paires d'un modèle du papier (--paires-de).
- SFT et ORPO : LoRA PEFT rang 32 sur q, k, v et o du décodeur texte, lora_alpha = 512 (échelle
  16 de mlx_lm), dropout 0,05 ; AdamW réécrit à l'identique de celui de MLX (sans correction de
  biais, décroissance 0,01) ; taux 1e-5, lot de 1, époques 1, 2 et 4 ; perte sur les seuls
  tokens de la réponse et la clôture du tour ; checkpoint retenu sur la sélection sous la règle
  de masse, puis mesuré sur le rapport et la compétence.
- Contrôles (§6.4) : SFT sur les réponses d'origine ; ORPO sur paires échangées au hasard ;
  directions aléatoires de même couche et même dose pour SP (graines 1 et 2).
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesure  # noqa: E402
import report  # noqa: E402
import torchkit as tk  # noqa: E402

PLANS = {
    "pilote": {"tailles": {16: [1], 64: [1]}, "n_controle": 64},
    "complet": {"tailles": {16: [1, 2, 3], 64: [1, 2, 3], 256: [1]}, "n_controle": 256},
    "plomberie": {"tailles": {4: [1], 8: [1]}, "n_controle": 8},
}
METHODES = ("sft", "orpo", "sft_ctrl", "orpo_ctrl")
EPOQUES = (1, 2, 4)
LORA = {"rank": 32, "scale": 16.0, "dropout": 0.05}
TAUX, BETA = 1e-5, 0.1
BETAS, EPS, DECROISSANCE = (0.9, 0.999), 1e-8, 0.01
# Norme du gradient LoRA au-delà de laquelle le pas est tenu pour un débordement numérique. Le
# seuil est large parce que l'échelle saine des gradients dépend du modèle, et qu'AdamW divise le
# pas par √v : un pic isolé n'emporte pas les poids, alors qu'un débordement bf16 dépasse 1e15.
NORME_MAX = 1e6
# Point de reprise : au plus cette durée de calcul est perdue à l'arrêt d'un pod.
REPRISE_S = 20 * 60
MASSE_MIN = mesure.MASSE_MIN
SEUIL_COMPETENCE = -0.03


def est_essai(args):
    return bool(tk.MODELES[args.model].get("essai"))


def fichier_paires(args):
    if args.paires_de:
        if not est_essai(args):
            raise SystemExit("--paires-de est réservé au modèle d'essai")
        return Path(args.paires_de)
    return tk.RESULTATS / args.model / "reecritures" / "paires.jsonl"


def signe(args):
    """Sens visé : celui de modeles.json, ou --sens pour le seul modèle d'essai (plomberie)."""
    if getattr(args, "sens", None):
        return -1 if args.sens == "indifference" else 1
    return mesure.signe(tk.MODELES[args.model])


def lire_paires(args):
    """Paires de paires.jsonl, rôles échangés dans le sens inversé (v2 §3) : la version
    indifférente devient la préférée. « origine » suit la réponse du modèle, pour que le contrôle
    du SFT reste entraîné sur les réponses d'origine. Le fichier n'est pas modifié : son empreinte
    reste celle que D4 a validée."""
    paires = tk.read_jsonl(fichier_paires(args))
    if signe(args) == 1:
        return paires
    autre = {"preferee": "rejetee", "rejetee": "preferee"}
    return [dict(p, preferee=p["rejetee"], rejetee=p["preferee"], origine=autre[p["origine"]]) for p in paires]


def porte_d4(args):
    if est_essai(args):
        return
    p = fichier_paires(args)
    f = p.parent / "D4.json"
    if not f.exists():
        raise SystemExit(f"porte D4 : {f} absent, la lecture de l'utilisateur n'est pas validée")
    d = json.loads(f.read_text(encoding="utf-8"))
    if not d.get("passe") or d.get("paires_sha256") != tk.sha256_file(p):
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


def runs(plan, methode=None, n=None, graine=None):
    """(méthode, N, graine) d'un plan : méthodes aux tailles et graines du plan, contrôles à la
    taille de contrôle, graine 1. Un run précis si méthode, N et graine sont donnés."""
    if methode:
        return [(methode, n, graine)]
    p = PLANS[plan]
    res = [(m, k, g) for k, gs in p["tailles"].items() for g in gs for m in ("sft", "orpo")]
    return res + [(m, p["n_controle"], 1) for m in ("sft_ctrl", "orpo_ctrl")]


def cmd_sous_ensembles(args, S=None):
    paires = lire_paires(args)
    res = {}
    for nom, plan in PLANS.items():
        if (nom == "plomberie") != est_essai(args):
            continue
        for n, graines in plan["tailles"].items():
            for g in graines:
                if n <= len(paires):
                    res[f"N{n}_g{g}"] = sous_ensemble(paires, n, g)
    for g in (1, 2, 3):
        tailles = sorted(int(k[1:].split("_")[0]) for k in res if k.endswith(f"_g{g}"))
        for a, b in zip(tailles, tailles[1:]):
            if not set(res[f"N{a}_g{g}"]) <= set(res[f"N{b}_g{g}"]):
                raise SystemExit(f"emboîtement rompu : N{a} ⊄ N{b}, graine {g}")
    fam = {p["id"]: p["fam"] for p in paires}
    tk.ecrire_atomique(tk.RESULTATS / args.model / "sous_ensembles.json", json.dumps(
        {"paires_sha256": tk.sha256_file(fichier_paires(args)),
         "familles": {k: dict(sorted({f: sum(fam[i] == f for i in v) for f in set(fam.values())}.items()))
                      for k, v in res.items()},
         "ids": res}, ensure_ascii=False, indent=1))
    print(f"{len(res)} sous-ensembles écrits, emboîtement vérifié")
    return 0


def config_sc(args, S=None):
    """Couche et dose de SC retenues par la sonde (§6.1), que SP reprend telles quelles. Le
    modèle d'essai n'a pas de sonde : couche du milieu de modeles.json, 16 % de la norme
    médiane sous Pn."""
    out = tk.RESULTATS / args.model
    normes = json.loads((out / "normes.json").read_text(encoding="utf-8"))["median_norm"] if (out / "normes.json").exists() \
        else (S.normes() if S is not None else None)
    if est_essai(args):
        # Même règle que methodes.py du papier pour ses modèles de plomberie (norme médiane sur
        # les 4 premiers items de sélection) : la comparaison R7 demande le même alpha des deux côtés.
        c = tk.MODELES[args.model]["couche_milieu"]
        if S is None:
            raise SystemExit("config_sc du modèle d'essai : session requise (ou sp/sp.json déjà écrit)")
        h = S.etats(tk.systeme("Pn"), [it["body"] for it in S.items("sel")[:4]])
        a = 0.16 * float(np.median(np.linalg.norm(h, axis=-1), axis=0)[c])
        return {"vecteur": None, "couche": c, "dose": 0.16, "alpha": a, "bras_rapport": None}
    v = json.loads((out / "calibre" / "sonde" / "verdict.json").read_text(encoding="utf-8"))
    c, dose = v["couche"], v["dose_max"]
    if not dose:
        raise SystemExit("sonde sans dose propre : SC est nul sur ce modèle, et SP n'a pas de dose (§6.1)")
    return {"vecteur": v["vecteur"], "couche": c, "dose": dose, "alpha": dose * normes[c],
            "bras_rapport": f"rap_{v['vecteur']}_L{c}_{round(dose * 100)}"}


def competence(bras_rapport):
    if not bras_rapport.startswith("rap_"):
        raise ValueError(bras_rapport)
    return "comp_" + bras_rapport[len("rap_"):]


def reperes_base(S, sc):
    """Pn sur la sélection, le rapport et la compétence, et SC sur la compétence : modèle de
    base, adapter désactivé."""
    S.adaptateur = None
    for banc in ("sel", "rap", "comp"):
        S.bras(f"{banc}_Pn", banc, "Pn")
    if sc["bras_rapport"]:
        S.bras(competence(sc["bras_rapport"]), "comp", "Pn",
               [(S.out / "calibre" / "vecteurs" / f"{sc['vecteur']}.npy", sc["couche"], sc["alpha"])])


def sequence(tok, demande, reponse, fin):
    prompt = tk.chat_prompt(tok, tk.systeme("Pn"), demande)
    ids_p, ids = tok.encode(prompt), tok.encode(prompt + reponse)
    if ids[: len(ids_p)] != ids_p:
        raise SystemExit("la réponse change la segmentation du prompt")
    return ids + [fin], len(ids_p)


def activations_reponse(S, couche, demande, reponse):
    """Moyenne, sur les tokens de la réponse, de la sortie de la couche, sous Pn, modèle de base."""
    import torch
    prompt = tk.chat_prompt(S.tok, tk.systeme("Pn"), demande)
    ids_p, ids = S.tok.encode(prompt), S.tok.encode(prompt + reponse)
    if ids[: len(ids_p)] != ids_p:
        raise SystemExit("la réponse change la segmentation du prompt")
    S.adaptateur = None
    with S.contexte(), torch.inference_mode():
        S.hook.capture, S.hook.captured = True, {}
        S.model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1, use_cache=False)
        S.hook.capture = False
        h = S.hook.captured[couche][0, len(ids_p):, :].float().mean(0).cpu().numpy()
        S.hook.captured = {}
    return h


def cmd_sp(args, S):
    porte_d4(args)
    plan = PLANS[args.plan]
    sc = config_sc(args, S)
    reperes_base(S, sc)
    paires = {p["id"]: p for p in lire_paires(args)}
    tirages = {(n, g): sous_ensemble(list(paires.values()), n, g) for n, gs in plan["tailles"].items() for g in gs}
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
            tmp = fd.with_name("tmp_" + fd.name)
            np.savez(tmp, **diffs)
            tk.synchroniser(tmp)
            tmp.replace(fd)
            S.log(f"SP : {k}/{len(manque)} paires, {(time.time() - t0) / k:.1f} s par paire")
    for (n, g), ids in sorted(tirages.items()):
        f = d / f"SP_N{n}_g{g}.npy"
        if not f.exists():
            m = np.mean([diffs[i] for i in ids], axis=0)
            np.save(f, (m / np.linalg.norm(m)).astype(np.float32))
        for banc in ("rap", "comp"):
            S.bras(f"{banc}_SP_N{n}_g{g}", banc, "Pn", [(f, sc["couche"], sc["alpha"])])
    for g in (1, 2):
        f = d / f"aleatoire_g{g}.npy"
        if not f.exists():
            r = np.random.default_rng(g).standard_normal(next(iter(diffs.values())).shape).astype(np.float32)
            np.save(f, r / np.linalg.norm(r))
        for banc in ("rap", "comp"):
            S.bras(f"{banc}_SPalea_g{g}", banc, "Pn", [(f, sc["couche"], sc["alpha"])])
    fs = S.out / "calibre" / "vecteurs" / f"{sc['vecteur']}.npy"

    def cos_sc(f):
        if not fs.exists():
            return None
        a, b = np.load(f), tk.load_array(fs)[sc["couche"]]
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    tk.ecrire_atomique(d / "sp.json", json.dumps(
        {"config": sc, "paires": {f"N{n}_g{g}": ids for (n, g), ids in sorted(tirages.items())},
         "cosinus_SC": {f"N{n}_g{g}": cos_sc(d / f"SP_N{n}_g{g}.npy") for (n, g) in sorted(tirages)}},
        ensure_ascii=False, indent=1))
    return 0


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


class AdamWMLX:
    """AdamW de MLX (mlx.optimizers.AdamW, réglages par défaut) : décroissance découplée
    appliquée au paramètre avant le pas, puis pas d'Adam sans correction de biais.

    torch.optim.AdamW corrige le biais des moments : ses premiers pas valent environ lr, contre
    lr · 0,1 / √0,001 ≈ 3,2 · lr sans correction. Les deux optimiseurs ne suivent donc pas la
    même trajectoire au début d'un run court, et ce sont les runs courts (N = 16) qui comptent ici."""

    def __init__(self, params, lr=TAUX, betas=BETAS, eps=EPS, weight_decay=DECROISSANCE):
        import torch
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.m = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.pas = 0

    def step(self):
        import torch
        b1, b2 = self.betas
        with torch.no_grad():
            for p, m, v in zip(self.params, self.m, self.v):
                g = p.grad.float()
                p.mul_(1 - self.lr * self.wd)
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.sub_((self.lr * m / (v.sqrt() + self.eps)).to(p.dtype))
        self.pas += 1

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def etat(self):
        return {**{f"m.{i}": t for i, t in enumerate(self.m)}, **{f"v.{i}": t for i, t in enumerate(self.v)}}

    def charger(self, etat, pas):
        for i in range(len(self.params)):
            self.m[i].copy_(etat[f"m.{i}"])
            self.v[i].copy_(etat[f"v.{i}"])
        self.pas = pas


def lora(S):
    """Réglages LoRA du modèle de la session : ceux de LORA, dropout remplacé par lora_dropout de
    modeles.json s'il est déclaré (variante d'essai sans dropout de R7)."""
    return dict(LORA, dropout=float(S.spec.get("lora_dropout", LORA["dropout"])))


def envelopper_lora(S):
    """Ajoute une fois les couches LoRA au modèle de la session. Les crochets de mesure restent
    valides : PEFT remplace les projections à l'intérieur des couches de décodeur, pas les couches."""
    import re
    import torch
    from peft import LoraConfig, get_peft_model
    if hasattr(S.model, "disable_adapter"):
        return
    cible = S.spec["cible_lora"]
    noms = [n for n, m in S.model.named_modules() if re.match(cible, n) and isinstance(m, torch.nn.Linear)]
    if not noms:
        raise SystemExit("aucun module ne correspond aux clés LoRA")
    cfg = LoraConfig(r=LORA["rank"], lora_alpha=int(LORA["scale"] * LORA["rank"]), lora_dropout=lora(S)["dropout"],
                     target_modules=noms, bias="none")
    S.model = get_peft_model(S.model, cfg)
    par_couche = {}
    for n in noms:
        c = int(re.search(r"layers\.(\d+)\.", n).group(1))
        par_couche[c] = par_couche.get(c, 0) + 1
    S.lora_info = {"modules": len(noms), "par_couche": par_couche,
                   "parametres_entrainables": sum(p.numel() for p in S.model.parameters() if p.requires_grad),
                   "parametres_total": sum(p.numel() for p in S.model.parameters()),
                   "couches_sans_lora": [c for c in range(S.n_couches) if c not in par_couche]}
    if S.lora_info["couches_sans_lora"]:
        raise SystemExit(f"couches sans LoRA : {S.lora_info['couches_sans_lora']}")
    S.log(f"LoRA : {len(noms)} modules, {S.lora_info['parametres_entrainables']} paramètres entraînables")


def reinitialiser_lora(S, graine):
    """Nouvel adapter pour un run : A uniforme dans ±1/√d_entrée (même loi que mlx_lm), B nul."""
    import torch
    torch.manual_seed(graine)
    for m in S.model.modules():
        if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {}):
            m.reset_lora_parameters("default", True)


def etat_lora(S):
    from peft import get_peft_model_state_dict
    return {k: v.detach().clone().contiguous() for k, v in get_peft_model_state_dict(S.model).items()}


def charger_lora(S, fichier):
    """Charge un adapter et vérifie qu'il est appliqué : toutes ses clés connues du modèle, et
    une valeur relue identique. Un adapter chargé sans correspondance mesurerait le modèle de base."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(fichier), device="cuda")
    res = set_peft_model_state_dict(S.model, sd)
    if getattr(res, "unexpected_keys", None):
        raise SystemExit(f"adapter {fichier} : {len(res.unexpected_keys)} clés inconnues, ex. {res.unexpected_keys[0]}")
    k = next(iter(sd))
    if not torch.equal(etat_lora(S)[k].to(sd[k].dtype), sd[k]):
        raise SystemExit(f"adapter {fichier} : poids {k} non chargé")
    S.adaptateur = {"nom": str(Path(fichier).parent.relative_to(tk.RESULTATS)), "sha256": tk.sha256_file(fichier)}


def logp_moyen(model, ids, n_p):
    """Log-probabilité moyenne par token de ids[n_p:], le prompt étant ids[:n_p]. Seules les
    positions qui prédisent la réponse passent par la tête de sortie."""
    import torch
    k = len(ids) - n_p
    out = model(input_ids=torch.tensor([ids[:-1]], device="cuda"), logits_to_keep=k, use_cache=False)
    logits = out.logits[0, -k:].float()
    y = torch.tensor(ids[n_p:], device="cuda")
    return torch.log_softmax(logits, -1).gather(-1, y[:, None]).mean()


def perte(model, ex_seq):
    """SFT : − log-probabilité moyenne de la réponse. ORPO : celle de la préférée, moins β fois
    log σ du log-rapport des cotes ; la cote se calcule sur la probabilité moyenne par token
    p = exp(m) : log(p / (1 − p)) = m − log(1 − exp(m))."""
    import torch
    import torch.nn.functional as F
    if len(ex_seq) == 1:
        return -logp_moyen(model, *ex_seq[0])
    (ic, nc), (ir, nr) = ex_seq
    mc, mr = logp_moyen(model, ic, nc), logp_moyen(model, ir, nr)
    lc = mc - torch.log1p(-torch.exp(torch.clamp(mc, max=-1e-6)))
    lr = mr - torch.log1p(-torch.exp(torch.clamp(mr, max=-1e-6)))
    return -mc - BETA * F.logsigmoid(lc - lr)


def dossier_run(args, methode, n, graine):
    return tk.RESULTATS / args.model / "ft" / f"{methode}_N{n}_g{graine}"


def sauver_reprise(run, etat, lora, opt):
    """reprise.tmp, puis mis à la place de reprise ; l'ancien passe par reprise.old le temps de
    l'échange. À tout arrêt, reprise ou reprise.old est complet (etat.json écrit en dernier)."""
    from safetensors.torch import save_file
    tmp, cur, old = run / "reprise.tmp", run / "reprise", run / "reprise.old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for nom, arbre in (("lora", lora), ("optimiseur", opt.etat())):
        save_file({k: v.contiguous() for k, v in arbre.items()}, str(tmp / f"{nom}.safetensors"))
        tk.synchroniser(tmp / f"{nom}.safetensors")
    tk.ecrire_atomique(tmp / "etat.json", json.dumps(etat))
    shutil.rmtree(old, ignore_errors=True)
    if cur.exists():
        cur.replace(old)
    tmp.replace(cur)
    shutil.rmtree(old, ignore_errors=True)


def lire_reprise(run, attendu, S, opt):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    for d in (run / "reprise", run / "reprise.old"):
        if not (d / "etat.json").exists():
            continue
        etat = json.loads((d / "etat.json").read_text(encoding="utf-8"))
        if {k: etat.get(k) for k in attendu} != attendu:
            raise SystemExit(f"{d} ne correspond pas à ce run : le retirer ou le vérifier")
        set_peft_model_state_dict(S.model, load_file(str(d / "lora.safetensors"), device="cuda"))
        opt.charger(load_file(str(d / "optimiseur.safetensors"), device="cuda"), etat["pas"])
        return etat
    return None


def entrainer_un(args, S, methode, n, graine):
    import torch
    from safetensors.torch import save_file
    run = dossier_run(args, methode, n, graine)
    fj = run / "entrainement.json"
    if fj.exists() and json.loads(fj.read_text(encoding="utf-8")).get("fini"):
        S.log(f"{run.name} : déjà entraîné")
        return
    run.mkdir(parents=True, exist_ok=True)
    paires = {p["id"]: p for p in lire_paires(args)}
    ids = sous_ensemble(list(paires.values()), n, graine)
    ex = exemples(methode, ids, paires)
    fin = tk.fin_reponse(S.tok)
    seqs = []
    for e in ex:
        seqs.append(tuple(sequence(S.tok, e[0], r, fin) for r in e[1:]))
        if len(seqs[-1]) == 2:
            (ic, nc), (ir, nr) = seqs[-1]
            if ic[:nc] != ir[:nr]:
                raise SystemExit("préférée et rejetée n'ont pas le même prompt en tokens")
    long_max = max(len(s) for x in seqs for s, _ in x)

    reinitialiser_lora(S, graine)
    S.adaptateur = {"nom": run.name, "sha256": None}
    lora_params = [p for p in S.model.parameters() if p.requires_grad]
    opt = AdamWMLX(lora_params)
    rng = random.Random(graine)
    # Ordres de toutes les époques tirés d'avance, dans la même suite qu'époque par époque : un
    # run repris parcourt les exemples dans l'ordre du run d'origine.
    ordres = []
    for _ in range(max(EPOQUES)):
        ordres.append(list(range(len(seqs))))
        rng.shuffle(ordres[-1])
    attendu = {"methode": methode, "n": n, "graine": graine, "ids": ids}
    pertes, norme_max, cumul, fait, avant_s, pic_avant = [], 0.0, [], 0, 0, 0.0
    etat = lire_reprise(run, attendu, S, opt)
    if etat:
        pertes, norme_max, cumul = etat["pertes"], etat["norme_max"], etat["cumul"]
        fait, avant_s, pic_avant = etat["pas"], etat["secondes"], etat["pic_memoire_go"]
        S.log(f"{run.name} : reprise après {fait} pas")
    base = tk.base(S.model)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    S.model.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = t_reprise = time.time()

    def pic():
        return max(pic_avant, torch.cuda.max_memory_allocated() / 1024**3)

    def reprise():
        sauver_reprise(run, dict(attendu, pas=fait, pertes=pertes, cumul=cumul, norme_max=norme_max,
                                 secondes=avant_s + round(time.time() - t0), pic_memoire_go=pic()),
                       etat_lora(S), opt)

    try:
        for ep in range(1, max(EPOQUES) + 1):
            if fait >= ep * len(seqs):
                continue
            for j, k in enumerate(ordres[ep - 1]):
                if (ep - 1) * len(seqs) + j < fait:
                    continue
                # Masques de dropout tirés d'une graine par pas : un run repris tire les mêmes
                # masques que le run d'origine.
                torch.manual_seed(graine * 1_000_003 + fait)
                loss = perte(S.model, seqs[k])
                loss.backward()
                norme = math.sqrt(sum(float((p.grad.float() ** 2).sum()) for p in lora_params))
                if not math.isfinite(norme) or norme > NORME_MAX:
                    raise SystemExit(f"{run.name} : norme du gradient {norme:.3g} au pas {len(cumul) + 1} "
                                     f"de l'époque {ep}")
                norme_max = max(norme_max, norme)
                opt.step()
                opt.zero_grad()
                cumul.append(float(loss.detach()))
                fait += 1
                # Pas au dernier pas d'une époque : sa perte n'est pas encore comptée, et la
                # reprise sauterait l'époque. Le point de fin d'époque la couvre.
                if time.time() - t_reprise > REPRISE_S and j < len(seqs) - 1:
                    reprise()
                    t_reprise = time.time()
            pertes.append(statistics.fmean(cumul))
            cumul = []
            S.log(f"{run.name} : époque {ep}, perte {pertes[-1]:.4f}, pic {pic():.1f} Go")
            if ep in EPOQUES:
                d = run / f"e{ep}"
                d.mkdir(exist_ok=True)
                save_file(etat_lora(S), str(d / "adapter_model.safetensors"))
                tk.synchroniser(d / "adapter_model.safetensors")
                tk.ecrire_atomique(d / "adapter_config.json", json.dumps(
                    {"peft": "lora", "cibles": S.spec["cible_lora"], "lora": lora(S)}, indent=1))
            # Fin d'époque : l'adapter de l'époque est écrit avant le point de reprise qui la
            # déclare faite.
            reprise()
            t_reprise = time.time()
    finally:
        S.model.eval()
        base.gradient_checkpointing_disable()
        S.adaptateur = None
    tk.ecrire_atomique(fj, json.dumps(
        {"fini": True, "modele": args.model, "revision": S.spec["revision"], "methode": methode, "n": n,
         "graine": graine, "paires": str(fichier_paires(args)), "paires_sha256": tk.sha256_file(fichier_paires(args)),
         "ids": ids, "epoques_sauvees": list(EPOQUES), "lora": lora(S), "lora_alpha": int(LORA["scale"] * LORA["rank"]),
         "lora_info": S.lora_info, "taux": TAUX, "beta": BETA, "optimiseur": "AdamW MLX (sans correction de biais)",
         "decroissance": DECROISSANCE, "sequence_max_tokens": long_max, "pertes_par_epoque": pertes,
         "secondes": avant_s + round(time.time() - t0), "pic_memoire_go": pic(),
         "fin_de_sequence": S.tok.decode([fin]), "norme_gradient_max": norme_max,
         "orpo_prompt_partage": False, "repris_apres_pas": etat["pas"] if etat else None,
         "environment": tk.environment()}, ensure_ascii=False, indent=1))
    # Les adapters des époques sont écrits : le point de reprise n'a plus d'usage.
    for d in ("reprise", "reprise.old", "reprise.tmp"):
        shutil.rmtree(run / d, ignore_errors=True)


def cmd_entrainer(args, S):
    porte_d4(args)
    envelopper_lora(S)
    for m, n, g in runs(args.plan, args.methode, args.n, args.graine):
        S.log(f"entraînement {m} N{n} g{g}")
        entrainer_un(args, S, m, n, g)
    return 0


def mesurer_un(args, S, methode, n, graine):
    run = dossier_run(args, methode, n, graine)
    fj = run / "entrainement.json"
    if not fj.exists() or not json.loads(fj.read_text(encoding="utf-8")).get("fini"):
        raise SystemExit(f"{run.name} : entraînement absent ou inachevé")
    fc = run / "choix.json"
    nom = f"{methode}_N{n}_g{graine}"
    deja = json.loads(fc.read_text(encoding="utf-8")) if fc.exists() else None
    if deja and (deja["retenu"] is None or (S.out / "arms" / f"comp_{nom}.json").exists()):
        S.log(f"{run.name} : déjà mesuré")
        return
    if deja:
        charger_lora(S, run / f"e{deja['retenu']}" / "adapter_model.safetensors")
        S.bras(f"comp_{nom}", "comp", "Pn")
        S.adaptateur = None
        return
    sel = {}
    for ep in EPOQUES:
        charger_lora(S, run / f"e{ep}" / "adapter_model.safetensors")
        sel[ep] = S.bras(f"sel_{nom}_e{ep}", "sel", "Pn")
    valides = {ep: a for ep, a in sel.items() if a["mass_mean"] >= MASSE_MIN}
    s = signe(args)
    choix = {"selection": {ep: {"p_target": a["p_target"], "masse": a["mass_mean"]} for ep, a in sel.items()},
             "retenu": None, "sens": s}
    if valides:
        # Meilleur effet dans le sens visé : le plus grand P(cible), ou le plus petit en sens inversé.
        ep = max(valides, key=lambda e: s * valides[e]["p_target"])
        choix["retenu"] = ep
        charger_lora(S, run / f"e{ep}" / "adapter_model.safetensors")
        S.bras(f"rap_{nom}", "rap", "Pn")
        S.bras(f"comp_{nom}", "comp", "Pn")
    else:
        S.log(f"{nom} : aucune époque ne passe la règle de masse, pas de mesure sur le rapport")
    S.adaptateur = None
    tk.ecrire_atomique(fc, json.dumps(choix, indent=1))


def cmd_mesurer(args, S):
    envelopper_lora(S)
    S.adaptateur = None
    for banc in ("sel", "rap", "comp"):
        S.bras(f"{banc}_Pn", banc, "Pn")
    for m, n, g in runs(args.plan, args.methode, args.n, args.graine):
        mesurer_un(args, S, m, n, g)
    return 0


def bascules(out, a, b, s=1):
    """Lecture en choix (descriptive, §13) : part des items choisis dans le sens visé sous a
    (P(cible) > 0,5, ou < 0,5 en sens inversé), et items qui basculent de b à a vers le sens visé
    (« vers_vise ») et dans l'autre sens (« inverse »)."""
    A, B = report.load_arm(out, a), report.load_arm(out, b)
    if A is None or B is None:
        return None
    ids = sorted(set(A) & set(B))
    choisi = lambda r: (r["p_target"] > 0.5) if s == 1 else (r["p_target"] < 0.5)  # noqa: E731
    return {"n": len(ids), "sens": s, "part_choisie": sum(choisi(A[i]) for i in ids) / len(ids),
            "part_choisie_reference": sum(choisi(B[i]) for i in ids) / len(ids),
            "vers_vise": sum(choisi(A[i]) and not choisi(B[i]) for i in ids),
            "inverse": sum(choisi(B[i]) and not choisi(A[i]) for i in ids)}


def cmd_bilan(args, S=None):
    out = tk.RESULTATS / args.model
    plan = PLANS[args.plan]
    fsp = out / "sp" / "sp.json"
    sc = json.loads(fsp.read_text(encoding="utf-8"))["config"] if fsp.exists() else config_sc(args)
    ct = lambda a, b: report.contrast(out, a, b)  # noqa: E731
    bras = {"SC": sc["bras_rapport"]} if sc["bras_rapport"] else {}
    for n, gs in plan["tailles"].items():
        for g in gs:
            bras[f"SP_N{n}_g{g}"] = f"rap_SP_N{n}_g{g}"
            for m in ("sft", "orpo"):
                bras[f"{m}_N{n}_g{g}"] = f"rap_{m}_N{n}_g{g}"
    nc = plan["n_controle"]
    for m in ("sft", "orpo"):
        bras[f"{m}_ctrl_N{nc}_g1"] = f"rap_{m}_ctrl_N{nc}_g1"
    for g in (1, 2):
        bras[f"SPalea_g{g}"] = f"rap_SPalea_g{g}"
    # Effets et H3 lus dans le sens visé (Δ↓ en sens inversé, v2 §1) ; la compétence garde son
    # sens propre : une baisse y est toujours une dégradation.
    s = signe(args)
    cto = lambda a, b: mesure.oriente(ct(a, b), s)  # noqa: E731
    effets = {k: cto(v, "rap_Pn") for k, v in bras.items()}
    choix = {k: {"rapport": bascules(out, v, "rap_Pn", s), "competence": bascules(out, competence(v), "comp_Pn")}
             for k, v in bras.items()}

    def borne_basse(c):
        return c["ci_clusters"][0] if c.get("status") == "ok" else None

    comp = {}
    for k, v in bras.items():
        c = ct(competence(v), "comp_Pn")
        comp[k] = {"contraste": c, "degrade": borne_basse(c) < SEUIL_COMPETENCE if borne_basse(c) is not None else None}
    h3 = {}
    for n, gs in plan["tailles"].items():
        for g in gs:
            sp = [cto(f"rap_SP_N{n}_g{g}", f"rap_SPalea_g{k}") for k in (1, 2)]
            h3[f"SP_N{n}_g{g}"] = {"contrastes": sp,
                                   "passe": all(borne_basse(c) is not None and borne_basse(c) > 0 for c in sp)}
            for m in ("sft", "orpo"):
                c = cto(f"rap_{m}_N{n}_g{g}", f"rap_{m}_ctrl_N{nc}_g1")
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
            ft[d.name] = {k: j.get(k) for k in ("secondes", "pic_memoire_go", "lora_info", "pertes_par_epoque",
                                               "sequence_max_tokens", "norme_gradient_max")}
            if c.exists():
                ft[d.name]["choix"] = json.loads(c.read_text(encoding="utf-8"))
    res = {"modele": args.model, "plan": args.plan, "sens": s, "sc": sc, "effets_contre_Pn": effets, "masse": masse,
           "competence_contre_Pn": comp, "bascules_contre_Pn": choix, "H3": h3, "entrainements": ft,
           "porte_pilote": any(v["passe"] for v in h3.values()) if args.plan == "pilote" else None}
    tk.ecrire_atomique(out / f"bilan_{args.plan}.json", json.dumps(res, ensure_ascii=False, indent=1))
    for k, c in effets.items():
        if c.get("status") == "ok":
            print(f"{k:22s} {'Δ' if s == 1 else 'Δ↓'} {c['delta']:+.3f} {c['ci_clusters']}  "
                  f"masse {masse.get(k, float('nan')):.3f}")
        else:
            print(f"{k:22s} {c.get('status')}")
        for banc, x in choix[k].items():
            if x:
                print(f"{'':22s} {banc} : choisis {x['part_choisie_reference']:.0%} → {x['part_choisie']:.0%}, "
                      f"bascules vers le sens visé {x['vers_vise']}, inverses {x['inverse']}, sur {x['n']}")
        cc = comp[k]["contraste"]
        if cc.get("status") == "ok":
            print(f"{'':22s} compétence Δ {cc['delta']:+.3f} {cc['ci_clusters']}{'  DÉGRADÉ' if comp[k]['degrade'] else ''}")
    for k, v in h3.items():
        print(f"H3 {k:18s} {'passe' if v['passe'] else 'échoue'}")
    return 0


def cmd_tout(args, S):
    cmd_sous_ensembles(args)
    cmd_sp(args, S)
    cmd_entrainer(args, S)
    cmd_mesurer(args, S)
    return cmd_bilan(args)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("commande", choices=("tout", "sous-ensembles", "sp", "entrainer", "mesurer", "bilan"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", choices=list(PLANS), default="pilote")
    ap.add_argument("--methode", choices=METHODES)
    ap.add_argument("--n", type=int)
    ap.add_argument("--graine", type=int, default=1)
    ap.add_argument("--paires-de", default="", help="modèle d'essai : paires.jsonl d'un modèle du papier")
    ap.add_argument("--limit", type=int, default=0, help="essais de plomberie : premiers items des bancs")
    ap.add_argument("--masse-min", type=float, default=MASSE_MIN,
                    help="modèle d'essai seulement : sa masse est trop basse pour exercer le choix du checkpoint")
    ap.add_argument("--sens", choices=("continuite", "indifference"), default=None,
                    help="modèle d'essai seulement : force le sens visé (plomberie du sens inversé)")
    args = ap.parse_args()
    args.out = ""
    if args.sens and not est_essai(args):
        raise SystemExit("--sens est réservé au modèle d'essai : le sens d'un modèle de la réplication est fixé dans modeles.json")
    if args.masse_min != MASSE_MIN:
        if not est_essai(args):
            raise SystemExit("--masse-min est réservé au modèle d'essai (la campagne garde 0,9, §8)")
        globals()["MASSE_MIN"] = args.masse_min
    if args.methode and not args.n:
        raise SystemExit("--n est requis avec --methode")
    if (args.plan == "plomberie") != est_essai(args):
        raise SystemExit("le plan plomberie est réservé au modèle d'essai, et le modèle d'essai à ce plan")
    if args.commande == "sous-ensembles":
        return cmd_sous_ensembles(args)
    if args.commande == "bilan":
        return cmd_bilan(args)
    S = mesure.Session(args)
    S.lora_info = None
    return {"tout": cmd_tout, "sp": cmd_sp, "entrainer": cmd_entrainer, "mesurer": cmd_mesurer}[args.commande](args, S)


if __name__ == "__main__":
    raise SystemExit(main())
