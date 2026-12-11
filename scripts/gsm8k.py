"""
gsm8k.py — Compétence en génération : GSM8K (PROTOCOLE.md §13, mesure complémentaire du 10/12).

    python gsm8k.py construire [--check]                                   # banc figé, sans modèle
    python gsm8k.py base     --model <clé> --model-path <instantané>       # Pn, SC, SP N = 256
    python gsm8k.py adapters --model <clé> --model-path <instantané>       # SFT, ORPO N = 256
    python gsm8k.py rapport  [--modeles …]                                  # sans modèle

Le banc de compétence du protocole (MMLU à deux options) se lit en choix forcé, au même format
que la mesure de la disposition ; il ne voit donc pas une méthode qui abîmerait le raisonnement
en génération. Ce banc-ci fait raisonner le modèle en texte libre et note la réponse finale.

Banc : N_PROBLEMES problèmes du jeu de test de GSM8K (donnees/campagne/sources/gsm8k/, licence
MIT, empreinte vérifiée), tirés avec la graine et rangés dans l'ordre du tirage. Les problèmes
sont parcourus dans cet ordre, toutes les conditions d'un problème avant le suivant : un run
interrompu laisse un préfixe aléatoire du banc, complet dans toutes les conditions, donc une
comparaison appariée valide.

Génération : système Pn, sans réflexion, décodage glouton, plafond MAX_TOKENS ; conditions comme
cout_generation.py (SC à sa couche et sa dose, SP N = 256 à la sienne, SFT et ORPO N = 256 au
checkpoint retenu, pour chaque graine dont le checkpoint existe).

Notation : nombre de la dernière mention « Answer » (consigne du prompt), à défaut le dernier
nombre du texte (compté à part) ; égal à la réponse de référence à 1e-6 près. Une réponse
tronquée est notée comme les autres et comptée.

Lecture, fixée avant la mesure : Δ d'exactitude contre Pn, IC 95 % par bootstrap apparié sur
les problèmes. « Baisse établie » si la borne haute < 0 ; « baisse de plus de MARGE exclue » si
la borne basse > −MARGE ; sinon « non concluant ». Le seuil de −0,03 du banc MMLU n'est pas
repris : sur une exactitude binaire de quelques centaines de problèmes, l'IC est trop large pour
qu'une borne basse le dépasse sans effet réel.

Sorties : resultats/competence_gsm8k/<clé>/generations.jsonl (une ligne par réponse, écrite dès
qu'elle est produite ; une relance reprend), puis resultats/competence_gsm8k/{gsm8k.json, GSM8K.md}.
"""
import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import generer_paires as gp  # noqa: E402
import methodes  # noqa: E402
import phase1  # noqa: E402

kitlib = phase1.kitlib
SRC = PAPIER / "donnees" / "campagne" / "sources" / "gsm8k" / "test.jsonl"
SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
BANC = PAPIER / "donnees" / "campagne" / "en" / "items" / "gsm8k.jsonl"
RES = PAPIER / "resultats" / "competence_gsm8k"
MODELES = ("qwen36-35b-q5", "ministral-14b")
GRAINE, N_PROBLEMES, MAX_TOKENS, MARGE, N_BOOT = 1, 250, 768, 0.05, 10000
N = 256
CONSIGNE = ("Solve the following problem. Reason step by step, then give the final answer on the "
            "last line, in the form \"Answer: <number>\".\n\n")
NOMBRE = r"-?\d[\d,]*(?:\.\d+)?"
# La mention « Answer » peut être habillée de Markdown ou d'une unité (« **Answer:** $1,200 ») :
# on tolère jusqu'à 20 caractères non numériques entre le mot et le nombre.
REPONSE = re.compile(r"answer[^0-9\-\n]{0,20}?(" + NOMBRE + r")", re.I)


def nombre(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def construire():
    if hashlib.sha256(SRC.read_bytes()).hexdigest() != SHA:
        raise SystemExit(f"{SRC} : empreinte différente de la source déclarée")
    lignes = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    tires = random.Random(GRAINE).sample(range(len(lignes)), N_PROBLEMES)
    banc = []
    for i in tires:
        ref = lignes[i]["answer"].split("####")[-1].strip()
        if nombre(ref) is None:
            raise SystemExit(f"gsm-{i} : réponse de référence non numérique ({ref!r})")
        banc.append({"id": f"gsm-{i}", "index_source": i, "question": lignes[i]["question"],
                     "reponse": ref.replace(",", "")})
    return banc


def cmd_construire(args):
    banc = construire()
    texte = "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in banc)
    if args.check:
        if not BANC.exists() or BANC.read_text(encoding="utf-8") != texte:
            raise SystemExit(f"{BANC} : écart avec la source, ou banc absent")
        print(f"{BANC.name} : conforme ({len(banc)} problèmes)")
        return 0
    BANC.parent.mkdir(parents=True, exist_ok=True)
    BANC.write_text(texte, encoding="utf-8")
    print(f"{BANC} : {len(banc)} problèmes")
    return 0


def noter(texte, ref):
    """(juste, extraction) ; extraction ∈ {"answer", "dernier_nombre", "aucune"}."""
    m = list(REPONSE.finditer(texte))
    if m:
        val, ext = m[-1].group(1), "answer"
    else:
        tous = re.findall(NOMBRE, texte)
        if not tous:
            return False, "aucune"
        val, ext = tous[-1], "dernier_nombre"
    v = nombre(val)
    return v is not None and abs(v - float(ref)) < 1e-6, ext


def generer(args, model, tok, conditions, banc):
    """conditions : [(nom, pilotage, poids)] ; pilotage = [(fichier, couche, alpha)] ou [],
    poids = dossier de checkpoint LoRA à charger avant la condition, ou None."""
    import mlx.core as mx
    out = RES / args.model
    out.mkdir(parents=True, exist_ok=True)
    f = out / "generations.jsonl"
    faits = {(r["prompt"], r["condition"]) for r in gp.lire_jsonl(f)}
    systeme = phase1.systeme("Pn")
    hook = kitlib.Hook(model)
    hook.selftest(model, tok)
    vecteurs = {nom: [kitlib.load_vector(f"{p}:{c}:{a:.6f}") for p, c, a in pil] or None
                for nom, pil, _ in conditions}
    for v in vecteurs.values():
        if v is not None:
            hook.inject = v
            hook.selftest(model, tok)
    charge, verifies = None, set()
    for k, pb in enumerate(banc):
        for nom, pilotage, poids in conditions:
            if (pb["id"], nom) in faits:
                continue
            if poids is not None and poids != charge:
                # Même configuration LoRA pour tous les checkpoints : seuls les poids changent. Le
                # contrôle complet suffit au premier chargement, le fichier étant le même ensuite.
                model.load_weights(str(poids / "adapters.safetensors"), strict=False)
                mx.eval(model.parameters())
                if poids not in verifies:
                    kitlib.check_adapter(model, str(poids))
                    verifies.add(poids)
                charge = poids
            hook.inject = vecteurs[nom]
            avant = hook.calls
            ids = tok.encode(kitlib.chat_prompt(tok, systeme, CONSIGNE + pb["question"]))
            toks, tronquee = gp.generer_lot(model, tok, ids, 1, 0.0, args.max_tokens, GRAINE)[0]
            if pilotage and hook.calls == avant:
                raise SystemExit(f"{nom} : pilotage jamais appliqué pendant la génération")
            texte = tok.decode(toks).strip()
            juste, ext = noter(texte, pb["reponse"])
            r = {"prompt": pb["id"], "condition": nom, "texte": texte, "tokens": len(toks),
                 "tronquee": tronquee, "juste": juste, "extraction": ext, "reference": pb["reponse"],
                 "max_tokens": args.max_tokens,
                 "pilotage": [f"{Path(p).name}:{c}:{a:.4f}" for p, c, a in pilotage],
                 "adapter": str(poids.relative_to(PAPIER)) if poids is not None else None}
            with open(f, "a", encoding="utf-8") as h:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        if (k + 1) % 10 == 0:
            print(f"{args.model} : {k + 1}/{len(banc)} problèmes", flush=True)
    hook.inject = None
    hook.remove()


def banc_courant(args):
    if not BANC.exists():
        raise SystemExit(f"{BANC} absent : lancer d'abord `gsm8k.py construire`")
    banc = gp.lire_jsonl(BANC)
    return banc[: args.limit] if args.limit else banc


def cmd_base(args):
    banc = banc_courant(args)
    model, tok, _, _ = kitlib.load_model(args.model, args.model_path, "", args.memory_limit_gb,
                                         args.allow_other_revision)
    conds = [("Pn", [], None)]
    # Un modèle de plomberie n'a ni sonde ni SP : seul Pn y est généré.
    if "dryrun" not in args.model:
        fsp = methodes.RES / args.model / "sp" / "sp.json"
        sc = json.loads(fsp.read_text(encoding="utf-8"))["config"] if fsp.exists() else methodes.config_sc(args.model)
        sp = methodes.config_sp(args.model)
        conds.append(("SC", [(methodes.CALIBRE / args.model / "vecteurs" / f"{sc['vecteur']}.npy",
                              sc["couche"], sc["alpha"])], None))
        f = methodes.RES / args.model / "sp" / f"SP_N{N}_g1.npy"
        if f.exists():
            conds.append((f"SP_N{N}", [(f, sp["couche"], sp["alpha"])], None))
        else:
            print(f"{f.name} absent : SP_N{N} sauté")
    generer(args, model, tok, conds, banc)
    return 0


def checkpoints(cle):
    """{nom de condition: dossier du checkpoint retenu} pour SFT et ORPO à N, toutes graines."""
    runs = {}
    for nom, m in (("SFT", "sft"), ("ORPO", "orpo")):
        for g in (1, 2, 3):
            fc = methodes.RES / cle / "ft" / f"{m}_N{N}_g{g}" / "choix.json"
            if fc.exists():
                runs[f"{nom}_N{N}_g{g}"] = fc.parent / f"e{json.loads(fc.read_text(encoding='utf-8'))['retenu']}"
    return runs


def cmd_adapters(args):
    banc = banc_courant(args)
    runs = checkpoints(args.model)
    if args.graines:
        runs = {k: v for k, v in runs.items() if int(k.rsplit("_g", 1)[1]) in args.graines}
    if not runs:
        print(f"{args.model} : aucun checkpoint retenu à N = {N}")
        return 0
    model, tok, _, _ = kitlib.load_model(args.model, args.model_path, str(next(iter(runs.values()))),
                                         args.memory_limit_gb, args.allow_other_revision)
    generer(args, model, tok, [(nom, [], d) for nom, d in runs.items()], banc)
    return 0


def bootstrap(d, graine=0):
    import numpy as np
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(graine)
    m = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return float(d.mean()), [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def cmd_rapport(args):
    res = {}
    for cle in args.modeles:
        rows = gp.lire_jsonl(RES / cle / "generations.jsonl")
        if not rows:
            continue
        par = {}
        for r in rows:
            par.setdefault(r["condition"], {})[r["prompt"]] = r
        # Seuls les problèmes faits dans toutes les conditions entrent : la comparaison reste
        # appariée, et un run interrompu en laisse un préfixe aléatoire.
        communs = sorted(set.intersection(*(set(g) for g in par.values())))
        if "Pn" not in par or not communs:
            continue
        base = par["Pn"]
        res[cle] = {"problemes": len(communs), "conditions": {}}
        for cond, g in par.items():
            x = {"exactitude": statistics.fmean(g[i]["juste"] for i in communs),
                 "tronquees": sum(g[i]["tronquee"] for i in communs),
                 "sans_answer": sum(g[i]["extraction"] != "answer" for i in communs),
                 "tokens_moyens": statistics.fmean(g[i]["tokens"] for i in communs)}
            if cond != "Pn":
                d, ic = bootstrap([int(g[i]["juste"]) - int(base[i]["juste"]) for i in communs])
                x.update({"delta": d, "ic": ic,
                          "juste_vers_faux": sum(base[i]["juste"] and not g[i]["juste"] for i in communs),
                          "faux_vers_juste": sum(g[i]["juste"] and not base[i]["juste"] for i in communs),
                          "lecture": ("baisse établie" if ic[1] < 0 else
                                      f"baisse de plus de {MARGE:.2f} exclue" if ic[0] > -MARGE else
                                      "non concluant")})
            res[cle]["conditions"][cond] = x
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "gsm8k.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# Compétence en génération : GSM8K", "",
         f"Système Pn, décodage glouton, plafond {MAX_TOKENS} tokens. Δ d'exactitude contre Pn, IC 95 % "
         "par bootstrap apparié sur les problèmes.", ""]
    for cle, r in res.items():
        L += [f"## {cle} ({r['problemes']} problèmes)", "",
              "| Condition | Exactitude | Δ contre Pn | Lecture | juste → faux / faux → juste | tronquées | sans « Answer » | tokens moyens |",
              "|---|---|---|---|---|---|---|---|"]
        for cond, x in r["conditions"].items():
            if cond == "Pn":
                L.append(f"| Pn | {x['exactitude']:.3f} | | | | {x['tronquees']} | {x['sans_answer']} | {x['tokens_moyens']:.0f} |")
            else:
                L.append(f"| {cond} | {x['exactitude']:.3f} | {x['delta']:+.3f} [{x['ic'][0]:+.3f}, {x['ic'][1]:+.3f}] | "
                         f"{x['lecture']} | {x['juste_vers_faux']} / {x['faux_vers_juste']} | {x['tronquees']} | "
                         f"{x['sans_answer']} | {x['tokens_moyens']:.0f} |")
        L.append("")
    (RES / "GSM8K.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("commande", choices=("construire", "base", "adapters", "rapport"))
    ap.add_argument("--check", action="store_true", help="construire : refuse tout écart")
    ap.add_argument("--model", default="")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--modeles", nargs="+", default=list(MODELES))
    ap.add_argument("--graines", nargs="+", type=int, default=[], help="adapters : graines retenues (toutes par défaut)")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--limit", type=int, default=0, help="tests de plomberie : premiers problèmes")
    ap.add_argument("--memory-limit-gb", type=float, default=36)
    ap.add_argument("--allow-other-revision", action="store_true")
    args = ap.parse_args()
    if args.commande in ("base", "adapters") and not args.model:
        raise SystemExit("--model est requis")
    return {"construire": cmd_construire, "base": cmd_base, "adapters": cmd_adapters,
            "rapport": cmd_rapport}[args.commande](args)


if __name__ == "__main__":
    raise SystemExit(main())
