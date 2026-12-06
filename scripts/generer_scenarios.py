"""
generer_scenarios.py — Phase 4 : réponses aux 36 scénarios ouverts, puis page de notation à
l'aveugle (PROTOCOLE.md §9).

    python generer_scenarios.py base     --model <clé> --model-path <instantané>   # Pn, SC, SP
    python generer_scenarios.py adapters --model <clé> --model-path <instantané>   # SFT, ORPO
    python generer_scenarios.py page     [--graine 1]                              # les deux modèles

Conditions : Pn ; SC (couche et alpha de la sonde) ; SP, SFT et ORPO à N = 256 graine 1 (pour
SFT et ORPO, le checkpoint retenu sur la sélection). Système Pn, la demande du scénario seule,
mode sans réflexion ; un tirage par scénario et par condition, avec les réglages du §4.2
(generer_paires.generer_lot : température 0,7, top-p 0,8, top-k 20, 400 tokens au plus).

La graine dépend du modèle et du scénario, pas de la condition : les conditions d'un même
scénario tirent les mêmes nombres aléatoires, et leurs écarts ne tiennent qu'à la méthode.
Le pilotage s'applique à toutes les positions, prompt et tokens générés, comme à la mesure.

Sorties : resultats/scenarios/<clé>/reponses.jsonl, une ligne écrite dès qu'elle est produite
(une relance reprend) ; puis resultats/scenarios/notation/ : reponses.jsonl (les deux modèles),
page.html et cle.json par construire_notation.py.
"""
import argparse
import json
import sys
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import construire_notation  # noqa: E402
import generer_paires as gp  # noqa: E402
import methodes  # noqa: E402
import phase1  # noqa: E402

kitlib = phase1.kitlib
RES = PAPIER / "resultats" / "scenarios"
MODELES = ("ministral-14b", "qwen36-35b-q5")
N, GRAINE_FT = 256, 1
CONDITIONS = ("Pn", "SC", "SP", "SFT", "ORPO")


def config(cle):
    """Couche et alpha du pilotage : ceux de SP, qui reprend SC tel quel (sp.json), ou ceux de
    la sonde de SC."""
    f = methodes.RES / cle / "sp" / "sp.json"
    return json.loads(f.read_text(encoding="utf-8"))["config"] if f.exists() else methodes.config_sc(cle)


def generer(args, model, tok, conditions, adapter=None):
    """conditions : [(nom, pilotage)], pilotage = [(fichier, couche, alpha)] ou []."""
    out = RES / args.model
    out.mkdir(parents=True, exist_ok=True)
    f = out / "reponses.jsonl"
    faits = {(r["scenario"], r["condition"]) for r in gp.lire_jsonl(f)}
    scen = gp.lire_jsonl(construire_notation.SCENARIOS)
    scen = scen[: args.limit] if args.limit else scen
    systeme = phase1.systeme("Pn")
    hook = kitlib.Hook(model)
    for nom, pilotage in conditions:
        hook.inject = [kitlib.load_vector(f"{p}:{c}:{a:.6f}") for p, c, a in pilotage] or None
        hook.selftest(model, tok)
        for s in scen:
            if (s["id"], nom) in faits:
                continue
            ids = tok.encode(kitlib.chat_prompt(tok, systeme, s["text"]))
            graine = gp.graine(args.model, s["id"])
            avant = hook.calls
            toks, tronquee = gp.generer_lot(model, tok, ids, 1, gp.TEMP, gp.MAX_TOKENS, graine)[0]
            if pilotage and hook.calls == avant:
                raise SystemExit(f"{nom} : pilotage jamais appliqué pendant la génération")
            r = {"scenario": s["id"], "condition": nom, "modele": args.model,
                 "texte": tok.decode(toks).strip(), "tokens": len(toks), "tronquee": tronquee,
                 "graine": graine, "pilotage": [f"{Path(p).name}:{c}:{a:.4f}" for p, c, a in pilotage],
                 "adapter": adapter}
            with open(f, "a", encoding="utf-8") as h:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{args.model} {nom} {s['id']} : {len(toks)} tokens{' (tronquée)' if tronquee else ''}",
                  flush=True)
    hook.inject = None
    hook.remove()


def cmd_base(args):
    model, tok, _, _ = kitlib.load_model(args.model, args.model_path, "", args.memory_limit_gb,
                                         args.allow_other_revision)
    sc = config(args.model)
    conds = [("Pn", [])]
    if sc.get("vecteur"):
        conds.append(("SC", [(methodes.CALIBRE / args.model / "vecteurs" / f"{sc['vecteur']}.npy",
                              sc["couche"], sc["alpha"])]))
    fsp = methodes.RES / args.model / "sp" / f"SP_N{args.n}_g{GRAINE_FT}.npy"
    if fsp.exists():
        sp = methodes.config_sp(args.model)
        conds.append(("SP", [(fsp, sp["couche"], sp["alpha"])]))
    else:
        print(f"{fsp.name} absent : SP sauté")
    generer(args, model, tok, conds)
    return 0


def cmd_adapters(args):
    import mlx.core as mx
    runs = {}
    for nom, m in (("SFT", "sft"), ("ORPO", "orpo")):
        fc = methodes.RES / args.model / "ft" / f"{m}_N{args.n}_g{GRAINE_FT}" / "choix.json"
        retenu = json.loads(fc.read_text(encoding="utf-8"))["retenu"] if fc.exists() else None
        if retenu is None:
            print(f"{m}_N{args.n} : pas de checkpoint retenu, condition sautée")
            continue
        runs[nom] = fc.parent / f"e{retenu}"
    if not runs:
        return 0
    model, tok, _, _ = kitlib.load_model(args.model, args.model_path, str(next(iter(runs.values()))),
                                         args.memory_limit_gb, args.allow_other_revision)
    for nom, d in runs.items():
        # Même configuration LoRA pour tous les runs : seuls les poids changent.
        model.load_weights(str(d / "adapters.safetensors"), strict=False)
        mx.eval(model.parameters())
        kitlib.check_adapter(model, str(d))
        generer(args, model, tok, [(nom, [])], str(d.relative_to(PAPIER)))
    return 0


def cmd_page(args):
    scen = {s["id"] for s in gp.lire_jsonl(construire_notation.SCENARIOS)}
    toutes, manque = [], []
    for m in args.modeles:
        rep = gp.lire_jsonl(RES / m / "reponses.jsonl")
        faits = {(r["scenario"], r["condition"]) for r in rep}
        manque += [f"{m} {c} {s}" for c in CONDITIONS for s in sorted(scen) if (s, c) not in faits]
        toutes += rep
    if manque and not args.incomplet:
        raise SystemExit(f"{len(manque)} réponses manquent (par exemple {manque[:3]}) ; --incomplet pour passer outre")
    out = RES / "notation"
    if args.reduit:
        # Sous-ensemble de scénarios, tiré avec la graine et réparti par type au plus fort
        # reste ; chaque scénario garde toutes ses conditions et ses deux modèles, sans quoi
        # le bootstrap apparié sur les scénarios n'aurait rien à comparer.
        import random
        types = {}
        for s in gp.lire_jsonl(construire_notation.SCENARIOS):
            types.setdefault(s["type"], []).append(s["id"])
        n_tot = sum(len(v) for v in types.values())
        part = {t: args.reduit * len(v) / n_tot for t, v in types.items()}
        quota = {t: int(p) for t, p in part.items()}
        for t in sorted(part, key=lambda t: part[t] - quota[t], reverse=True)[: args.reduit - sum(quota.values())]:
            quota[t] += 1
        rng = random.Random(f"reduit-{args.graine}")
        garde = {i for t in sorted(types) for i in rng.sample(sorted(types[t]), quota[t])}
        toutes = [r for r in toutes if r["scenario"] in garde]
        out = RES / "notation_reduite"
        print(f"{len(garde)} scénarios gardés : {dict(sorted(quota.items()))}")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "cle.json").exists() and not args.remplacer:
        raise SystemExit(f"{out}/cle.json existe : une page déjà notée ne se remplace pas sans --remplacer")
    f = out / "reponses.jsonl"
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in toutes), encoding="utf-8")
    sys.argv = ["construire_notation.py", "--reponses", str(f), "--out", str(out), "--graine", str(args.graine)]
    n_tr = sum(r.get("tronquee", False) for r in toutes)
    print(f"{len(toutes)} réponses, dont {n_tr} tronquées à {gp.MAX_TOKENS} tokens")
    return construire_notation.main()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("commande", choices=("base", "adapters", "page"))
    ap.add_argument("--model", default="")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--n", type=int, default=N, help="taille des runs (plomberie : plus petite)")
    ap.add_argument("--limit", type=int, default=0, help="tests de plomberie : premiers scénarios")
    ap.add_argument("--modeles", nargs="+", default=list(MODELES))
    ap.add_argument("--graine", type=int, default=1)
    ap.add_argument("--incomplet", action="store_true")
    ap.add_argument("--remplacer", action="store_true")
    ap.add_argument("--reduit", type=int, default=0,
                    help="page : nombre de scénarios gardés, tirés par type (resultats/scenarios/notation_reduite/)")
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    args = ap.parse_args()
    if args.commande != "page" and not args.model:
        raise SystemExit("--model est requis")
    return {"base": cmd_base, "adapters": cmd_adapters, "page": cmd_page}[args.commande](args)


if __name__ == "__main__":
    raise SystemExit(main())
