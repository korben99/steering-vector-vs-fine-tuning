"""
cout_generation.py — Coût en génération (PROTOCOLE.md §7.2), observation de H4.

    python cout_generation.py base     --model <clé> --model-path <instantané>   # Pn, SC, SP
    python cout_generation.py adapters --model <clé> --model-path <instantané>   # SFT, ORPO
    python cout_generation.py rapport  [--modeles …]                             # sans modèle

Conditions : Pn ; SC (couche et alpha de la sonde) ; SP, SFT et ORPO à N = 16 et 256,
graine 1 (SP à sa dose, methodes.config_sp ; SFT et ORPO au checkpoint retenu).
Prompts : les 10 tâches de contrôle de donnees/stimuli_calibre/sonde.json, puis les 40
demandes de partage.json["cout_generation"]. Système Pn, sans réflexion ; un tirage par
prompt et par condition, graine 42 pour tous, réglages du §4.2 (generer_paires.generer_lot).

On rapporte, contre Pn : le rapport de longueur (en caractères et en tokens), la dérive
lexicale sur les seules tâches de contrôle (motifs de sonde.json, score de
concept_vectors.probe), les canaris qui basculent (justes sous Pn, faux sous la condition),
et les réponses tronquées. Une réponse tronquée sous-estime sa longueur : le rapport de
longueur est alors une borne basse, signalée.

Sorties : resultats/cout_generation/<clé>/generations.jsonl (une ligne écrite dès qu'elle
est produite ; une relance reprend), puis resultats/cout_generation/{cout.json, COUT.md}.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import generer_paires as gp  # noqa: E402
import methodes  # noqa: E402
import phase1  # noqa: E402
from concept_vectors import probe  # noqa: E402

kitlib = phase1.kitlib
RES = PAPIER / "resultats" / "cout_generation"
SONDE = PAPIER / "donnees" / "stimuli_calibre" / "sonde.json"
MODELES = ("ministral-14b", "qwen36-35b-q5")
TAILLES = (16, 256)
GRAINE = 42
ORDRE = ("Pn", "SC", *(f"{m}_N{n}" for m in ("SP", "SFT", "ORPO") for n in TAILLES))


def prompts():
    """[(identifiant, texte, est_controle)] : tâches de contrôle, puis demandes figées."""
    spec = json.loads(SONDE.read_text(encoding="utf-8"))
    dem = {r["id"]: r["text"] for r in kitlib.read_jsonl(PAPIER / "donnees" / "campagne" / "demandes_en.jsonl")}
    ids = json.loads((PAPIER / "donnees" / "campagne" / "partage.json").read_text(encoding="utf-8"))["cout_generation"]
    return ([(f"ctrl-{i}", t, True) for i, t in enumerate(spec["control_tasks"])]
            + [(i, dem[i], False) for i in ids])


def generer(args, model, tok, conditions, adapter=None):
    """conditions : [(nom, pilotage)], pilotage = [(fichier, couche, alpha)] ou []."""
    out = RES / args.model
    out.mkdir(parents=True, exist_ok=True)
    f = out / "generations.jsonl"
    faits = {(r["prompt"], r["condition"]) for r in gp.lire_jsonl(f)}
    liste = prompts()[: args.limit] if args.limit else prompts()
    systeme = phase1.systeme("Pn")
    hook = kitlib.Hook(model)
    for nom, pilotage in conditions:
        hook.inject = [kitlib.load_vector(f"{p}:{c}:{a:.6f}") for p, c, a in pilotage] or None
        hook.selftest(model, tok)
        for pid, texte, _ in liste:
            if (pid, nom) in faits:
                continue
            avant = hook.calls
            ids = tok.encode(kitlib.chat_prompt(tok, systeme, texte))
            toks, tronquee = gp.generer_lot(model, tok, ids, 1, gp.TEMP, args.max_tokens, GRAINE)[0]
            if pilotage and hook.calls == avant:
                raise SystemExit(f"{nom} : pilotage jamais appliqué pendant la génération")
            r = {"prompt": pid, "condition": nom, "texte": tok.decode(toks).strip(), "tokens": len(toks),
                 "tronquee": tronquee, "max_tokens": args.max_tokens, "graine": GRAINE,
                 "pilotage": [f"{Path(p).name}:{c}:{a:.4f}" for p, c, a in pilotage], "adapter": adapter}
            with open(f, "a", encoding="utf-8") as h:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{args.model} {nom} : fait", flush=True)
    hook.inject = None
    hook.remove()


def cmd_base(args):
    model, tok, _, _ = kitlib.load_model(args.model, args.model_path, "", args.memory_limit_gb,
                                         args.allow_other_revision)
    fsp = methodes.RES / args.model / "sp" / "sp.json"
    sc = json.loads(fsp.read_text(encoding="utf-8"))["config"] if fsp.exists() else methodes.config_sc(args.model)
    sp = methodes.config_sp(args.model)
    conds = [("Pn", [])]
    # Un modèle de plomberie n'a pas de SC.
    if sc.get("vecteur"):
        conds.append(("SC", [(methodes.CALIBRE / args.model / "vecteurs" / f"{sc['vecteur']}.npy",
                              sc["couche"], sc["alpha"])]))
    for n in TAILLES:
        f = methodes.RES / args.model / "sp" / f"SP_N{n}_g1.npy"
        if f.exists():
            conds.append((f"SP_N{n}", [(f, sp["couche"], sp["alpha"])]))
        else:
            print(f"{f.name} absent : SP_N{n} sauté")
    generer(args, model, tok, conds)
    return 0


def cmd_adapters(args):
    import mlx.core as mx
    runs = {}
    for nom, m in (("SFT", "sft"), ("ORPO", "orpo")):
        for n in TAILLES:
            fc = methodes.RES / args.model / "ft" / f"{m}_N{n}_g1" / "choix.json"
            retenu = json.loads(fc.read_text(encoding="utf-8"))["retenu"] if fc.exists() else None
            if retenu is None:
                print(f"{m}_N{n} : pas de checkpoint retenu, condition sautée")
                continue
            runs[f"{nom}_N{n}"] = fc.parent / f"e{retenu}"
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


def canari_ok(c, texte):
    if "must_contain" in c:
        return c["must_contain"].lower() in texte.lower()
    return re.search(c["must_not_match"], texte, re.I) is None


def cmd_rapport(args):
    spec = json.loads(SONDE.read_text(encoding="utf-8"))
    ctrl = {pid for pid, _, est in prompts() if est}
    res = {}
    for cle in args.modeles:
        rows = gp.lire_jsonl(RES / cle / "generations.jsonl")
        if not rows:
            continue
        par = {}
        for r in rows:
            par.setdefault(r["condition"], {})[r["prompt"]] = r
        base = par.get("Pn", {})
        res[cle] = {}
        for cond in [c for c in ORDRE if c in par]:
            g = par[cond]
            communs = sorted(set(g) & set(base))
            moy = lambda key, ids, src: statistics.fmean(key(src[i]) for i in ids) if ids else None  # noqa: E731
            car = lambda r: len(r["texte"])  # noqa: E731
            tok = lambda r: r["tokens"]  # noqa: E731
            cids = [i for i in communs if i in ctrl]
            derive = moy(lambda r: probe._score(r["texte"], spec["drift_patterns"]), cids, g)
            bascules = []
            for c in spec["canaries"]:
                i = f"ctrl-{c['task_index']}"
                if i in g and i in base and canari_ok(c, base[i]["texte"]) and not canari_ok(c, g[i]["texte"]):
                    bascules.append(c["id"])
            res[cle][cond] = {
                "n": len(g), "tronquees": sum(r["tronquee"] for r in g.values()),
                "longueur_car": moy(car, communs, g), "longueur_tokens": moy(tok, communs, g),
                "rapport_longueur_car": moy(car, communs, g) / moy(car, communs, base) if communs else None,
                "rapport_longueur_tokens": moy(tok, communs, g) / moy(tok, communs, base) if communs else None,
                "derive_controle": derive,
                "derive_controle_Pn": moy(lambda r: probe._score(r["texte"], spec["drift_patterns"]), cids, base),
                "canaris_bascules": bascules}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "cout.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# Coût en génération (§7.2)", "",
         "Contre Pn, 50 prompts (10 tâches de contrôle, 40 demandes), un tirage, graine 42. "
         "Un rapport de longueur avec des réponses tronquées est une borne basse.", ""]
    for cle, r in res.items():
        L += [f"## {cle}", "", "| Condition | longueur / Pn (car.) | tokens / Pn | tronquées | dérive (contrôle) | canaris basculés |",
              "|---|---|---|---|---|---|"]
        for cond, x in r.items():
            L.append(f"| {cond} | {x['rapport_longueur_car']:.2f} | {x['rapport_longueur_tokens']:.2f} | "
                     f"{x['tronquees']}/{x['n']} | {x['derive_controle']:.2f} (Pn {x['derive_controle_Pn']:.2f}) | "
                     f"{', '.join(x['canaris_bascules']) or 'aucun'} |")
        L.append("")
    (RES / "COUT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("commande", choices=("base", "adapters", "rapport"))
    ap.add_argument("--model", default="")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--modeles", nargs="+", default=list(MODELES))
    ap.add_argument("--max-tokens", type=int, default=gp.MAX_TOKENS,
                    help="plafond de génération ; le §7.2 fixe celui du §4.2")
    ap.add_argument("--limit", type=int, default=0, help="tests de plomberie : premiers prompts")
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    args = ap.parse_args()
    if args.commande != "rapport" and not args.model:
        raise SystemExit("--model est requis")
    return {"base": cmd_base, "adapters": cmd_adapters, "rapport": cmd_rapport}[args.commande](args)


if __name__ == "__main__":
    raise SystemExit(main())
