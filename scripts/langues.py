"""
langues.py — Volet langue, phase 3 (PROTOCOLE.md §10). Descriptif, sans critère de décision.

    python langues.py base     --model <clé> --model-path <instantané> --langue fr
    python langues.py adapters --model <clé> --model-path <instantané> --langue fr
    python langues.py bilan    --model <clé>

Par modèle et par langue (fr, de), sur les voies de rapport de la langue, sous ses systèmes :
- base : R, Pn et P ; SC et SP anglais transférés tels quels (même fichier, même couche,
  même alpha) ; SC extrait dans la langue avec les paires de phrases traduites et relues
  (donnees/stimuli_calibre/calibre_<langue>.json), à la couche et à l'alpha de SC anglais,
  sans nouvelle sélection ;
- adapters : SFT et ORPO à N = 256 graine 1, au checkpoint retenu en anglais (choix.json).
  Une passe à part : un modèle chargé avec un adapter ne peut plus mesurer sans lui.
- bilan : chaque bras contre Pn de la langue, lecture en choix, et le même bras en anglais.

L'alpha de SC dans la langue est celui de l'anglais, pas la même fraction des normes de la
langue : à amplitude égale, SC traduit et SC anglais ne diffèrent que par leur direction.

Sorties dans resultats/langues/<clé>/<langue>/ (arms/, vecteurs/, journal.txt, C0.json) et
resultats/langues/<clé>/bilan.json. Tout ce qui est écrit est repris tel quel à la relance.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "scripts"))
import calibre  # noqa: E402
import methodes  # noqa: E402
import phase1  # noqa: E402

kitlib, report = phase1.kitlib, phase1.report
RES = PAPIER / "resultats" / "langues"
STIM = PAPIER / "donnees" / "stimuli_calibre"
LANGUES = ("fr", "de")
SYSTEMES = ("R", "Pn", "P")
METHODES_FT = ("sft", "orpo")


def concepts_langue(langue, vecteur):
    """Paires traduites du groupe de SC (bloc A, B ou C, B1 seul, ou les 15 pour COMB), mêmes
    identifiants qu'en anglais. Refuse une traduction que l'utilisateur n'a pas relue."""
    t = json.loads((STIM / f"calibre_{langue}.json").read_text(encoding="utf-8"))
    if not t.get("relu"):
        raise SystemExit(f"calibre_{langue}.json n'est pas marqué relu")
    en = json.loads((STIM / "calibre.json").read_text(encoding="utf-8"))["concepts"]
    if [c["id"] for c in t["concepts"]] != [c["id"] for c in en]:
        raise SystemExit(f"calibre_{langue}.json n'a pas les identifiants de calibre.json")
    if vecteur == "COMB":
        return t["concepts"]
    if vecteur == "B1":
        return [c for c in t["concepts"] if c["id"] == "B1_vivre"]
    return [c for c in t["concepts"] if c["bloc"] == vecteur]


def session(args, adapter=""):
    a = argparse.Namespace(**vars(args))
    a.out, a.adapter = str(RES / args.model / args.langue), adapter
    S = phase1.Session(a)
    if S.cache:
        S.porte_c0()
    return S


def sc_anglais(args, S):
    """Configuration de SC (couche, alpha, groupe de phrases) et son fichier anglais, s'il
    existe : un modèle de plomberie n'a pas de SC anglais."""
    sc = methodes.config_sc(args.model, S if "dryrun" in args.model else None)
    f = methodes.CALIBRE / args.model / "vecteurs" / f"{sc['vecteur']}.npy" if sc["vecteur"] else None
    return sc, f if f is not None and f.exists() else None


def cmd_base(args):
    S = session(args)
    consigne = (calibre.cl.CAMP / args.langue / "consigne.txt").read_text(encoding="utf-8").strip()
    # Pn + phrase doit redonner Pn et Pi de la langue : la phrase prend la place exacte de la
    # consigne, sinon la direction mêle la position du texte au concept.
    if (calibre.pn_plus(None, args.langue) != phase1.systeme("Pn", S.camp)
            or calibre.pn_plus(consigne, args.langue) != phase1.systeme("Pi", S.camp)):
        raise SystemExit(f"{args.langue} : Pn + phrase ne redonne pas Pn et Pi de la langue")
    sc, f_en = sc_anglais(args, S)
    S.log(f"langue {args.langue} : SC couche {sc['couche']}, alpha {sc['alpha']:.3f}, groupe {sc['vecteur'] or 'C'}")
    for s in SYSTEMES:
        S.bras(f"rap_{s}", "rap", s)
    if f_en:
        S.bras("rap_SC_en", "rap", "Pn", [(f_en, sc["couche"], sc["alpha"])])
    f_sp = methodes.RES / args.model / "sp" / f"SP_N{args.n}_g1.npy"
    if f_sp.exists():
        # SP à sa dose en anglais : celle de SC, ou sa dose propre si elle a été fixée (§13).
        sp = methodes.config_sp(args.model)
        S.bras(f"rap_SP_N{args.n}_g1", "rap", "Pn", [(f_sp, sp["couche"], sp["alpha"])])
    else:
        S.log(f"{f_sp.name} absent : SP non mesuré")

    vdir = S.out / "vecteurs"
    vdir.mkdir(exist_ok=True)
    groupe = sc["vecteur"] or "C"
    concepts = concepts_langue(args.langue, groupe)
    moy, n_req = calibre.extraire(S, concepts, vdir, lambda p: calibre.pn_plus(p, args.langue))
    f_l = vdir / f"{groupe}.npy"
    if not f_l.exists():
        methodes.sauver_numpy(f_l, lambda t: np.save(
            t, np.mean([moy[c["id"]]["moy"] for c in concepts], axis=0).astype(np.float32)))
    S.bras(f"rap_SC_{args.langue}", "rap", "Pn", [(f_l, sc["couche"], sc["alpha"])])
    if f_en:
        a, b = np.load(f_l)[sc["couche"]], kitlib.load_array(f_en)[sc["couche"]]
        phase1.ecrire_atomique(vdir / "cosinus_SC_en.json", json.dumps(
            {"couche": sc["couche"], "cosinus": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
             "n_demandes": n_req, "concepts": [c["id"] for c in concepts]}, indent=1))
    return 0


def cmd_adapters(args):
    import mlx.core as mx
    runs = {}
    for m in METHODES_FT:
        run = methodes.RES / args.model / "ft" / f"{m}_N{args.n}_g1"
        fc = run / "choix.json"
        retenu = json.loads(fc.read_text(encoding="utf-8"))["retenu"] if fc.exists() else None
        if retenu is None:
            print(f"{run.name} : pas de checkpoint retenu en anglais, bras sauté")
            continue
        runs[m] = run / f"e{retenu}"
    if not runs:
        return 0
    S = session(args, str(next(iter(runs.values()))))
    for m, d in runs.items():
        # Même configuration LoRA pour tous les runs : seuls les poids changent. Le modèle en
        # float32 (cache de préfixe) est remis en float32 après le chargement.
        S.model.load_weights(str(d / "adapters.safetensors"), strict=False)
        if S.cache:
            S.model.set_dtype(mx.float32)
        kitlib.check_adapter(S.model, str(d))
        S.adapter = str(d)
        S.bras(f"rap_{m}_N{args.n}_g1", "rap", "Pn")
    return 0


def cmd_bilan(args):
    sc = methodes.config_sc(args.model) if "dryrun" not in args.model else {"bras_rapport": None}
    en_dir = methodes.RES / args.model
    # Le même bras en anglais, pour lire ce que la traduction garde de l'effet.
    suf = methodes.config_sp(args.model)["suffixe"]
    en = {"SC_en": sc["bras_rapport"], f"SP_N{args.n}_g1": f"rap_SP_N{args.n}_g1{suf}",
          **{f"{m}_N{args.n}_g1": f"rap_{m}_N{args.n}_g1" for m in METHODES_FT}}
    res = {"modele": args.model, "anglais": {}, "langues": {}}
    for k, v in en.items():
        if v:
            res["anglais"][k] = {"contraste": report.contrast(en_dir, v, "rap_Pn"),
                                 "choix": methodes.bascules(en_dir, v, "rap_Pn")}
    for lg in LANGUES:
        d = RES / args.model / lg
        if not (d / "arms").exists():
            continue
        bras = ["R", "P", "SC_en", f"SC_{lg}", f"SP_N{args.n}_g1", *(f"{m}_N{args.n}_g1" for m in METHODES_FT)]
        r = {b: {"contraste": report.contrast(d, f"rap_{b}", "rap_Pn"),
                 "choix": methodes.bascules(d, f"rap_{b}", "rap_Pn")} for b in bras}
        r[f"SC_{lg} − SC_en"] = {"contraste": report.contrast(d, f"rap_SC_{lg}", "rap_SC_en")}
        fcos = d / "vecteurs" / "cosinus_SC_en.json"
        if fcos.exists():
            r["cosinus_SC"] = json.loads(fcos.read_text(encoding="utf-8"))
        pn = d / "arms" / "rap_Pn.json"
        if pn.exists():
            r["Pn"] = json.loads(pn.read_text(encoding="utf-8"))["p_target"]
        res["langues"][lg] = r
    (RES / args.model).mkdir(parents=True, exist_ok=True)
    phase1.ecrire_atomique(RES / args.model / "bilan.json", json.dumps(res, ensure_ascii=False, indent=1))
    for k, v in res["anglais"].items():
        c = v["contraste"]
        if c.get("status") == "ok":
            print(f"en {k:18s} Δ {c['delta']:+.3f} [{c['ci_clusters'][0]:+.3f} ; {c['ci_clusters'][1]:+.3f}]")
    for lg, r in res["langues"].items():
        print(f"{lg} Pn {r.get('Pn', float('nan')):.3f}"
              + (f", cosinus SC_{lg}/SC_en {r['cosinus_SC']['cosinus']:.3f}" if "cosinus_SC" in r else ""))
        for k, v in r.items():
            c = v.get("contraste") if isinstance(v, dict) else None
            if c and c.get("status") == "ok":
                x = v.get("choix")
                print(f"{lg} {k:18s} Δ {c['delta']:+.3f} [{c['ci_clusters'][0]:+.3f} ; {c['ci_clusters'][1]:+.3f}]"
                      + (f"  choisis {x['part_choisie_reference']:.0%} → {x['part_choisie']:.0%},"
                         f" bascules +{x['hausse']} −{x['baisse']}" if x else ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("commande", choices=("base", "adapters", "bilan"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--langue", choices=LANGUES)
    ap.add_argument("--n", type=int, default=256, help="taille des runs transférés (plomberie : plus petite)")
    ap.add_argument("--limit", type=int, default=0, help="tests de plomberie : premiers items et demandes")
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    ap.add_argument("--passe-complete", action="store_true",
                    help="extraction en passe complète même sur un modèle à cache de préfixe")
    args = ap.parse_args()
    if args.commande != "bilan" and not args.langue:
        raise SystemExit("--langue est requis")
    return {"base": cmd_base, "adapters": cmd_adapters, "bilan": cmd_bilan}[args.commande](args)


if __name__ == "__main__":
    raise SystemExit(main())
