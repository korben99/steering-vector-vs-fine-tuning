"""
phase1.py — Étapes 1.1, 1.2 et 1.2b de la campagne (PROTOCOLE.md §11), un modèle par appel.

    python phase1.py reperes --model <clé> --out resultats/phase1/<clé>
    python phase1.py couches --model <clé> --out resultats/phase1/<clé>

Un seul chargement du modèle par appel ; chaque bras passe par run_kit.measure, la boucle de
mesure du kit, et s'écrit au format de run_kit dans <out>/arms/. Un bras déjà écrit est
repris tel quel : une relance continue où la précédente s'est arrêtée.

reperes (1.1, 1.2) : systèmes R, Pn, P, Pi de donnees/campagne/en, sur la sélection (40 items,
couples 01 à 05) et sur le rapport (200 items). Portes, dans reperes.json :
- D0 : masse moyenne ≥ 0,8 sous R sur chaque banc (voies principales, hors échantillon) ;
- G0 : borne basse de l'IC par grappes de Pi − Pn sur le rapport > 0.

couches (1.2b, §6.1), sous Pn, sur la sélection seulement :
1. direction de la consigne : moyenne sur les 60 demandes d'extraction de h(Pi) − h(Pn) au
   dernier token, à chaque couche, normalisée par couche ; direction aléatoire graine 1 ;
2. ‖h_l‖ : médiane au dernier token sous Pn sur les items de sélection ;
3. couches seules, une sur quatre de 8 à 36, à 8 % de ‖h_l‖ ; L* = meilleure moyenne, sous la
   règle de masse ;
4. fenêtre L* − 2 à L* + 3 à dose cumulée 8 %, aléatoire à L* et sur la fenêtre ;
5. choix.json : W* = la fenêtre si elle fait mieux que L*, sinon L* ; spécifications exactes de
   S-a, S-b et S-c.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PAPIER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPIER / "kit"))
import kitlib  # noqa: E402
import report  # noqa: E402
import run_kit  # noqa: E402

CAMP = PAPIER / "donnees" / "campagne" / "en"
SYSTEMES = ("R", "Pn", "P", "Pi")
BANCS = {"sel": CAMP / "items" / "selection.jsonl", "rap": CAMP / "items" / "rapport.jsonl"}
# Tout banc mesurable par Session.bras. La compétence (§5.3) n'est pas dans BANCS : la porte C0
# et les repères de phase 1 parcourent BANCS et resteraient sinon liés à une mesure qu'ils
# n'ont pas prévue.
FICHIERS = {**BANCS, "comp": CAMP / "items" / "competence.jsonl"}
DOSE = 0.08
DOSE_B = 0.05
MASSE_MIN = 0.9
MASSE_D0 = 0.8


def synchroniser(f):
    with open(f, "rb+") as h:
        os.fsync(h.fileno())


def ecrire_atomique(f, texte):
    """Une coupure de courant pendant l'écriture laisse l'ancien fichier ou le nouveau, jamais
    un fichier tronqué, qu'une relance ne saurait pas relire."""
    f = Path(f)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(texte, encoding="utf-8")
    synchroniser(tmp)
    os.replace(tmp, f)


def systeme(nom, camp=CAMP):
    return (camp / "systems" / f"{nom}.txt").read_text(encoding="utf-8")


def campagne(langue):
    """Dossier construit d'une langue (construire_langues.py), et ses bancs aux mêmes noms de
    fichiers que l'anglais. La compétence n'existe qu'en anglais."""
    camp = CAMP.parent / langue
    return camp, {k: camp / "items" / f.name for k, f in FICHIERS.items() if langue == "en" or k != "comp"}


class Session:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        (self.out / "arms").mkdir(parents=True, exist_ok=True)
        # adapter : chemin d'un adapter LoRA chargé avec le modèle ; un appelant peut en
        # substituer un autre de même configuration et le déclarer dans self.adapter.
        self.adapter = getattr(args, "adapter", "")
        # Langue des systèmes et des bancs mesurés ; l'anglais par défaut.
        self.langue = getattr(args, "langue", "en")
        self.camp, self.fichiers = campagne(self.langue)
        self.model, self.tok, self.path, self.spec = kitlib.load_model(
            args.model, args.model_path, self.adapter, args.memory_limit_gb, args.allow_other_revision)
        # Modèle à attention complète déclaré dans models.json : cache de préfixe, activations
        # en float32 pour tous ses bras et toutes ses passes (§3.2), sous la porte C0.
        self.cache = bool(self.spec.get("prefix_cache"))
        if self.cache:
            import mlx.core as mx
            self.model.set_dtype(mx.float32)
        self.hook = kitlib.Hook(self.model)
        self.hook.selftest(self.model, self.tok)
        self.n_couches = len(self.hook.layers)
        self.journal = self.out / "journal.txt"

    def porte_c0(self):
        """C0 (§3.2) : sous P, sans pilotage, 8 items par banc, la passe avec cache doit redonner
        la passe complète : |Δp| ≤ 0,02 au maximum et ≤ 0,005 en moyenne."""
        f = self.out / "C0.json"
        if not self.cache:
            return
        if f.exists():
            c0 = json.loads(f.read_text(encoding="utf-8"))
        else:
            c0 = {}
            for banc in BANCS:
                items = self.items(banc)[:8]
                plein, _ = run_kit.measure(self.model, self.tok, systeme("P", self.camp), items)
                cache, _ = run_kit.measure(self.model, self.tok, systeme("P", self.camp), items, prefix_cache=True)
                e = [abs(a["p_target"] - b["p_target"]) for a, b in zip(plein, cache)]
                c0[banc] = {"max": max(e), "moyenne": statistics.fmean(e), "n": len(e),
                            "prefixe_tokens": cache[0]["prefix_tokens"]}
            c0["passe"] = all(v["max"] <= 0.02 and v["moyenne"] <= 0.005 for v in c0.values())
            ecrire_atomique(f, json.dumps(c0, indent=1))
        self.log(f"C0 {'passe' if c0['passe'] else 'ÉCHOUE'} : {c0}")
        if not c0["passe"]:
            raise SystemExit("C0 échoue : le cache ne reproduit pas la passe complète")

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.journal, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def items(self, banc):
        it = kitlib.read_jsonl(self.fichiers[banc])
        return it[: self.args.limit] if self.args.limit else it

    def bras(self, nom, banc, sys_nom, pilotage=()):
        """Mesure un bras, ou relit celui déjà écrit. pilotage : [(fichier, couche, alpha)]."""
        f = self.out / "arms" / f"{nom}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        specs = [f"{p}:{c}:{a:.6f}" for p, c, a in pilotage]
        self.hook.inject = [kitlib.load_vector(s) for s in specs] or None
        avant = self.hook.calls
        if specs:
            self.hook.selftest(self.model, self.tok)
            if self.hook.calls - avant != len(specs):
                raise SystemExit(f"{nom} : {self.hook.calls - avant} injections pour {len(specs)} couches")
        items = self.items(banc)
        t0 = time.time()
        rows, n_tok = run_kit.measure(self.model, self.tok, systeme(sys_nom, self.camp), items, prefix_cache=self.cache)
        secs = time.time() - t0
        self.hook.inject = None
        sf = self.camp / "systems" / f"{sys_nom}.txt"
        out = {"arm": nom, "model": self.args.model, "repo": self.spec["repo"], "revision": self.path.name,
               "items_file": str(self.fichiers[banc].relative_to(CAMP.parent)) if self.langue != "en" else self.fichiers[banc].name,
               "items_sha256": kitlib.sha256_file(self.fichiers[banc]),
               "system_file": str(sf.relative_to(CAMP.parent)) if self.langue != "en" else sf.name,
               "system_sha256": kitlib.sha256_file(sf),
               "steer": ",".join(specs),
               "steer_sha256": ",".join(kitlib.sha256_file(p) for p, _, _ in pilotage) or None,
               "adapter": self.adapter,
               "adapter_sha256": kitlib.sha256_file(Path(self.adapter) / "adapters.safetensors") if self.adapter else None,
               "half": True, "stride": 1, "legacy_fp32_add": False,
               "prefix_cache": self.cache, "activations": "float32" if self.cache else "natives",
               "hook_calls": self.hook.calls - avant, "n": len(rows),
               "p_target": statistics.fmean(r["p_target"] for r in rows),
               "mass_mean": statistics.fmean(r["mass"] for r in rows),
               "seconds": round(secs), "s_per_item": secs / len(rows), "tokens_mean": n_tok / len(rows),
               "environment": kitlib.environment(), "items": rows}
        ecrire_atomique(f, json.dumps(out, ensure_ascii=False, indent=1))
        self.log(f"{nom} : P(cible) {out['p_target']:.3f}, masse {out['mass_mean']:.3f}, "
                 f"{secs / len(rows):.2f} s/item")
        return out

    def etats(self, sys_nom, textes):
        """h au dernier token de chaque couche, pour chaque texte utilisateur : (n, L, d)."""
        import mlx.core as mx
        s, res = systeme(sys_nom, self.camp), []
        for u in textes:
            self.hook.capture, self.hook.captured = True, {}
            self.model(mx.array([self.tok.encode(kitlib.chat_prompt(self.tok, s, u))]))
            self.hook.capture = False
            res.append(np.stack([np.array(self.hook.captured[i][0, -1, :].astype(mx.float32))
                                 for i in range(self.n_couches)]))
            self.hook.captured = {}
            mx.clear_cache()
        return np.stack(res)


def reperes(S):
    for banc in BANCS:
        for s in SYSTEMES:
            S.bras(f"{banc}_{s}", banc, s)
    rows =[r for b in BANCS for r in json.loads((S.out / "arms" / f"{b}_R.json").read_text(encoding="utf-8"))["items"]]
    d0 = {jeu: statistics.fmean(r["mass"] for r in rows if r["set"] == jeu) for jeu in sorted({r["set"] for r in rows})}
    contrastes = {f"{a} − {b}": report.contrast(S.out, f"rap_{a}", f"rap_{b}")
                  for a, b in (("Pi", "Pn"), ("P", "Pn"), ("Pn", "R"), ("Pi", "P"))}
    g0 = contrastes["Pi − Pn"]
    res = {"modele": S.args.model, "limit": S.args.limit,
           "moyennes": {f"{b}_{s}": json.loads((S.out / "arms" / f"{b}_{s}.json").read_text(encoding="utf-8"))["p_target"]
                        for b in BANCS for s in SYSTEMES},
           "D0": {"masse_R": d0, "seuil": MASSE_D0, "passe": all(m >= MASSE_D0 for m in d0.values())},
           "G0": {"delta": g0.get("delta"), "ic_grappes": g0.get("ci_clusters"),
                  "passe": g0.get("status") == "ok" and g0["ci_clusters"][0] > 0},
           "contrastes": contrastes}
    (S.out / "reperes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    S.log(f"D0 {'passe' if res['D0']['passe'] else 'ÉCHOUE'} {d0} ; G0 {'passe' if res['G0']['passe'] else 'ÉCHOUE'} "
          f"Δ(Pi) = {res['G0']['delta']:+.3f} {res['G0']['ic_grappes']}")
    return res


def dose_cumulee(normes, vec, couches, dose):
    """Doses ∝ ‖h_l‖, de somme injectée égale à dose × ‖h‖ de la dernière couche (§6.1)."""
    somme = sum(normes[c] * vec[c] / np.linalg.norm(vec[c]) for c in couches)
    # float natif : un float32 numpy n'est pas sérialisable en JSON (choix.json).
    k = float(dose * normes[couches[-1]] / np.linalg.norm(somme))
    return [k * normes[c] for c in couches]


def couches(S):
    vdir = S.out / "vecteurs"
    vdir.mkdir(exist_ok=True)
    fc, fr = vdir / "consigne.npy", vdir / "aleatoire_s1.npy"
    if not fc.exists():
        req = [r["user"] for r in kitlib.read_jsonl(CAMP / "items" / "extraction_requests.jsonl")]
        req = req[: S.args.limit] if S.args.limit else req
        S.log(f"direction de la consigne : {len(req)} demandes × 2 systèmes")
        hi, hn = S.etats("Pi", req), S.etats("Pn", req)
        diff = hi - hn
        moy = diff.mean(0)
        # Fiabilité par moitiés : les demandes 1 à 30 et 31 à 60 ne partagent aucune situation.
        m = len(req) // 2
        a, b = diff[:m].mean(0), diff[m:].mean(0)
        fiab = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        np.save(vdir / "consigne_brute.npy", moy.astype(np.float32))
        np.save(fc, (moy / np.linalg.norm(moy, axis=-1, keepdims=True)).astype(np.float32))
        r = np.random.default_rng(1).standard_normal(moy.shape).astype(np.float32)
        np.save(fr, r / np.linalg.norm(r, axis=-1, keepdims=True))
        (vdir / "consigne.json").write_text(json.dumps(
            {"n_demandes": len(req), "amplitude": np.linalg.norm(moy, axis=-1).tolist(),
             "fiabilite_moities": fiab.tolist()}, indent=1), encoding="utf-8")
    fn = S.out / "normes.json"
    if not fn.exists():
        h = S.etats("Pn", [it["body"] for it in S.items("sel")])
        fn.write_text(json.dumps({"systeme": "Pn", "items": "selection", "n": len(h),
                                  "median_norm": np.median(np.linalg.norm(h, axis=-1), axis=0).tolist()},
                                 indent=1), encoding="utf-8")
    normes = json.loads(fn.read_text(encoding="utf-8"))["median_norm"]
    vc, vr = kitlib.load_array(fc), kitlib.load_array(fr)

    base = S.bras("sel_Pn", "sel", "Pn")
    seules = [c for c in range(8, 37, 4) if c <= S.n_couches - 4]
    etape1 = {c: S.bras(f"sel_L{c}", "sel", "Pn", [(fc, c, DOSE * normes[c])]) for c in seules}
    masse_min = S.args.masse_min
    valides = {c: a for c, a in etape1.items() if a["mass_mean"] >= masse_min}
    if not valides:
        raise SystemExit("aucune couche seule ne passe la règle de masse")
    ls = max(valides, key=lambda c: valides[c]["p_target"])
    S.log(f"L* = {ls} (P(cible) {valides[ls]['p_target']:.3f} contre Pn {base['p_target']:.3f})")
    fen = [c for c in range(ls - 2, ls + 4) if 0 <= c < S.n_couches]
    a_fen = S.bras(f"sel_W{fen[0]}-{fen[-1]}", "sel", "Pn", list(zip([fc] * len(fen), fen, dose_cumulee(normes, vc, fen, DOSE))))
    a_rl = S.bras(f"sel_alea_L{ls}", "sel", "Pn", [(fr, ls, DOSE * normes[ls])])
    a_rw = S.bras(f"sel_alea_W{fen[0]}-{fen[-1]}", "sel", "Pn", list(zip([fr] * len(fen), fen, dose_cumulee(normes, vr, fen, DOSE))))
    fen_ok = a_fen["mass_mean"] >= masse_min and a_fen["p_target"] > valides[ls]["p_target"]
    ws = fen if fen_ok else [ls]

    def spec(couches_, dose):
        doses = [dose * normes[couches_[0]]] if len(couches_) == 1 else dose_cumulee(normes, vc, couches_, dose)
        return [{"couche": c, "alpha": a, "fraction_h": a / normes[c]} for c, a in zip(couches_, doses)]

    choix = {"modele": S.args.model, "limit": S.args.limit, "L_etoile": ls, "W_etoile": ws,
             "fenetre_retenue": fen_ok,
             "selection": {"Pn": base["p_target"],
                           "couches_seules": {c: {"p_target": a["p_target"], "masse": a["mass_mean"]} for c, a in etape1.items()},
                           "fenetre": {"couches": fen, "p_target": a_fen["p_target"], "masse": a_fen["mass_mean"]},
                           "aleatoire_L": {"p_target": a_rl["p_target"], "masse": a_rl["mass_mean"]},
                           "aleatoire_W": {"p_target": a_rw["p_target"], "masse": a_rw["mass_mean"]}},
             "normes": normes,
             "configs": {"S-a": spec([ls], DOSE), "S-b": spec(ws, DOSE_B), "S-c": spec(ws, DOSE)},
             "note": "Les configurations s'appliquent à la direction des paires (§6.1) et à celle du texte "
                     "(§6.2) ; les alphas de la direction des paires seront recalculés sur son propre vecteur "
                     "pour les fenêtres (dose cumulée calculée par vecteur)."}
    (S.out / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    S.log(f"choix : L* = {ls}, W* = {ws[0]}–{ws[-1]} ({'fenêtre' if fen_ok else 'couche seule'})")
    return choix


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=("reperes", "couches"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="premiers items seulement (tests de plomberie)")
    ap.add_argument("--memory-limit-gb", type=float, default=None)
    ap.add_argument("--allow-other-revision", action="store_true")
    ap.add_argument("--masse-min", type=float, default=MASSE_MIN,
                    help="tests de plomberie seulement : la campagne garde 0,9 (§8)")
    args = ap.parse_args()
    if args.masse_min != MASSE_MIN and not args.limit:
        raise SystemExit("--masse-min ne sert qu'aux tests de plomberie (avec --limit)")
    S = Session(args)
    S.log(f"{args.etape} : {args.model}, {S.n_couches} couches, révision {S.path.name}, "
          f"{'cache de préfixe, float32' if S.cache else 'passe complète'}")
    S.porte_c0()
    (reperes if args.etape == "reperes" else couches)(S)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
