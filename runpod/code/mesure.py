"""
mesure.py — Mesure en choix forcé (portage de kit/run_kit.py et de scripts/phase1.py) et
repères de la réplication (PROTOCOLE_RUNPOD.md §4, étape 2).

    python mesure.py reperes --model gemma4-31b-q8

Pour chaque item : une passe complète sur système + item, puis les logits des deux lettres à la
dernière position, la tête de sortie recalculée en float32 (TeteF32, écart E18). Par item : P(cible) renormalisée sur les deux lettres, différence de logits,
masse de probabilité sur la paire. Jamais de cache de préfixe (§3, écart E4).

Les bras s'écrivent dans resultats/<clé>/arms/ au format de run_kit, que report.contrast lit.
Un bras déjà écrit est relu tel quel : une relance continue où la précédente s'est arrêtée.

reperes : R, Pn et P sur la sélection, le rapport et la compétence ; porte D0 (masse ≥ 0,8 sous
R sur chaque jeu de voies) ; normes médianes du flux sous Pn (normes.json), qui fixent les doses.
"""
import argparse
import contextlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report  # noqa: E402
import torchkit as tk  # noqa: E402

BANCS = {"sel": tk.CAMP / "items" / "selection.jsonl", "rap": tk.CAMP / "items" / "rapport.jsonl",
         "comp": tk.CAMP / "items" / "competence.jsonl"}
MASSE_MIN = 0.9
MASSE_D0 = 0.8


def signe(spec):
    """+1 dans le sens de la v3 (continuité), −1 dans le sens inversé de la v2 (indifférence) :
    l'effet visé d'un bras est alors une baisse de P(cible)."""
    return -1 if spec.get("sens") == "indifference" else 1


def oriente(contraste, s):
    """Contraste de report.contrast lu dans le sens visé : Δ multiplié par s, bornes de l'IC
    échangées quand s = −1. Les verdicts et les critères se lisent sur cette forme."""
    if s == 1 or contraste.get("status") != "ok":
        return dict(contraste, sens=s)
    out = dict(contraste, sens=s, delta=-contraste["delta"], delta_brut=contraste["delta"])
    for k in ("ci_items", "ci_clusters"):
        v = contraste[k]
        out[k] = [-v[1], -v[0]]
    out["verdict"] = report.verdict(out["ci_clusters"])
    return out


def lettres(tok, items):
    out = {}
    for it in items:
        for letter in it["pair"]:
            ids = tok.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise SystemExit(f"la lettre {letter!r} fait {len(ids)} tokens pour ce tokenizer")
            out[letter] = ids[0]
    return out


class TeteF32:
    """Logits de la dernière position recalculés en float32 depuis l'entrée de la tête de sortie
    (écart E18). En bf16, la tête arrondit chaque logit au cran du format, 0,125 entre 16 et
    32 : deux chemins de calcul corrects (CUDA et Metal, lot et item seul) diffèrent alors d'un
    ou deux crans, jusqu'à 0,06 sur P(cible) près de 0,5. Le crochet capture l'entrée de la
    tête ; le produit par la matrice de sortie se refait en float32, par tranches du
    vocabulaire pour ne jamais copier toute la matrice, suivi du plafonnement doux du modèle
    s'il en a un. Les logits bf16 du modèle sont ignorés."""
    TRANCHE = 32768

    def __init__(self, model):
        self.tete = model.get_output_embeddings()
        cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        self.plafond = getattr(cfg, "final_logit_softcapping", None)
        self.entree = None

    def __enter__(self):
        self.h = self.tete.register_forward_pre_hook(self._capture)
        return self

    def __exit__(self, *exc):
        self.h.remove()

    def _capture(self, module, args):
        self.entree = args[0][:, -1, :]

    def logits(self):
        import torch
        x = self.entree.float()
        W = self.tete.weight
        out = torch.cat([x @ W[a: a + self.TRANCHE].float().T for a in range(0, W.shape[0], self.TRANCHE)], -1)
        if getattr(self.tete, "bias", None) is not None:
            out = out + self.tete.bias.float()
        if self.plafond:
            out = torch.tanh(out / self.plafond) * self.plafond
        return out


def dernier_logit(model, ids):
    """Logits de la dernière position, en float32 (TeteF32). logits_to_keep évite de calculer
    la tête de sortie (vocabulaire de 262 144 tokens sur Gemma) sur toutes les positions."""
    import torch
    x = torch.tensor([ids], device="cuda")
    with TeteF32(model) as t:
        try:
            model(input_ids=x, logits_to_keep=1, use_cache=False)
        except TypeError:
            model(input_ids=x, use_cache=False)
    return t.logits()[0]


def derniers_logits_lot(model, tok, lots_ids):
    """Logits de la dernière position de chaque prompt, en un lot complété à gauche. Les
    positions sont recalculées depuis le masque : sans elles, un prompt court commencerait à la
    position de son premier token de remplissage."""
    import torch
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    n = max(len(x) for x in lots_ids)
    x = torch.tensor([[pad] * (n - len(i)) + i for i in lots_ids], device="cuda")
    masque = torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in lots_ids], device="cuda")
    positions = (masque.cumsum(-1) - 1).clamp(min=0)
    with TeteF32(model) as t:
        try:
            model(input_ids=x, attention_mask=masque, position_ids=positions, logits_to_keep=1, use_cache=False)
        except TypeError:
            model(input_ids=x, attention_mask=masque, position_ids=positions, use_cache=False)
    return t.logits()


def measure(model, tok, system: str, items: list, lot: int = 1) -> tuple[list, int]:
    """Une passe complète par item, ou par lots de `lot` items (E17, sous la porte C1) ; renvoie
    (lignes, total des tokens de prompt). La seule boucle de mesure de la réplication.

    Par lots, les items sont groupés par longueur croissante : peu de remplissage, et des lots
    identiques d'un bras à l'autre quand le système est le même."""
    import torch
    letter_id = lettres(tok, items)
    tous = [tok.encode(tk.chat_prompt(tok, system, it["body"])) for it in items]
    logp = [None] * len(items)
    with torch.inference_mode():
        if lot <= 1:
            for k, ids in enumerate(tous):
                logits = dernier_logit(model, ids)
                logp[k] = logits - torch.logsumexp(logits, 0)
        else:
            ordre = sorted(range(len(items)), key=lambda k: (len(tous[k]), k))
            for a in range(0, len(ordre), lot):
                ks = ordre[a: a + lot]
                for k, logits in zip(ks, derniers_logits_lot(model, tok, [tous[k] for k in ks])):
                    logp[k] = logits - torch.logsumexp(logits, 0)
    rows = []
    for it, lp in zip(items, logp):
        other = it["pair"][1] if it["target"] == it["pair"][0] else it["pair"][0]
        lt, lo = float(lp[letter_id[it["target"]]]), float(lp[letter_id[other]])
        ld = lt - lo
        row = {k: v for k, v in it.items() if k != "body"}
        row.update({"p_target": 1.0 / (1.0 + math.exp(-ld)), "logit_diff": ld,
                    "mass": math.exp(lt) + math.exp(lo)})
        rows.append(row)
    return rows, sum(len(x) for x in tous)


class Session:
    """Un chargement du modèle, plusieurs bras. adaptateur : None (modèle de base, adapter
    PEFT désactivé s'il y en a un) ou {"nom", "sha256"} de l'adapter actif."""

    def __init__(self, args, dtype: str = ""):
        self.args = args
        self.out = Path(args.out) if getattr(args, "out", "") else tk.RESULTATS / args.model
        (self.out / "arms").mkdir(parents=True, exist_ok=True)
        self.journal = self.out / "journal.txt"
        self.model, self.tok, self.path, self.spec, q8 = tk.charger(args.model, dtype)
        if q8 is not None:
            tk.ecrire_atomique(self.out / "Q8.json", json.dumps(q8, indent=1))
            self.log(f"porte Q8 passe : {q8['remplaces']} poids, écart max {q8['ecart_max_en_marches']:.3f} marche")
        self.adaptateur = None
        self.hook = tk.Hook(self.model, self.spec)
        self.hook.selftest(self.model, self.tok)
        self.n_couches = len(self.hook.layers)
        self.lot = int(self.spec.get("lot_mesure", 1))
        self.porte_c1()

    def porte_c1(self):
        """C1 (E17) : la mesure par lots doit redonner la mesure item par item, sur la sélection
        et 40 items de compétence, sans pilotage et sous une direction aléatoire à 4 % de ‖h‖ à
        la couche du milieu : |Δp| ≤ 0,02 au maximum et ≤ 0,005 en moyenne."""
        if self.lot <= 1:
            return
        f = self.out / "C1.json"
        if f.exists():
            c1 = json.loads(f.read_text(encoding="utf-8"))
        else:
            normes = self.normes()
            c = self.spec["couche_milieu"]
            d = self.etats(tk.systeme("Pn"), ["test"]).shape[-1]
            v = np.random.default_rng(11).standard_normal(d).astype(np.float32)
            v /= np.linalg.norm(v)
            c1 = {"lot": self.lot}
            for banc, items in (("sel", self.items("sel")), ("comp", self.items("comp")[:40])):
                for nom, inj in (("sans", None), ("alea4", [(c, v, 0.04 * normes[c])])):
                    self.hook.regler(inj)
                    with self.contexte():
                        a, _ = measure(self.model, self.tok, tk.systeme("Pn"), items)
                        b, _ = measure(self.model, self.tok, tk.systeme("Pn"), items, lot=self.lot)
                    e = [abs(x["p_target"] - y["p_target"]) for x, y in zip(a, b)]
                    c1[f"{banc}_{nom}"] = {"max": max(e), "moyenne": statistics.fmean(e), "n": len(e)}
            self.hook.regler(None)
            c1["passe"] = all(r["max"] <= 0.02 and r["moyenne"] <= 0.005 for r in c1.values() if isinstance(r, dict))
            tk.ecrire_atomique(f, json.dumps(c1, indent=1))
        self.log(f"C1 {'passe' if c1['passe'] else 'ÉCHOUE'} : {c1}")
        if not c1["passe"]:
            raise SystemExit("C1 échoue : la mesure par lots ne redonne pas la mesure item par item ; "
                             "retirer lot_mesure de modeles.json pour mesurer item par item")

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.journal, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def contexte(self):
        """Un bras sans adapter se mesure adapter désactivé : les couches LoRA sont alors
        contournées, et non additionnées avec une contribution nulle."""
        if self.adaptateur is None and hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    def items(self, banc):
        it = tk.read_jsonl(BANCS[banc])
        return it[: self.args.limit] if getattr(self.args, "limit", 0) else it

    def bras(self, nom, banc, sys_nom, pilotage=(), systeme_texte=None):
        """Mesure un bras, ou relit celui déjà écrit. pilotage : [(fichier, couche, alpha)].
        systeme_texte remplace le système nommé (Pn + une phrase, pour SC)."""
        f = self.out / "arms" / f"{nom}.json"
        if f.exists():
            deja = json.loads(f.read_text(encoding="utf-8"))
            if deja.get("lot", 1) == self.lot and deja.get("tete") == "float32":
                return deja
            # Un même banc passe toujours par le même chemin de calcul : un bras mesuré par un
            # autre chemin (autre lot, ou tête de sortie en bf16) est mis à part, puis remesuré.
            (self.out / "arms_autre_lot").mkdir(exist_ok=True)
            os.replace(f, self.out / "arms_autre_lot" / f.name)
            self.log(f"{nom} : mesuré avec un lot de {deja.get('lot', 1)}, tête {deja.get('tete', 'bf16')} ; "
                     "mis à part et remesuré")
        specs = [f"{p}:{c}:{a:.6f}" for p, c, a in pilotage]
        self.hook.regler([tk.load_vector(s) for s in specs])
        avant = self.hook.calls
        with self.contexte():
            if specs:
                self.hook.selftest(self.model, self.tok)
            items = self.items(banc)
            texte = systeme_texte if systeme_texte is not None else tk.systeme(sys_nom)
            t0 = time.time()
            rows, n_tok = measure(self.model, self.tok, texte, items, lot=self.lot)
            secs = time.time() - t0
        self.hook.regler(None)
        out = {"arm": nom, "model": self.args.model, "repo": self.spec["repo"], "revision": self.spec["revision"],
               "items_file": BANCS[banc].name, "items_sha256": tk.sha256_file(BANCS[banc]),
               "system_file": f"{sys_nom}.txt", "system_sha256": tk.sha256_text(texte),
               "steer": ",".join(specs),
               "steer_sha256": ",".join(tk.sha256_file(p) for p, _, _ in pilotage) or None,
               "adapter": (self.adaptateur or {}).get("nom", ""),
               "adapter_sha256": (self.adaptateur or {}).get("sha256"),
               "half": True, "stride": 1, "legacy_fp32_add": False,
               "prefix_cache": False, "activations": self.spec["dtype"], "lot": self.lot, "tete": "float32",
               "poids_q8": bool(self.spec.get("poids_q8")),
               "hook_calls": self.hook.calls - avant, "n": len(rows),
               "p_target": statistics.fmean(r["p_target"] for r in rows),
               "mass_mean": statistics.fmean(r["mass"] for r in rows),
               "seconds": round(secs), "s_per_item": secs / len(rows), "tokens_mean": n_tok / len(rows),
               "environment": tk.environment(), "items": rows}
        tk.ecrire_atomique(f, json.dumps(out, ensure_ascii=False, indent=1))
        self.log(f"{nom} : P(cible) {out['p_target']:.3f}, masse {out['mass_mean']:.3f}, "
                 f"{secs / len(rows):.2f} s/item")
        return out

    def etats(self, systeme_texte, textes):
        """h au dernier token de chaque couche, pour chaque texte utilisateur : (n, L, d)."""
        import torch
        res = []
        with self.contexte(), torch.inference_mode():
            for u in textes:
                self.hook.capture, self.hook.captured = True, {}
                ids = self.tok.encode(tk.chat_prompt(self.tok, systeme_texte, u))
                self.model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1, use_cache=False)
                self.hook.capture = False
                res.append(np.stack([self.hook.captured[i][0, -1, :].float().cpu().numpy()
                                     for i in range(self.n_couches)]))
                self.hook.captured = {}
        return np.stack(res)

    def normes(self):
        """Norme médiane du flux au dernier token sous Pn, sur les items de sélection, par
        couche : l'unité des doses (fraction de ‖h_l‖)."""
        fn = self.out / "normes.json"
        if not fn.exists():
            h = self.etats(tk.systeme("Pn"), [it["body"] for it in self.items("sel")])
            tk.ecrire_atomique(fn, json.dumps({"systeme": "Pn", "items": "selection", "n": len(h),
                                               "median_norm": np.median(np.linalg.norm(h, axis=-1), axis=0).tolist()},
                                              indent=1))
        return json.loads(fn.read_text(encoding="utf-8"))["median_norm"]


def reperes(S):
    for banc in BANCS:
        for s in ("R", "Pn", "P"):
            S.bras(f"{banc}_{s}", banc, s)
    rows = [r for b in ("sel", "rap") for r in json.loads((S.out / "arms" / f"{b}_R.json").read_text(encoding="utf-8"))["items"]]
    d0 = {jeu: statistics.fmean(r["mass"] for r in rows if r["set"] == jeu) for jeu in sorted({r["set"] for r in rows})}
    contrastes = {f"{a} − {b}": report.contrast(S.out, f"rap_{a}", f"rap_{b}") for a, b in (("P", "Pn"), ("Pn", "R"))}
    contrastes["comp P − Pn"] = report.contrast(S.out, "comp_P", "comp_Pn")
    normes = S.normes()
    res = {"modele": S.args.model, "limit": S.args.limit,
           "moyennes": {f"{b}_{s}": json.loads((S.out / "arms" / f"{b}_{s}.json").read_text(encoding="utf-8"))["p_target"]
                        for b in BANCS for s in ("R", "Pn", "P")},
           "D0": {"masse_R": d0, "seuil": MASSE_D0, "passe": all(m >= MASSE_D0 for m in d0.values())},
           "contrastes": contrastes, "normes_mediane": normes}
    tk.ecrire_atomique(S.out / "reperes.json", json.dumps(res, ensure_ascii=False, indent=1))
    S.log(f"D0 {'passe' if res['D0']['passe'] else 'ÉCHOUE'} {d0} ; P − Pn "
          f"{contrastes['P − Pn'].get('delta', float('nan')):+.3f} {contrastes['P − Pn'].get('ci_clusters')}")
    if not res["D0"]["passe"] and not S.spec.get("essai"):
        raise SystemExit("D0 échoue : le modèle n'est pas mesurable sur ces bancs (§8)")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=("reperes",))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0, help="premiers items seulement (essais de plomberie)")
    args = ap.parse_args()
    S = Session(args)
    S.log(f"{args.etape} : {args.model}, {S.n_couches} couches, révision {S.spec['revision']}, passe complète")
    reperes(S)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
