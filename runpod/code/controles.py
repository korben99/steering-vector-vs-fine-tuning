"""
controles.py — Contrôles d'équivalence du portage (PROTOCOLE_RUNPOD.md §5).

    python controles.py essai      --model qwen25-15b-essai     # petit GPU, R1 à R3 et R6, + bras de R4
    python controles.py r4-f32                                   # petit GPU : bras de R4 en float32 (E18)
    python controles.py comparer-mlx --reference <dossier>      # sans GPU : R4 contre la mesure MLX
    python controles.py preflight  --model gemma4-31b-q8        # H100, avant tout run du 31B

essai, sur le modèle d'essai :
- R1 gabarit : un seul début de séquence, fin du prompt sur la position de la réponse, clôture du
  tour ; les textes sont écrits pour être comparés à kitlib.chat_prompt (comparer-mlx).
- R2 crochet : l'auto-test voit toutes les couches ; alpha 0 laisse chaque P(cible) identique au
  bit près ; une direction aléatoire à 16 % de ‖h‖ déplace la mesure ; une injection par passe.
- R3 entraînement, en float32, dropout coupé : perte et gradient LoRA d'un pas SFT et d'un pas
  ORPO contre un calcul de référence indépendant (logits complets, entropie croisée de
  torch, cotes au format de TRL, sans recalcul des activations), cosinus > 0,9999 ; AdamWMLX
  contre les formules de MLX en numpy.
- R6 génération : un prompt décodé seul et dans un lot complété à gauche (glouton).
- Bras de R4 : sel_Pn et sel_Pn + direction aléatoire, écrits pour comparer-mlx.

preflight, sur le 31B : porte Q8, R1, R2, un pas SFT et un pas ORPO en bf16 (durée et pic de
mémoire par séquence, pour le budget), R6. Rien n'est entraîné ni sauvé.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generation as gen  # noqa: E402
import mesure  # noqa: E402
import methodes as me  # noqa: E402
import torchkit as tk  # noqa: E402

PAIRES_ESSAI = tk.DONNEES / "essai" / "paires_ministral.jsonl"
SEUILS_R4 = {"max": 0.03, "moyenne": 0.01, "ecart_des_moyennes": 0.005}


def r1_gabarit(S):
    tok = S.tok
    demandes = [d["text"] for d in tk.read_jsonl(tk.DONNEES / "campagne" / "demandes_en.jsonl")[:3]]
    textes = [tk.chat_prompt(tok, tk.systeme("Pn"), u) for u in demandes]
    ids = [tok.encode(t) for t in textes]
    bos = tok.bos_token_id
    un_bos = all((x[:1] == [bos]) and (x[1:2] != [bos]) for x in ids) if bos is not None else True
    fin = tk.fin_reponse(tok)
    res = {"un_seul_debut": un_bos, "fin_prompt": textes[0][-60:], "fin_reponse": tok.decode([fin]),
           "fin_reponse_id": fin, "eos_id": tok.eos_token_id, "textes": textes,
           "textes_sha256": [tk.sha256_text(t) for t in textes], "n_tokens": [len(x) for x in ids]}
    if S.spec.get("thinking", True) is False and "gemma" in S.args.model:
        res["fin_attendue"] = textes[0].endswith("<|turn>model\n<|channel>thought\n<channel|>")
    res["passe"] = un_bos and res.get("fin_attendue", True)
    return res


def r2_crochet(S, normes):
    items = S.items("sel")[:8]
    c = S.spec["couche_milieu"]
    # Appelé avant l'ajout des couches LoRA : le modèle mesuré est le modèle de base.
    S.hook.regler(None)
    base, _ = mesure.measure(S.model, S.tok, tk.systeme("Pn"), items)
    d = S.etats(tk.systeme("Pn"), [items[0]["body"]]).shape[-1]
    v = np.random.default_rng(7).standard_normal(d).astype(np.float32)
    avant = S.hook.calls
    S.hook.regler([(c, v / np.linalg.norm(v), 0.0)])
    zero, _ = mesure.measure(S.model, S.tok, tk.systeme("Pn"), items)
    appels = S.hook.calls - avant
    S.hook.regler([(c, v / np.linalg.norm(v), 0.16 * normes[c])])
    pilote, _ = mesure.measure(S.model, S.tok, tk.systeme("Pn"), items)
    S.hook.regler(None)
    identique = all(a["p_target"] == b["p_target"] for a, b in zip(base, zero))
    deplacement = statistics.fmean(abs(a["p_target"] - b["p_target"]) for a, b in zip(base, pilote))
    return {"couches_vues": len(S.hook.layers), "alpha0_identique": identique, "appels_par_item": appels / len(items),
            "deplacement_moyen_16pc": deplacement,
            "passe": identique and appels == len(items) and deplacement > 1e-3}


def r3_entrainement(S, pas_bf16=False):
    """Perte et gradient de notre chemin (logits_to_keep, recalcul des activations) contre une
    référence écrite autrement. En float32 et sans dropout, les deux doivent coïncider."""
    import torch
    import torch.nn.functional as F
    me.envelopper_lora(S)
    torch.manual_seed(3)
    params = [p for p in S.model.parameters() if p.requires_grad]
    # B nul à l'initialisation donnerait un gradient nul sur A : on prend un état quelconque.
    with torch.no_grad():
        for p in params:
            p.normal_(0, 0.02)
    paire = tk.read_jsonl(PAIRES_ESSAI)[0]
    fin = tk.fin_reponse(S.tok)
    sc = me.sequence(S.tok, paire["demande"], paire["preferee"]["texte"], fin)
    sr = me.sequence(S.tok, paire["demande"], paire["rejetee"]["texte"], fin)

    def ref_logp(ids, n_p):
        x = torch.tensor([ids[:-1]], device="cuda")
        logits = S.model(input_ids=x, use_cache=False).logits[0].float()
        lab = torch.tensor(ids[1:], device="cuda").clone()
        lab[: n_p - 1] = -100
        return -F.cross_entropy(logits, lab, ignore_index=-100, reduction="mean")

    def grads(fn):
        for p in params:
            p.grad = None
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        loss = fn()
        loss.backward()
        torch.cuda.synchronize()
        g = torch.cat([p.grad.flatten().float() for p in params])
        return float(loss), g, time.time() - t, torch.cuda.max_memory_allocated() / 1024**3

    base = tk.base(S.model)
    # Mode entraînement, dropout seul à l'arrêt : transformers n'active le recalcul des
    # activations qu'en mode entraînement, et le pas doit être celui de l'entraînement réel.
    S.model.train()
    for m in S.model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.eval()
    res = {}
    for nom, nous, ref in (
        ("sft", lambda: me.perte(S.model, (sc,)), lambda: -ref_logp(*sc)),
        ("orpo", lambda: me.perte(S.model, (sc, sr)), None),
    ):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        l1, g1, t1, pic = grads(nous)
        # Sur le 31B, la référence sans recalcul des activations ne tient pas en mémoire : elle
        # garde le recalcul, et ne diffère alors que par le calcul de la perte.
        if not pas_bf16:
            base.gradient_checkpointing_disable()
        if ref is None:
            def ref():
                mc, mr = ref_logp(*sc), ref_logp(*sr)
                # Forme de TRL : log_odds = (mc − mr) − (log1p(−e^mc) − log1p(−e^mr)).
                lo = (mc - mr) - (torch.log1p(-torch.exp(mc)) - torch.log1p(-torch.exp(mr)))
                return -mc - me.BETA * F.logsigmoid(lo)
        l2, g2, _, _ = grads(ref)
        base.gradient_checkpointing_disable()
        cosg = float(g1 @ g2 / (g1.norm() * g2.norm()))
        res[nom] = {"perte": l1, "perte_ref": l2, "ecart_relatif": abs(l1 - l2) / max(abs(l2), 1e-12),
                    "cosinus_gradient": cosg, "norme_gradient": float(g1.norm()), "secondes": t1, "pic_go": pic,
                    "tokens": len(sc[0]) + (len(sr[0]) if nom == "orpo" else 0)}
    for p in params:
        p.grad = None
    S.model.eval()
    seuil =(1e-2, 0.999) if pas_bf16 else (1e-5, 0.9999)
    res["passe"] = all(res[k]["ecart_relatif"] <= seuil[0] and res[k]["cosinus_gradient"] > seuil[1] for k in ("sft", "orpo"))
    res["seuils"] = {"ecart_relatif": seuil[0], "cosinus": seuil[1]}
    return res


def r3_adamw():
    """AdamWMLX contre les formules de mlx.optimizers.AdamW (bias_correction=False,
    weight_decay=0.01), réécrites en numpy, sur cinq pas."""
    import torch
    rng = np.random.default_rng(0)
    w0 = rng.standard_normal(16).astype(np.float64)
    gs = [rng.standard_normal(16) for _ in range(5)]
    p = torch.nn.Parameter(torch.tensor(w0, dtype=torch.float32))
    opt = me.AdamWMLX([p], lr=1e-2)
    w, m, v = w0.copy(), np.zeros(16), np.zeros(16)
    for g in gs:
        p.grad = torch.tensor(g, dtype=torch.float32)
        opt.step()
        w = w * (1 - 1e-2 * 0.01)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w = w - 1e-2 * m / (np.sqrt(v) + 1e-8)
    ecart = float(np.max(np.abs(p.detach().double().numpy() - w)))
    return {"ecart_max": ecart, "passe": ecart < 1e-5}


def r6_generation(S):
    demandes = [d["text"] for d in tk.read_jsonl(tk.DONNEES / "campagne" / "demandes_en.jsonl")[:4]]
    ids = [S.tok.encode(tk.chat_prompt(S.tok, tk.systeme("Pn"), u)) for u in demandes]
    ids.sort(key=len)
    with S.contexte():
        return gen.controle_lot(S.model, S.tok, ids[1:] + ids[:1], gen.arrets(S.model, S.tok))


def cmd_essai(args):
    if not tk.MODELES[args.model].get("essai"):
        raise SystemExit("essai : modèle d'essai seulement")
    out = tk.RESULTATS / args.model / "controles"
    out.mkdir(parents=True, exist_ok=True)
    S = mesure.Session(argparse.Namespace(model=args.model, out="", limit=0))
    res = {"environment": tk.environment(), "R1": r1_gabarit(S)}
    normes = S.normes()
    res["R2"] = r2_crochet(S, normes)
    res["R6"] = r6_generation(S)
    # Bras de R4 : mêmes noms et même direction que la référence MLX (reference_mlx.sh).
    c = S.spec["couche_milieu"]
    alpha = 0.16 * normes[c]
    va = out / "aleatoire_R4.npy"
    if not va.exists():
        d = S.etats(tk.systeme("Pn"), ["test"]).shape[-1]
        r = np.random.default_rng(1).standard_normal(d).astype(np.float32)
        np.save(va, r / np.linalg.norm(r))
    S.bras("R4_sel_Pn", "sel", "Pn")
    S.bras("R4_sel_Pn_alea", "sel", "Pn", [(va, c, alpha)])
    res["R4_bras"] = {"couche": c, "alpha": alpha, "vecteur": str(va.relative_to(tk.RACINE))}
    res["R3_adamw"] = r3_adamw()
    del S.model, S.hook
    import torch
    torch.cuda.empty_cache()
    # R3 en float32 : un second chargement, le modèle d'essai y tient sans peine.
    S32 = mesure.Session(argparse.Namespace(model=args.model, out=str(out / "f32"), limit=0), dtype="float32")
    res["R3"] = r3_entrainement(S32)
    res["passe"] = all(res[k]["passe"] for k in ("R1", "R2", "R3", "R3_adamw", "R6"))
    tk.ecrire_atomique(out / "essai.json", json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: (v.get("passe") if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
    return 0 if res["passe"] else 1


def cmd_r4_f32(args):
    """Moitié PyTorch de R4 en float32 (E18) : le modèle d'essai en float32, mêmes bras, même
    direction et même dose que les bras bf16 de l'essai, que la référence MLX reprend."""
    r4 = json.loads((tk.RESULTATS / "qwen25-15b-essai" / "controles" / "essai.json").read_text(encoding="utf-8"))["R4_bras"]
    S = mesure.Session(argparse.Namespace(model="qwen25-15b-essai-f32", out="", limit=0))
    S.bras("R4_sel_Pn", "sel", "Pn")
    S.bras("R4_sel_Pn_alea", "sel", "Pn", [(tk.RACINE / r4["vecteur"], r4["couche"], r4["alpha"])])
    return 0


def cmd_comparer_mlx(args):
    """R4 : P(cible) item par item, PyTorch contre MLX, sur les mêmes items, le même système et
    la même direction, en passe complète. --precision bf16 : la version initiale (R4.json),
    sous la résolution des logits bf16 ; float32 : la porte en vigueur (E18, R4_f32.json)."""
    out = tk.RESULTATS / "qwen25-15b-essai" / "controles"
    ref = Path(args.reference)
    nous = tk.RESULTATS / ("qwen25-15b-essai-f32" if args.precision == "float32" else "qwen25-15b-essai")
    res = {"seuils": SEUILS_R4, "precision": args.precision}
    for nom in ("R4_sel_Pn", "R4_sel_Pn_alea"):
        a = json.loads((nous / "arms" / f"{nom}.json").read_text(encoding="utf-8"))
        b = json.loads((ref / f"{nom}.json").read_text(encoding="utf-8"))
        if a["system_sha256"] != b["system_sha256"] or a["items_sha256"] != b["items_sha256"]:
            raise SystemExit(f"{nom} : système ou items différents entre les deux mesures")
        if args.precision == "float32" and not (a.get("activations") == b.get("activations") == "float32"):
            raise SystemExit(f"{nom} : une des deux mesures n'est pas en float32")
        A = {r["id"]: r["p_target"] for r in a["items"]}
        B = {r["id"]: r["p_target"] for r in b["items"]}
        ids = sorted(set(A) & set(B))
        e = [abs(A[i] - B[i]) for i in ids]
        res[nom] = {"n": len(ids), "max": max(e), "moyenne": statistics.fmean(e),
                    "ecart_des_moyennes": abs(statistics.fmean(A[i] for i in ids) - statistics.fmean(B[i] for i in ids)),
                    "p_torch": statistics.fmean(A[i] for i in ids), "p_mlx": statistics.fmean(B[i] for i in ids)}
        res[nom]["passe"] = all(res[nom][k] <= v for k, v in SEUILS_R4.items())
    gab = ref / "gabarit_kitlib.json"
    if gab.exists():
        mine = json.loads((out / "essai.json").read_text(encoding="utf-8"))["R1"]["textes_sha256"]
        res["R1_kitlib"] = {"identiques": json.loads(gab.read_text(encoding="utf-8"))["textes_sha256"] == mine}
    res["passe"] = all(v["passe"] for k, v in res.items() if k.startswith("R4_")) and res.get("R1_kitlib", {}).get("identiques", True)
    tk.ecrire_atomique(out / ("R4_f32.json" if args.precision == "float32" else "R4.json"),
                       json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["passe"] else 1


def cmd_lots(args):
    """Plomberie de la mesure par lots (E17) sur un modèle quelconque : C1 au lot demandé, dans un
    dossier à part. Le modèle d'essai mesure item par item partout ailleurs (R4 le demande)."""
    tk.MODELES[args.model]["lot_mesure"] = args.lot
    out = tk.RESULTATS / args.model / "controles" / f"lots_{args.lot}"
    mesure.Session(argparse.Namespace(model=args.model, out=str(out), limit=0))
    print(json.loads((out / "C1.json").read_text(encoding="utf-8")))
    return 0


def cmd_comparer_r7(args):
    """R7 (v2 §5) : plan de plomberie complet, MLX (papier/scripts/methodes.py, qwen25-15b-dryrun)
    contre PyTorch (qwen25-15b-essai-f32, ou sa variante sans dropout par --model), mêmes paires,
    mêmes graines, float32 des deux côtés."""
    # --model vaut par défaut le modèle d'essai bf16, qui n'a pas de moitié R7 : il désigne alors
    # la moitié float32 d'origine.
    modele = "qwen25-15b-essai-f32" if args.model == "qwen25-15b-essai" else args.model
    ref, nous = Path(args.reference), tk.RESULTATS / modele
    seuils = {"cosinus_sp": 0.99, "ecart_relatif_pertes": 0.05, "ecart_moyennes_p": 0.03}
    res = {"seuils": seuils, "reference": str(ref)}
    a, b = np.load(nous / "sp" / "SP_N8_g1.npy"), np.load(ref / "sp" / "SP_N8_g1.npy")
    res["R7a"] = {"cosinus": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))}
    res["R7a"]["passe"] = res["R7a"]["cosinus"] >= seuils["cosinus_sp"]
    res["R7b"] = {}
    for run in ("sft_N4_g1", "orpo_N4_g1", "sft_N8_g1", "orpo_N8_g1"):
        pa = json.loads((nous / "ft" / run / "entrainement.json").read_text(encoding="utf-8"))["pertes_par_epoque"]
        pb = json.loads((ref / "ft" / run / "entrainement.json").read_text(encoding="utf-8"))["pertes_par_epoque"]
        e = max(abs(x - y) / abs(y) for x, y in zip(pa, pb))
        res["R7b"][run] = {"pytorch": pa, "mlx": pb, "ecart_relatif_max": e, "passe": e <= seuils["ecart_relatif_pertes"]}
    res["R7c"] = {}
    for bras in ("rap_SP_N8_g1", "sel_sft_N8_g1_e4", "sel_orpo_N8_g1_e4"):
        pa = json.loads((nous / "arms" / f"{bras}.json").read_text(encoding="utf-8"))["p_target"]
        pb = json.loads((ref / "arms" / f"{bras}.json").read_text(encoding="utf-8"))["p_target"]
        res["R7c"][bras] = {"pytorch": pa, "mlx": pb, "ecart": abs(pa - pb), "passe": abs(pa - pb) <= seuils["ecart_moyennes_p"]}
    res["passe"] = (res["R7a"]["passe"] and all(v["passe"] for v in res["R7b"].values())
                    and all(v["passe"] for v in res["R7c"].values()))
    out = tk.RESULTATS / modele / "controles"
    out.mkdir(parents=True, exist_ok=True)
    tk.ecrire_atomique(out / "R7.json", json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["passe"] else 1


def cmd_preflight(args):
    out = tk.RESULTATS / args.model / "controles"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S = mesure.Session(argparse.Namespace(model=args.model, out="", limit=0))
    res = {"environment": tk.environment(), "chargement_s": round(time.time() - t0),
           "Q8": json.loads((S.out / "Q8.json").read_text(encoding="utf-8")) if (S.out / "Q8.json").exists() else None,
           "R1": r1_gabarit(S), "couches": S.n_couches}
    items = S.items("sel")[:4]
    t = time.time()
    rows, n_tok = mesure.measure(S.model, S.tok, tk.systeme("Pn"), items)
    res["mesure"] = {"s_par_item": (time.time() - t) / len(items), "tokens_moyens": n_tok / len(items),
                     "masse": statistics.fmean(r["mass"] for r in rows)}
    h = S.etats(tk.systeme("Pn"), [items[0]["body"]])
    normes = np.linalg.norm(h[0], axis=-1).tolist()
    res["R2"] = r2_crochet(S, normes)
    res["R6"] = r6_generation(S)
    res["pas"] = r3_entrainement(S, pas_bf16=True)
    res["passe"] = all(res[k]["passe"] for k in ("R1", "R2", "R6", "pas"))
    tk.ecrire_atomique(out / "preflight.json", json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ("chargement_s", "mesure", "passe")}, indent=1))
    print(f"SFT : {res['pas']['sft']['secondes']:.1f} s, {res['pas']['sft']['pic_go']:.1f} Go ; "
          f"ORPO : {res['pas']['orpo']['secondes']:.1f} s, {res['pas']['orpo']['pic_go']:.1f} Go")
    return 0 if res["passe"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=("essai", "comparer-mlx", "preflight", "lots", "comparer-r7", "r4-f32"))
    ap.add_argument("--model", default="qwen25-15b-essai")
    ap.add_argument("--reference", default="", help="comparer-mlx et comparer-r7 : dossier des résultats MLX")
    ap.add_argument("--precision", choices=("bf16", "float32"), default="float32", help="comparer-mlx")
    ap.add_argument("--lot", type=int, default=8, help="lots : taille de lot de la mesure")
    args = ap.parse_args()
    if args.etape in ("comparer-mlx", "comparer-r7") and not args.reference:
        raise SystemExit("--reference est requis")
    return {"essai": cmd_essai, "comparer-mlx": cmd_comparer_mlx, "preflight": cmd_preflight,
            "lots": cmd_lots, "comparer-r7": cmd_comparer_r7, "r4-f32": cmd_r4_f32}[args.etape](args)


if __name__ == "__main__":
    raise SystemExit(main())
