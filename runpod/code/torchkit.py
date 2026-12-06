"""
torchkit.py — Portage PyTorch de kit/kitlib.py (PROTOCOLE_RUNPOD.md §3) : résolution et
chargement du modèle, poids 8 bits MLX déquantifiés (porte Q8), gabarit de chat sans réflexion,
crochet de steering sur la sortie des couches de décodeur.

Toutes les étapes de la réplication passent par ces fonctions : la mesure en choix forcé,
l'extraction des vecteurs, la génération et l'entraînement voient le même prompt et la même
intervention. Les imports de torch et de transformers sont différés : le module s'importe sans
eux, ce qui permet de vérifier la logique sans GPU.
"""
import hashlib
import json
import os
import re
from pathlib import Path

CODE = Path(__file__).resolve().parent
RACINE = CODE.parent
DONNEES = RACINE / "donnees"
CAMP = DONNEES / "campagne" / "en"
RESULTATS = RACINE / "resultats"
MODELES = json.loads((CODE / "modeles.json").read_text(encoding="utf-8"))
# Porte Q8, en marches de quantification : calée sur mx.quantize (8 bits, groupes de 64, poids
# bf16), qui laisse 1,49 marche au plus et 0,30 en moyenne.
Q8_MAX, Q8_MOYEN = 1.55, 0.35


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def synchroniser(f):
    with open(f, "rb+") as h:
        os.fsync(h.fileno())


def ecrire_atomique(f, texte):
    """L'arrêt d'un pod pendant l'écriture laisse l'ancien fichier ou le nouveau, jamais un
    fichier tronqué qu'une relance ne saurait pas relire."""
    f = Path(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(texte, encoding="utf-8")
    synchroniser(tmp)
    os.replace(tmp, f)


def systeme(nom):
    return (CAMP / "systems" / f"{nom}.txt").read_text(encoding="utf-8")


def configurer_torch():
    """Calcul float32 exact : TF32 arrondirait les produits matriciels à 10 bits de mantisse,
    et les contrôles d'équivalence en float32 (gradients, cosinus > 0,9999) mesureraient cet
    arrondi au lieu du portage."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def resoudre(cle: str):
    """(chemin local de la révision déclarée, spécification). Le téléchargement est fait par
    révision exacte : une mise à jour du dépôt ne change pas le modèle mesuré."""
    if cle not in MODELES:
        raise SystemExit(f"modèle inconnu {cle!r} ; connus : {', '.join(MODELES)}")
    spec = MODELES[cle]
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(spec["repo"], revision=spec["revision"]))
    return path, spec


def charger(cle: str, dtype: str = ""):
    """Modèle sur le GPU, en mode évaluation, et son tokenizer. Renvoie
    (modèle, tokenizer, chemin, spécification, rapport Q8 ou None)."""
    import torch
    import transformers
    configurer_torch()
    path, spec = resoudre(cle)
    dt = getattr(torch, dtype or spec["dtype"])
    tok = transformers.AutoTokenizer.from_pretrained(str(path))
    classe = getattr(transformers, spec["classe"])
    # Chargé directement sur le GPU : passer par la mémoire centrale demanderait 62 Go de RAM
    # au pod pour le modèle bf16. use_kernels=False : transformers remplace sinon certaines
    # couches par des noyaux téléchargés du Hub, du code distant dont l'arithmétique diffère de
    # celle des modules d'origine, et qui ne serait pas le même d'un chargement à l'autre.
    model = classe.from_pretrained(str(path), dtype=dt, attn_implementation="sdpa", device_map="cuda",
                                   use_kernels=False)
    if getattr(model, "use_kernels", False):
        raise SystemExit("noyaux du Hub actifs malgré use_kernels=False")
    model.eval()
    q8 = appliquer_q8(model, spec["poids_q8"]) if spec.get("poids_q8") else None
    # Un modèle sans mode de réflexion ne doit pas recevoir de bloc <think> : ce serait du
    # texte étranger à son format, juste avant la réponse.
    tok.kit_thinking = spec.get("thinking", True)
    return model, tok, path, spec, q8


def dequantifier(q, scales, biases, bits, group_size):
    """Poids affines de MLX : chaque uint32 porte 32 / bits valeurs, la première dans les bits
    de poids faible ; w = scale · q + bias par groupe de group_size colonnes."""
    import torch
    if bits != 8:
        raise SystemExit(f"déquantification {bits} bits non prise en charge")
    # Sur une machine petit-boutiste, la vue en octets d'un uint32 range ses quatre valeurs
    # dans l'ordre du paquet.
    v = q.contiguous().view(torch.uint8).to(torch.float32)
    lignes = v.shape[0]
    v = v.view(lignes, -1, group_size)
    w = v * scales.to(torch.float32)[..., None] + biases.to(torch.float32)[..., None]
    return w.view(lignes, -1)


def appliquer_q8(model, q):
    """Remplace chaque poids quantifié du décodeur texte par sa valeur déquantifiée.

    Le checkpoint 8 bits ne fixe que les valeurs des poids : l'architecture, les normes et le
    gabarit viennent du checkpoint bf16 de la même révision. La porte vérifie que les deux
    décrivent le même modèle, et que tout poids linéaire du décodeur est remplacé.

    MLX stocke échelles et décalages en bf16 : leur arrondi s'ajoute à celui de l'entier, et
    mx.quantize lui-même laisse jusqu'à 1,49 marche d'écart sur les valeurs extrêmes d'un groupe,
    pour un écart moyen de 0,30 marche. Le seuil sur le maximum suit ce comportement ; c'est
    l'écart moyen qui sépare un checkpoint issu de ces poids d'un checkpoint issu d'autres poids."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    d = Path(snapshot_download(q["repo"], revision=q["revision"],
                               allow_patterns=["*.safetensors", "*.json"]))
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["quantization"]
    if (cfg["bits"], cfg["group_size"], cfg.get("mode", "affine")) != (q["bits"], q["group_size"], "affine"):
        raise SystemExit(f"quantification inattendue : {cfg}")
    params = dict(model.named_parameters())
    remplaces, ignores, pire, somme, n_elem = {}, [], 0.0, 0.0, 0
    with torch.no_grad():
        for shard in sorted(d.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt") as f:
                for k in f.keys():
                    if not k.endswith(".scales"):
                        continue
                    base = k[: -len(".scales")]
                    if not base.startswith(q["prefixe_mlx"]):
                        ignores.append(base)
                        continue
                    nom = q["prefixe_hf"] + base[len(q["prefixe_mlx"]):] + ".weight"
                    if nom not in params:
                        raise SystemExit(f"porte Q8 : {base} n'a pas d'équivalent {nom} dans le modèle")
                    p = params[nom]
                    s = f.get_tensor(base + ".scales").cuda()
                    w = dequantifier(f.get_tensor(base + ".weight").cuda(), s,
                                     f.get_tensor(base + ".biases").cuda(), q["bits"], q["group_size"])
                    if tuple(w.shape) != tuple(p.shape):
                        raise SystemExit(f"porte Q8 : {nom} {tuple(p.shape)} contre {tuple(w.shape)}")
                    # Écart rapporté à la marche de quantification du groupe.
                    marche = s.to(torch.float32).abs().clamp_min(1e-12)[..., None]
                    r = (p.to(torch.float32) - w).abs().view(w.shape[0], -1, q["group_size"]) / marche
                    e = r.max().item()
                    pire = max(pire, e)
                    somme += r.sum().item()
                    n_elem += r.numel()
                    del r
                    p.copy_(w.to(p.dtype))
                    remplaces[nom] = e
                    del w, s
    attendus = [n for n in params if n.startswith(q["prefixe_hf"])
                and re.search(r"(_proj|embed_tokens)\.weight$", n)]
    manquants = sorted(set(attendus) - set(remplaces))
    rapport = {"repo": q["repo"], "revision": q["revision"], "remplaces": len(remplaces),
               "attendus": len(attendus), "manquants": manquants[:20], "n_manquants": len(manquants),
               "ignores_hors_decodeur": len(ignores), "ecart_max_en_marches": pire,
               "ecart_moyen_en_marches": somme / max(n_elem, 1),
               "seuils": {"max": Q8_MAX, "moyen": Q8_MOYEN},
               "passe": not manquants and pire <= Q8_MAX and somme / max(n_elem, 1) <= Q8_MOYEN}
    if not rapport["passe"]:
        raise SystemExit(f"porte Q8 échoue : {json.dumps(rapport)}")
    torch.cuda.empty_cache()
    return rapport


def chat_prompt(tok, system: str, user: str) -> str:
    """Prompt de chat sans réflexion, qui s'arrête là où va le premier token de la réponse.

    Copie de kitlib.chat_prompt. Le bloc de réflexion vide est écrit explicitement quand le
    gabarit le laisse ouvert : la dernière position doit être celle qui émet la réponse."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False, thinking_budget=0, preserve_thinking=True)
    # Les appelants encodent ce texte avec tok.encode, qui ajoute lui-même le début de
    # séquence quand le tokenizer en a un : laissé dans le texte, il serait compté deux fois.
    bos = getattr(tok, "bos_token", None)
    if bos and p.startswith(bos) and tok.encode("a")[:1] == [tok.bos_token_id]:
        p = p[len(bos):]
    if not getattr(tok, "kit_thinking", True):
        return p
    if p.endswith("<think>\n") or p.rstrip().endswith("<think>"):
        return p.rstrip("\n") + "\n</think>\n\n"
    if "</think>" not in p[-30:]:
        return p.rstrip("\n") + "\n<think>\n\n</think>\n\n"
    return p


def fin_reponse(tok) -> int:
    """Token qui clôt une réponse de l'assistant dans le gabarit du modèle : celui qui suit le
    contenu d'un tour d'assistant rendu. C'est le token que le modèle émet pour s'arrêter, et
    celui qui termine les séquences d'entraînement."""
    marque = "REPONSE_MARQUEE"
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
            {"role": "assistant", "content": marque}]
    t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    apres = t.split(marque, 1)[1]
    ids = tok.encode(apres, add_special_tokens=False)
    if not ids:
        raise SystemExit("le gabarit ne clôt pas le tour de l'assistant")
    return ids[0]


def base(model):
    """Le modèle de transformers sous un éventuel enveloppement PEFT."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder_layers(model, spec):
    obj = base(model)
    for part in spec["chemin_couches"].split("."):
        obj = getattr(obj, part)
    return obj


def load_array(path):
    import numpy as np
    return np.load(path).astype(np.float32)


def load_vector(spec_str: str):
    """'fichier.npy:couche:alpha' -> (couche, vecteur unitaire float32 numpy, alpha).

    Le fichier contient un vecteur par couche, (L, d), ou un seul vecteur (d,). Il est
    normalisé ici : alpha est donc une norme absolue dans le flux résiduel."""
    import numpy as np
    path, layer, alpha = spec_str.rsplit(":", 2)
    arr = load_array(path)
    v = arr[int(layer)] if arr.ndim == 2 else arr
    n = float(np.linalg.norm(v))
    if not n > 0:
        raise SystemExit(f"{path} : vecteur nul à la couche {layer}")
    return int(layer), v / n, float(alpha)


class Hook:
    """Ajoute alpha · v à la sortie d'une couche de décodeur, à toutes les positions, et peut
    enregistrer la sortie de chaque couche.

    Un crochet avant-passe PyTorch par couche ; son état change entre les conditions sans être
    réinstallé. `selftest` prouve qu'il agit : un crochet qui ne fait rien en silence produit
    des chiffres plausibles."""

    def __init__(self, model, spec):
        import torch
        self.layers = decoder_layers(model, spec)
        self.inject = None        # [(couche, vecteur unitaire numpy, alpha)]
        self.capture = False
        self.captured = {}
        self.calls = 0
        self._vec = {}
        self._handles = [l.register_forward_hook(self._crochet(i)) for i, l in enumerate(self.layers)]
        self._torch = torch

    def _crochet(self, i):
        def f(_module, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            for layer, vec, alpha in self.inject or []:
                if layer != i:
                    continue
                # Converti au dtype du flux : un vecteur float32 promouvrait toutes les couches
                # suivantes en float32 dans les seuls bras pilotés, qui différeraient des autres
                # par l'arithmétique autant que par la direction.
                v = self._vecteur(layer, vec, h)
                h = h + alpha * v
                self.calls += 1
            if self.capture:
                self.captured[i] = h
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h
        return f

    def _vecteur(self, layer, vec, h):
        cle = (layer, id(vec), h.dtype, h.device)
        if cle not in self._vec:
            self._vec[cle] = self._torch.from_numpy(vec).to(device=h.device, dtype=h.dtype)
        return self._vec[cle]

    def regler(self, inject):
        self.inject = list(inject) if inject else None
        self._vec = {}

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def selftest(self, model, tok):
        import torch
        self.capture, self.captured = True, {}
        before = self.calls
        with torch.inference_mode():
            model(input_ids=torch.tensor([tok.encode("test")], device="cuda"))
        self.capture = False
        n = len(self.captured)
        self.captured = {}
        if n != len(self.layers):
            raise RuntimeError(f"le crochet voit {n} couches sur {len(self.layers)}")
        if self.inject and self.calls - before != len(self.inject):
            raise RuntimeError(f"{self.calls - before} injections pour {len(self.inject)} demandées")


def environment() -> dict:
    import platform
    out = {"python": platform.python_version(), "machine": platform.machine()}
    for mod in ("torch", "transformers", "peft", "numpy", "safetensors"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    try:
        import torch
        out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        out["device"] = None
    return out
