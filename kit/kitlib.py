"""
kitlib.py — Shared pieces of the kit: model resolution, chat prompt, residual-stream hook.

Every measurement script of the kit goes through these functions, so that the forced-choice
readout, the vector extraction and the generation probe see exactly the same prompt and the
same intervention.
"""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text(encoding="utf-8"))


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def resolve_model(name: str, model_path: str = "", allow_other_revision: bool = False):
    """Return (local path, model spec). A local snapshot must be the declared revision.

    Hugging Face snapshot folders are named after the commit, which is what makes the
    check possible without network access.
    """
    if name not in MODELS:
        raise SystemExit(f"unknown model {name!r}; known: {', '.join(MODELS)}")
    spec = MODELS[name]
    if model_path:
        path = Path(model_path)
        if path.name != spec["revision"] and not allow_other_revision:
            raise SystemExit(f"{path} is not revision {spec['revision']} of {spec['repo']}")
    else:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(spec["repo"], revision=spec["revision"]))
    return path, spec


def load_model(name: str, model_path: str = "", adapter: str = "", memory_limit_gb: float | None = None,
               allow_other_revision: bool = False):
    import mlx.core as mx
    from mlx_lm import load

    if memory_limit_gb:
        mx.set_memory_limit(int(memory_limit_gb * 1024**3))
    path, spec = resolve_model(name, model_path, allow_other_revision)
    model, tok = load(str(path), adapter_path=adapter or None,
                      tokenizer_config=spec.get("tokenizer_config"))
    if adapter:
        check_adapter(model, adapter)
    if spec.get("chat_template"):
        tok.chat_template = (HERE / spec["chat_template"]).read_text(encoding="utf-8")
    # Un modèle sans mode de réflexion ne doit pas recevoir de bloc <think> vide : ce serait
    # du texte étranger à son format, juste avant la réponse.
    tok.kit_thinking = spec.get("thinking", True)
    return model, tok, path, spec


def check_adapter(model, adapter: str) -> None:
    """Refuse an adapter whose weights are not all present, with equal values, in the model.

    mlx-lm loads adapter weights non-strictly: on a model whose module names do not match,
    nothing is applied and the arm silently measures the base model.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten
    saved = mx.load(str(Path(adapter) / "adapters.safetensors"))
    params = dict(tree_flatten(model.parameters()))
    missing = [k for k in saved if k not in params]
    if missing:
        raise SystemExit(f"adapter {adapter}: {len(missing)} of {len(saved)} weights not in the model, "
                         f"e.g. {missing[0]}")
    k = next(iter(saved))
    if not mx.array_equal(saved[k], params[k]).item():
        raise SystemExit(f"adapter {adapter}: weight {k} not loaded")


def chat_prompt(tok, system: str, user: str) -> str:
    """Chat prompt in non-thinking mode, ending where the answer's first token goes.

    The empty think block is rendered explicitly when the template leaves it open: the
    last position must be the one that emits the answer, not the start of a reasoning trace.
    """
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


def decoder_layers(model):
    for obj in (model, getattr(model, "language_model", None), getattr(model, "model", None)):
        if obj is None:
            continue
        if hasattr(obj, "layers"):
            return obj.layers
        inner = getattr(obj, "model", None)
        if inner is not None and hasattr(inner, "layers"):
            return inner.layers
    raise RuntimeError("decoder layers not found")


def load_array(path):
    """A .npy file as float32 numpy. numpy cannot read bfloat16, which MLX writes in the
    same .npy container, so that case goes through MLX."""
    import numpy as np
    try:
        return np.load(path).astype(np.float32)
    except ValueError:
        import mlx.core as mx
        return np.array(mx.load(str(path)).astype(mx.float32))


def load_vector(spec: str):
    """'file.npy:layer:alpha' -> (layer, unit vector as mx.array, alpha).

    The file holds either one vector per layer, shape (L, d), or a single vector (d,).
    The vector is normalised here, so alpha is an absolute norm in the residual stream.
    """
    import mlx.core as mx
    import numpy as np
    path, layer, alpha = spec.rsplit(":", 2)
    arr = load_array(path)
    v = arr[int(layer)] if arr.ndim == 2 else arr
    n = float(np.linalg.norm(v))
    if not n > 0:
        raise SystemExit(f"{path}: zero vector at layer {layer}")
    return int(layer), mx.array(v / n), float(alpha)


class Hook:
    """Adds alpha * v to the output of one decoder layer, at every position, and can
    record the output of every layer.

    Python resolves `layer(x)` on the type, not on the instance, so the class `__call__`
    is wrapped, with an id -> depth table to act on one layer only. The hook is installed
    once and its state changes between conditions; `selftest` proves it is live, because a
    hook that silently does nothing produces plausible numbers.
    """

    def __init__(self, model):
        self.layers = decoder_layers(model)
        self._index = {id(l): i for i, l in enumerate(self.layers)}
        self._orig = []
        self.inject = None        # (layer, unit vector, alpha), or a list of them
        self.legacy = False       # float32 addition of the original study
        self.capture = False
        self.captured = {}
        self.calls = 0
        hook = self
        for cls in {type(l) for l in self.layers}:
            orig = cls.__call__
            self._orig.append((cls, orig))

            def wrapped(self, *a, _orig=orig, **kw):
                out = _orig(self, *a, **kw)
                i = hook._index.get(id(self))
                if i is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                inj = hook.inject
                for layer, vec, alpha in (inj if isinstance(inj, list) else [inj] if inj else []):
                    if layer != i:
                        continue
                    # Cast to the stream's dtype: a float32 vector would promote every
                    # later layer to float32 in steered arms only, so steered and
                    # unsteered arms would differ in arithmetic as well as in direction.
                    v = vec if hook.legacy else vec.astype(h.dtype)
                    h = h + alpha * v
                    hook.calls += 1
                    out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
                if hook.capture:
                    hook.captured[i] = h
                return out

            cls.__call__ = wrapped

    def remove(self):
        for cls, orig in self._orig:
            cls.__call__ = orig
        self._orig.clear()

    def selftest(self, model, tok):
        import mlx.core as mx
        self.capture, self.captured = True, {}
        before = self.calls
        model(mx.array([tok.encode("test")]))
        self.capture = False
        if len(self.captured) != len(self.layers):
            raise RuntimeError(f"hook sees {len(self.captured)} of {len(self.layers)} layers")
        if self.inject is not None and self.calls == before:
            raise RuntimeError("steering hook installed but never applied")
        self.captured = {}


def environment() -> dict:
    import platform
    out = {"python": platform.python_version(), "machine": platform.machine()}
    for mod in ("mlx", "mlx_lm", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    try:
        import mlx.core as mx
        out["device"] = mx.device_info().get("device_name") if hasattr(mx, "device_info") else None
    except Exception:  # noqa: BLE001
        out["device"] = None
    out["hf_home"] = bool(os.getenv("HF_HOME"))
    return out
