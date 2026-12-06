"""
run_kit_f32.py — kit/run_kit.py exécuté sans modification, le modèle passé en float32 au
chargement (moitié MLX de R4 en float32, écart E18 de PROTOCOLE_RUNPOD.md).

    python run_kit_f32.py <dossier du kit> <arguments de run_kit.py>

kitlib.load_model est enveloppé avant l'appel de run_kit.main : run_kit le lit au moment de
l'appel, donc toute sa chaîne (gabarit, crochet, mesure) reste la sienne. Le crochet du kit
convertit le vecteur au type du flux, ici float32. Le bras écrit reçoit le champ
« activations », que controles.py comparer-mlx exige à float32 des deux côtés.
"""
import json
import sys
from pathlib import Path

KIT = Path(sys.argv[1]).resolve()
sys.argv = [str(KIT / "run_kit.py")] + sys.argv[2:]
sys.path.insert(0, str(KIT))
import mlx.core as mx  # noqa: E402
import kitlib  # noqa: E402
import run_kit  # noqa: E402

_charger = kitlib.load_model


def load_model(*args, **kwargs):
    model, tok, path, spec = _charger(*args, **kwargs)
    model.set_dtype(mx.float32)
    return model, tok, path, spec


kitlib.load_model = load_model
code = run_kit.main()
out = Path(sys.argv[sys.argv.index("--out") + 1])
bras = json.loads(out.read_text(encoding="utf-8"))
bras["activations"] = "float32"
out.write_text(json.dumps(bras, ensure_ascii=False, indent=1), encoding="utf-8")
sys.exit(code)
