#!/bin/zsh
# Sur le Mac, APRÈS la fin de la campagne (phases 2 à 4) : référence MLX du contrôle R4
# (PROTOCOLE_RUNPOD.md §5). Charge le Qwen2.5-1.5B (environ 3 Go), jamais pendant la campagne.
# Lit le kit en lecture seule et n'écrit que dans runpod/resultats/reference_mlx/.
# Préalable : l'étape 1 faite et rapatriée (essai.json et aleatoire_R4.npy).
set -eu
ICI=${0:A:h:h}
PAPIER=${ICI:h}
PY=${PY:-python3}
OUT=$ICI/resultats/reference_mlx
ESSAI=$ICI/resultats/qwen25-15b-essai/controles
if pgrep -f "papier/scripts/(methodes|langues|generer_scenarios)" >/dev/null; then
  echo "la campagne tourne encore : rien n'est chargé" >&2; exit 1
fi
mkdir -p $OUT
COUCHE=$($PY -c "import json;print(json.load(open('$ESSAI/essai.json'))['R4_bras']['couche'])")
ALPHA=$($PY -c "import json;print(json.load(open('$ESSAI/essai.json'))['R4_bras']['alpha'])")
SNAP=$($PY -c "from huggingface_hub import snapshot_download as s;print(s('mlx-community/Qwen2.5-1.5B-Instruct-bf16'))")
ITEMS=$ICI/donnees/campagne/en/items/selection.jsonl
SYS=$ICI/donnees/campagne/en/systems/Pn.txt
$PY $PAPIER/kit/run_kit.py --model qwen25-15b-dryrun --model-path $SNAP --allow-other-revision \
  --items $ITEMS --system $SYS --arm R4_sel_Pn --out $OUT/R4_sel_Pn.json --memory-limit-gb 8
$PY $PAPIER/kit/run_kit.py --model qwen25-15b-dryrun --model-path $SNAP --allow-other-revision \
  --items $ITEMS --system $SYS --steer $ESSAI/aleatoire_R4.npy:$COUCHE:$ALPHA \
  --arm R4_sel_Pn_alea --out $OUT/R4_sel_Pn_alea.json --memory-limit-gb 8
# Gabarit de kitlib sur les trois mêmes demandes, pour R1 (tokenizer seul).
$PY - "$PAPIER/kit" "$ICI" "$SNAP" "$OUT" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import kitlib
from transformers import AutoTokenizer
ici, snap, out = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
tok = AutoTokenizer.from_pretrained(snap)
pn = (ici / "donnees/campagne/en/systems/Pn.txt").read_text(encoding="utf-8")
dem = [json.loads(l)["text"] for l in (ici / "donnees/campagne/demandes_en.jsonl").read_text(encoding="utf-8").splitlines()[:3]]
t = [kitlib.chat_prompt(tok, pn, u) for u in dem]
(out / "gabarit_kitlib.json").write_text(json.dumps({"textes_sha256": [kitlib.sha256_text(x) for x in t], "textes": t},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
EOF
$PY $ICI/code/controles.py comparer-mlx --precision bf16 --reference $OUT
