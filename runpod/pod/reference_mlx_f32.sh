#!/bin/zsh
# Sur le Mac, hors campagne : référence MLX de R4 en float32 (écart E18 de PROTOCOLE_RUNPOD.md).
# Mêmes items, même système, même direction et même dose que reference_mlx.sh ; le modèle est
# passé en float32 par pod/run_kit_f32.py, qui exécute kit/run_kit.py sans le modifier.
# Charge le Qwen2.5-1.5B en float32 (~6 Go). N'écrit que dans runpod/resultats/reference_mlx_f32/.
# La comparaison se fait sur le pod, en tête de l'étape 3, après controles.py r4-f32.
set -eu
ICI=${0:A:h:h}
PAPIER=${ICI:h}
PY=${PY:-python3}
OUT=$ICI/resultats/reference_mlx_f32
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
COMMUN=(--model qwen25-15b-dryrun --model-path $SNAP --allow-other-revision --items $ITEMS --system $SYS --memory-limit-gb 12)
$PY $ICI/pod/run_kit_f32.py $PAPIER/kit $COMMUN --arm R4_sel_Pn --out $OUT/R4_sel_Pn.json
$PY $ICI/pod/run_kit_f32.py $PAPIER/kit $COMMUN --steer $ESSAI/aleatoire_R4.npy:$COUCHE:$ALPHA \
  --arm R4_sel_Pn_alea --out $OUT/R4_sel_Pn_alea.json
cp $ICI/resultats/reference_mlx/gabarit_kitlib.json $OUT/
