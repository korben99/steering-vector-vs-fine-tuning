#!/bin/zsh
# Sur le Mac, hors campagne : moitié MLX de R7 sans dropout (PROTOCOLE_RUNPOD.md §5). Même plan
# que pod/r7_mlx.sh, dans un dossier à part (mlx_ref_sd/) pour ne reprendre aucun run entraîné
# avec dropout ; methodes.py du papier est lancé par methodes_sans_dropout.py, qui met le dropout
# LoRA à 0. Les originaux sont lus, jamais modifiés.
set -eu
ICI=${0:A:h:h}
PAPIER=${ICI:h}
PY=${PY:-python3}
REF=$ICI/mlx_ref_sd
if pgrep -f "papier/scripts/(methodes|langues|generer_scenarios)" >/dev/null; then
  echo "la campagne tourne encore : rien n'est chargé" >&2; exit 1
fi
mkdir -p $REF/scripts $REF/kit $REF/resultats/reecritures/ministral-14b
cp $PAPIER/scripts/{methodes,phase1,delta_blocs}.py $REF/scripts/
cp $ICI/pod/methodes_sans_dropout.py $REF/scripts/
cp $PAPIER/kit/{kitlib,report,run_kit}.py $PAPIER/kit/models.json $REF/kit/
cp $PAPIER/kit/*.jinja $REF/kit/ 2>/dev/null || true
[ -e $REF/donnees ] || ln -s ../donnees $REF/donnees
cp $ICI/donnees/essai/paires_ministral.jsonl $REF/resultats/reecritures/ministral-14b/paires.jsonl
SNAP=$($PY -c "from huggingface_hub import snapshot_download as s;print(s('mlx-community/Qwen2.5-1.5B-Instruct-bf16'))")
M=qwen25-15b-dryrun
COMMUN=(--model $M --model-path $SNAP --allow-other-revision --paires-de ministral-14b --limit 8 --memory-limit-gb 14)
cd $REF/scripts
MSD=(-B methodes_sans_dropout.py)
$PY $MSD sous-ensembles --model $M --paires-de ministral-14b
$PY $MSD sp $COMMUN --plan plomberie
for run in "sft 4" "orpo 4" "sft 8" "orpo 8" "sft_ctrl 8" "orpo_ctrl 8"; do
  set -- ${=run}
  $PY $MSD entrainer $COMMUN --plan plomberie --methode $1 --n $2 --graine 1 --activations-float32
  $PY $MSD mesurer $COMMUN --plan plomberie --methode $1 --n $2 --graine 1
done
$PY $MSD bilan --model $M --plan plomberie
# Contrôle : chaque run doit avoir consigné un dropout nul.
$PY - $REF/resultats/methodes/$M/ft <<'EOF'
import json, sys
from pathlib import Path
d = {f.parent.name: json.loads(f.read_text())["lora"]["dropout"] for f in Path(sys.argv[1]).glob("*/entrainement.json")}
print("dropout consigné :", d)
sys.exit(0 if d and all(v == 0 for v in d.values()) else "un run a été entraîné avec dropout")
EOF
# La comparaison attend la moitié PyTorch sans dropout, rapatriée par finir.sh ou synchro.sh.
if [ -e $ICI/resultats/qwen25-15b-essai-f32-sd/sp/SP_N8_g1.npy ]; then
  cd $ICI/code
  $PY -B controles.py comparer-r7 --model qwen25-15b-essai-f32-sd --reference $REF/resultats/methodes/$M
else
  echo "moitié MLX faite ; comparaison après rapatriement : controles.py comparer-r7 --model qwen25-15b-essai-f32-sd --reference $REF/resultats/methodes/$M"
fi
