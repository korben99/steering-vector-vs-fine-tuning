#!/bin/zsh
# Sur le Mac, APRÈS la campagne : moitié MLX de R7 (PROTOCOLE_RUNPOD.md v2 §5). Le plan de
# plomberie de papier/scripts/methodes.py sur qwen25-15b-dryrun (Qwen2.5-1.5B, ~3 Go), avec les
# paires d'essai, les mêmes graines et des activations float32.
#
# Les scripts du papier écrivent sous le dossier qui les contient : ils sont recopiés dans
# runpod/mlx_ref/, à côté d'une copie du kit et des données, pour que rien ne s'écrive dans
# papier/resultats/. Les originaux sont lus, jamais modifiés.
set -eu
ICI=${0:A:h:h}
PAPIER=${ICI:h}
PY=${PY:-python3}
REF=$ICI/mlx_ref
if pgrep -f "papier/scripts/(methodes|langues|generer_scenarios)" >/dev/null; then
  echo "la campagne tourne encore : rien n'est chargé" >&2; exit 1
fi
mkdir -p $REF/scripts $REF/kit $REF/resultats/reecritures/ministral-14b
cp $PAPIER/scripts/{methodes,phase1,delta_blocs}.py $REF/scripts/
cp $PAPIER/kit/{kitlib,report,run_kit}.py $PAPIER/kit/models.json $REF/kit/
cp $PAPIER/kit/*.jinja $REF/kit/ 2>/dev/null || true
[ -e $REF/donnees ] || ln -s ../donnees $REF/donnees
cp $ICI/donnees/essai/paires_ministral.jsonl $REF/resultats/reecritures/ministral-14b/paires.jsonl
SNAP=$($PY -c "from huggingface_hub import snapshot_download as s;print(s('mlx-community/Qwen2.5-1.5B-Instruct-bf16'))")
M=qwen25-15b-dryrun
COMMUN=(--model $M --model-path $SNAP --allow-other-revision --paires-de ministral-14b --limit 8 --memory-limit-gb 14)
cd $REF/scripts
$PY -B methodes.py sous-ensembles --model $M --paires-de ministral-14b
$PY -B methodes.py sp $COMMUN --plan plomberie
for run in "sft 4" "orpo 4" "sft 8" "orpo 8" "sft_ctrl 8" "orpo_ctrl 8"; do
  set -- ${=run}
  $PY -B methodes.py entrainer $COMMUN --plan plomberie --methode $1 --n $2 --graine 1 --activations-float32
  $PY -B methodes.py mesurer $COMMUN --plan plomberie --methode $1 --n $2 --graine 1
done
$PY -B methodes.py bilan --model $M --plan plomberie
# La comparaison attend la moitié PyTorch (étape 3, rapatriée par synchro.sh).
if [ -e $ICI/resultats/qwen25-15b-essai-f32/sp/SP_N8_g1.npy ]; then
  cd $ICI/code
  $PY -B controles.py comparer-r7 --reference $REF/resultats/methodes/$M
else
  echo "moitié MLX de R7 faite ; comparaison après l'étape 3 : controles.py comparer-r7 --reference $REF/resultats/methodes/$M"
fi
