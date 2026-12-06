#!/bin/zsh
# Étape 1.9 (PROTOCOLE.md §11). Pilote sur le Ministral : SP, puis SFT et ORPO à N = 16 et 64,
# graine 1, contrôles du fine-tuning à N = 64, mesure et bilan. Une relance reprend où la
# précédente s'est arrêtée : chaque bras, chaque entraînement fini et chaque choix de
# checkpoint sont relus tels quels.
#   zsh run_pilote.sh
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/methodes"
mkdir -p "$OUT"
LOG="$OUT/run_pilote.log"
echo "[$(date)] début : pilote" >> "$LOG"

MOD=ministral-14b
O=(--model $MOD --model-path "$(chemin_modele $MOD)")
etape "$MOD : SP" $PY "$SCRIPTS/methodes.py" sp $O --plan pilote || exit 1
for METH in sft orpo; do
  for N in 16 64; do
    etape "$MOD : $METH N$N entraînement" $PY "$SCRIPTS/methodes.py" entrainer $O --methode $METH --n $N || continue
    etape "$MOD : $METH N$N mesure" $PY "$SCRIPTS/methodes.py" mesurer $O --methode $METH --n $N
  done
done
for METH in sft_ctrl orpo_ctrl; do
  etape "$MOD : $METH N64 entraînement" $PY "$SCRIPTS/methodes.py" entrainer $O --methode $METH --n 64 || continue
  etape "$MOD : $METH N64 mesure" $PY "$SCRIPTS/methodes.py" mesurer $O --methode $METH --n 64
done
etape "$MOD : bilan" $PY "$SCRIPTS/methodes.py" bilan --model $MOD --plan pilote
echo "[$(date)] fin" >> "$LOG"
