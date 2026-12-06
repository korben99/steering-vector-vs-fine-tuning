#!/bin/zsh
# Sonde de dose du vecteur calibré (protocoles/PRECONF_CALIBRE.md), 35B. Une relance reprend
# où la précédente s'est arrêtée.
set -u
source "${0:A:h}/commun.sh"

MOD=${1:-qwen36-35b-q5}
OUT="$PAPIER/resultats/calibre"
LOG="$OUT/run_calibre.log"
echo "[$(date)] début : sonde de dose, $MOD" >> "$LOG"

etape "$MOD : sonde de dose" $PY "$SCRIPTS/sonde_dose.py" --model $MOD \
  --model-path "$(chemin_modele $MOD)" --out "$OUT/$MOD"
echo "[$(date)] fin" >> "$LOG"
