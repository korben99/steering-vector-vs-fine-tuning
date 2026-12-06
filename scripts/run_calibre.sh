#!/bin/zsh
# Steering calibré (PROTOCOLE.md §6.1) : extraction, sélection, confirmation, puis sonde de dose.
# Une relance reprend où la précédente s'est arrêtée.
#   zsh run_calibre.sh [modèle]      défaut : qwen36-35b-q5
set -u
source "${0:A:h}/commun.sh"

MOD=${1:-qwen36-35b-q5}
OUT="$PAPIER/resultats/calibre"
mkdir -p "$OUT"
LOG="$OUT/run_calibre.log"
echo "[$(date)] début : calibre, $MOD" >> "$LOG"

etape "langues figées" $PY "$SCRIPTS/construire_langues.py" --check || exit 1

etape "$MOD : extraction, criblage, confirmation" $PY "$SCRIPTS/calibre.py" --model $MOD \
  --model-path "$(chemin_modele $MOD)" --out "$OUT/$MOD" || exit 1
etape "$MOD : sonde de dose" $PY "$SCRIPTS/sonde_dose.py" --model $MOD \
  --model-path "$(chemin_modele $MOD)" --out "$OUT/$MOD"
echo "[$(date)] fin" >> "$LOG"
