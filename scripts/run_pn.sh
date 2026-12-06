#!/bin/zsh
# Étape 1.8 (PROTOCOLE.md §4.2 et §4.3) : génération sous Pn des demandes qui n'ont pas encore
# de réponse, puis réponses de départ des réécritures, par modèle. Mêmes réglages que la
# génération de la phase 1 ; generations.jsonl est complété, jamais réécrit.
#   zsh run_pn.sh [modèles…]      défaut : ministral-14b qwen36-35b-q5
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/phase1"
LOG="$OUT/run_pn.log"
MODELES=("$@")
(( $# )) || MODELES=(ministral-14b qwen36-35b-q5)
echo "[$(date)] début : génération sous Pn, $MODELES" >> "$LOG"

etape "demandes figées" $PY "$SCRIPTS/construire_demandes.py" --check || exit 1
etape "partage figé" $PY "$SCRIPTS/reecritures.py" partage --check || exit 1

for MOD in $MODELES; do
  NOYAUX=()
  [[ $MOD == qwen36-35b-q5 ]] && NOYAUX=(--noyaux-unsloth)
  etape "$MOD : génération sous Pn" $PY "$SCRIPTS/generer_paires.py" generer --model $MOD \
    --model-path "$(chemin_modele $MOD)" --out "$OUT/$MOD/paires" --conditions rejetee $NOYAUX || continue
  etape "$MOD : réponses de départ" $PY "$SCRIPTS/reecritures.py" depart --model $MOD
done
echo "[$(date)] fin" >> "$LOG"
