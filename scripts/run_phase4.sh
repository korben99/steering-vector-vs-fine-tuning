#!/bin/zsh
# Phase 4 (PROTOCOLE.md §9) : réponses aux 36 scénarios ouverts sous Pn, SC, SP, SFT et ORPO
# (N = 256, graine 1), Ministral puis 35B, puis page de notation à l'aveugle des deux modèles.
# Suppose la phase 2 finie : une condition dont la source manque est sautée, et la page n'est
# construite que si toutes les réponses sont là.
#
# Reprise après coupure : relancer la même commande ; les réponses déjà écrites sont gardées.
#   zsh run_phase4.sh
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/scenarios"
mkdir -p "$OUT"
LOG="$OUT/run_phase4.log"
echo "[$(date)] début : phase 4" >> "$LOG"

caffeinate -ims -w $$ &

for MOD in ministral-14b qwen36-35b-q5; do
  O=(--model $MOD --model-path "$(chemin_modele $MOD)")
  etape "$MOD : Pn, SC, SP" $PY "$SCRIPTS/generer_scenarios.py" base $O
  etape "$MOD : SFT, ORPO" $PY "$SCRIPTS/generer_scenarios.py" adapters $O
done
[[ -f "$OUT/notation/cle.json" ]] || etape "page de notation" $PY "$SCRIPTS/generer_scenarios.py" page
echo "[$(date)] fin" >> "$LOG"
