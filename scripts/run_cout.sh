#!/bin/zsh
# Coût en génération (PROTOCOLE.md §7.2), Ministral puis 35B : Pn, SC, et SP, SFT et ORPO à
# N = 16 et 256 (graine 1), sur 50 prompts, plafond de 1 200 tokens (écart du 05/12, §13) ;
# puis le rapport des deux modèles.
#
# Reprise après coupure : relancer la même commande ; les générations déjà écrites sont
# gardées.
#   zsh run_cout.sh
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/cout_generation"
mkdir -p "$OUT"
LOG="$OUT/run_cout.log"
echo "[$(date)] début : coût en génération" >> "$LOG"

caffeinate -ims -w $$ &

for MOD in ministral-14b qwen36-35b-q5; do
  O=(--model $MOD --model-path "$(chemin_modele $MOD)" --max-tokens 1200)
  etape "$MOD : Pn, SC, SP" $PY "$SCRIPTS/cout_generation.py" base $O
  etape "$MOD : SFT, ORPO" $PY "$SCRIPTS/cout_generation.py" adapters $O
done
etape "rapport" $PY "$SCRIPTS/cout_generation.py" rapport
echo "[$(date)] fin" >> "$LOG"
