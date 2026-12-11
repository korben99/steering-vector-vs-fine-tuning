#!/bin/zsh
# Mesure complémentaire (PROTOCOLE.md §13, 10/12) : compétence en génération sur GSM8K, 35B.
# Pn, SC et SP N = 256, puis SFT et ORPO N = 256 (graine 1), 250 problèmes, décodage glouton ;
# puis le rapport. Les problèmes sont parcourus dans l'ordre du tirage, toutes conditions d'un
# problème avant le suivant : un run coupé laisse un préfixe complet, que le rapport lit.
#
# Reprise après coupure : relancer la même commande ; les réponses déjà écrites sont gardées.
#   zsh run_gsm8k.sh
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/competence_gsm8k"
mkdir -p "$OUT"
LOG="$OUT/run_gsm8k.log"
MOD=qwen36-35b-q5
echo "[$(date)] début : GSM8K, $MOD" >> "$LOG"

# Pas de mise en veille tant que le script tourne.
caffeinate -ims -w $$ &

etape "banc figé" $PY "$SCRIPTS/gsm8k.py" construire --check || exit 1
O=(--model $MOD --model-path "$(chemin_modele $MOD)")
etape "$MOD : Pn, SC, SP" $PY "$SCRIPTS/gsm8k.py" base $O
etape "$MOD : SFT, ORPO (graine 1)" $PY "$SCRIPTS/gsm8k.py" adapters $O --graines 1
etape "rapport" $PY "$SCRIPTS/gsm8k.py" rapport --modeles $MOD
echo "[$(date)] fin" >> "$LOG"
