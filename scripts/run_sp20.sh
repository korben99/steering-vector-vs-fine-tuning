#!/bin/zsh
# SP du Ministral à 20 % de la norme médiane au lieu de 24 % (dose de SC) : tous les
# sous-ensembles du plan complet et les deux directions aléatoires, sur le rapport et la
# compétence (écart déclaré, PROTOCOLE.md §13). Puis bilans du plan complet des deux modèles.
# À lancer après la phase 2 et avant les phases 3 et 4, qui lisent la dose de SP.
#
# Une relance reprend : les bras déjà mesurés sont relus.
#   zsh run_sp20.sh
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/methodes"
LOG="$OUT/run_sp20.log"
echo "[$(date)] début : SP du Ministral à 20 %" >> "$LOG"

caffeinate -ims -w $$ &

MOD=ministral-14b
etape "$MOD : SP à 20 %" $PY "$SCRIPTS/methodes.py" sp --model $MOD --model-path "$(chemin_modele $MOD)" \
  --plan complet --dose-sp 0.20
for M in ministral-14b qwen36-35b-q5; do
  etape "$M : bilan" $PY "$SCRIPTS/methodes.py" bilan --model $M --plan complet
done
echo "[$(date)] fin" >> "$LOG"
