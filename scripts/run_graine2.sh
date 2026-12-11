#!/bin/zsh
# Mesure complémentaire (PROTOCOLE.md §13, 09/12) : seconde graine de SFT et ORPO à N = 256 sur
# le 35B, pour séparer le bruit d'entraînement de l'échantillonnage des items. Même code, mêmes
# réglages et même règle de choix du checkpoint que la graine 1 ; seuls le tirage des paires
# (~94 % communes), l'ordre, l'initialisation LoRA et le dropout changent. SP n'est pas
# refait : son extraction n'a pas d'aléa d'entraînement.
#
# Reprise après coupure : relancer la même commande ; un entraînement interrompu repart de son
# dernier point de reprise, un bras déjà mesuré est relu.
#   zsh run_graine2.sh
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/methodes"
mkdir -p "$OUT"
LOG="$OUT/run_graine2.log"
MOD=qwen36-35b-q5
echo "[$(date)] début : graine 2 à N = 256, $MOD" >> "$LOG"

# Pas de mise en veille tant que le script tourne.
caffeinate -ims -w $$ &

O=(--model $MOD --model-path "$(chemin_modele $MOD)")
for METH in sft orpo; do
  etape "$MOD : $METH N256 g2 entraînement" $PY "$SCRIPTS/methodes.py" entrainer $O \
    --methode $METH --n 256 --graine 2 || continue
  etape "$MOD : $METH N256 g2 mesure" $PY "$SCRIPTS/methodes.py" mesurer $O \
    --methode $METH --n 256 --graine 2
done
etape "$MOD : analyse" $PY "$SCRIPTS/graine2.py" --model $MOD
echo "[$(date)] fin" >> "$LOG"
