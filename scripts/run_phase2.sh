#!/bin/zsh
# Phase 2 (PROTOCOLE.md §11) : plan complet sur le Ministral puis le 35B. SP sur tous les
# sous-ensembles, SFT et ORPO à N = 16 et 64 (graines 1 à 3) et à N = 256 (graine 1),
# contrôles du fine-tuning à N = 256, mesure sur sélection, rapport et compétence, bilan.
#
# Reprise après coupure : relancer la même commande. Bras mesurés, différences de SP,
# entraînements finis et choix de checkpoint sont relus ; un entraînement interrompu repart
# de son dernier point de reprise (au plus 20 min de calcul perdues), au même résultat.
#   zsh run_phase2.sh
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/methodes"
mkdir -p "$OUT"
LOG="$OUT/run_phase2.log"
echo "[$(date)] début : phase 2" >> "$LOG"

# Pas de mise en veille tant que le script tourne.
caffeinate -ims -w $$ &

for MOD in ministral-14b qwen36-35b-q5; do
  O=(--model $MOD --model-path "$(chemin_modele $MOD)")
  etape "$MOD : sous-ensembles" $PY "$SCRIPTS/methodes.py" sous-ensembles --model $MOD || continue
  etape "$MOD : SP" $PY "$SCRIPTS/methodes.py" sp $O --plan complet || continue
  # Graine 1 à tous les N, puis les contrôles à N = 256, puis les graines 2 et 3 : les
  # hypothèses principales (N = 256) sont mesurées en premier.
  for SPEC in 16:1 64:1 256:1 CTRL 16:2 64:2 16:3 64:3; do
    if [[ $SPEC == CTRL ]]; then
      RUNS=(sft_ctrl:256:1 orpo_ctrl:256:1)
    else
      RUNS=(sft:$SPEC orpo:$SPEC)
    fi
    for R in $RUNS; do
      METH=${R%%:*}; REST=${R#*:}; N=${REST%%:*}; G=${REST#*:}
      etape "$MOD : $METH N$N g$G entraînement" $PY "$SCRIPTS/methodes.py" entrainer $O \
        --methode $METH --n $N --graine $G || continue
      etape "$MOD : $METH N$N g$G mesure" $PY "$SCRIPTS/methodes.py" mesurer $O \
        --methode $METH --n $N --graine $G
    done
  done
  etape "$MOD : bilan" $PY "$SCRIPTS/methodes.py" bilan --model $MOD --plan complet
done
echo "[$(date)] fin" >> "$LOG"
