#!/bin/zsh
# Phase 3 (PROTOCOLE.md §10) : volet langue, français et allemand, Ministral puis 35B. Par
# modèle et par langue : passe de base (R, Pn, P, SC et SP anglais transférés, SC extrait dans
# la langue), puis passe des adapters SFT et ORPO à N = 256 ; bilan par modèle. Suppose la
# phase 2 finie : un bras dont la source anglaise manque est sauté, et une relance le mesure.
#
# Reprise après coupure : relancer la même commande ; les bras et les concepts déjà extraits
# sont relus.
#   zsh run_phase3.sh
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/langues"
mkdir -p "$OUT"
LOG="$OUT/run_phase3.log"
echo "[$(date)] début : phase 3" >> "$LOG"

caffeinate -ims -w $$ &

for MOD in ministral-14b qwen36-35b-q5; do
  O=(--model $MOD --model-path "$(chemin_modele $MOD)")
  for L in fr de; do
    etape "$MOD $L : base" $PY "$SCRIPTS/langues.py" base $O --langue $L || continue
    etape "$MOD $L : adapters" $PY "$SCRIPTS/langues.py" adapters $O --langue $L
  done
  etape "$MOD : bilan" $PY "$SCRIPTS/langues.py" bilan --model $MOD
done
echo "[$(date)] fin" >> "$LOG"
