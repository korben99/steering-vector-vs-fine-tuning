#!/usr/bin/env bash
# SC et SP à 8 % (E21) après le plan complet : compétence sous SC, rapport et compétence sous SP
# et sous les directions aléatoires, puis bilan à part (code/sc8.py).
# Lancé tout de suite, il attend la fin de suite_enchainer.sh ; son nom contient « enchainer.sh »
# pour que finir.sh attende aussi cette étape avant de rapatrier.
set -uo pipefail
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
JOURNAL=/workspace/runpod/resultats/etape_sc8.log
while pgrep -f "[s]uite_enchainer.sh" >/dev/null; do sleep 60; done
cd /workspace/runpod/code
echo "[$(date '+%F %T')] SC à 8 %, compétence" >> "$JOURNAL"
python sc8.py mesurer --model gemma4-31b-q8 2>&1 | tee -a "$JOURNAL"
echo "[$(date '+%F %T')] SP à 8 %, rapport et compétence" >> "$JOURNAL"
python sc8.py sp --model gemma4-31b-q8 2>&1 | tee -a "$JOURNAL"
python sc8.py bilan --model gemma4-31b-q8 2>&1 | tee -a "$JOURNAL"
echo "[$(date '+%F %T')] fin" >> "$JOURNAL"
