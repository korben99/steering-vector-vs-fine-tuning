#!/usr/bin/env bash
# Étapes 4 et 5 (PROTOCOLE_RUNPOD.md §6) : SP, SFT, ORPO, mesure et bilan, sur un plan.
#   etape4_methodes.sh pilote     N = 16 et 64, graine 1 ; porte : une méthode passe H3
#   etape4_methodes.sh complet    seulement si la porte du pilote passe
# Une relance reprend où la précédente s'est arrêtée (bras écrits, points de reprise).
PLAN=${1:?plan : pilote ou complet}
JOURNAL=/workspace/runpod/resultats/etape4_$PLAN.log
source "$(dirname "$0")/commun.sh"
M=gemma4-31b-q8
if [ "$PLAN" = complet ]; then
  python - <<'EOF'
import json, sys
b = json.load(open("../resultats/gemma4-31b-q8/bilan_pilote.json"))
sys.exit(0 if b.get("porte_pilote") else "porte du pilote non passée : pas de plan complet")
EOF
fi
etape "méthodes, plan $PLAN"
python methodes.py tout --model $M --plan "$PLAN" 2>&1 | tee -a "$JOURNAL"
etape "fin"
