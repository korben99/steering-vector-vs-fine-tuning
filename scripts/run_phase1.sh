#!/bin/zsh
# Phase 1, étapes 1.1, 1.2 et 1.2b (PROTOCOLE.md §11) : repères puis recherche de couche,
# Ministral, 35B Q5 et Qwen3-14B.
# Une relance reprend où la précédente s'est arrêtée (bras déjà écrits relus).
set -u
source "${0:A:h}/commun.sh"

OUT="$PAPIER/resultats/phase1"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date)] début : phase 1 (1.1, 1.2, 1.2b)" >> "$LOG"

etape "kit figé" $PY "$KIT/build_kit.py" --check || exit 1
etape "demandes et scénarios figés" $PY "$SCRIPTS/construire_demandes.py" --check || exit 1
etape "langues figées" $PY "$SCRIPTS/construire_langues.py" --check || exit 1
etape "items de phase 1 figés" $PY "$SCRIPTS/preparer_phase1.py" --check || exit 1

MODELES=(${@:-ministral-14b qwen36-35b-q5 qwen3-14b})
for MOD in $MODELES; do
  MP="$(chemin_modele $MOD)"
  D="$OUT/$MOD"
  etape "$MOD : repères" $PY "$SCRIPTS/phase1.py" reperes --model $MOD --model-path "$MP" --out "$D" || continue
  # Porte G0 (§2) : sans effet de la consigne, il n'y a rien à retrouver ; le modèle sort de
  # la campagne et sa recherche de couche n'a pas d'objet.
  if ! $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['G0']['passe'] and json.load(open(sys.argv[1]))['D0']['passe'] else 1)" "$D/reperes.json"; then
    echo "[$(date)] $MOD : D0 ou G0 échoue, recherche de couche sautée" >> "$LOG"
    continue
  fi
  etape "$MOD : recherche de couche" $PY "$SCRIPTS/phase1.py" couches --model $MOD --model-path "$MP" --out "$D"
done
echo "[$(date)] fin" >> "$LOG"
