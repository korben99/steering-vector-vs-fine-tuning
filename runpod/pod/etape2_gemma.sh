#!/usr/bin/env bash
# Étape 2 (PROTOCOLE_RUNPOD.md §6) : préflight du 31B, repères, porte D0, génération sous Pn.
# S'arrête au premier échec : le préflight ou D0 qui échoue arrête la dépense.
JOURNAL=/workspace/runpod/resultats/etape2.log
source "$(dirname "$0")/commun.sh"
M=gemma4-31b-q8
if [ -f ../resultats/$M/controles/preflight.json ] && grep -q '"passe": true' ../resultats/$M/controles/preflight.json; then
  etape "préflight déjà passé"
else
  etape "préflight : porte Q8, gabarit, crochet, un pas SFT et ORPO, génération"
  python controles.py preflight --model $M 2>&1 | tee -a "$JOURNAL"
fi
etape "repères R, Pn, P ; D0 ; normes"
python mesure.py reperes --model $M 2>&1 | tee -a "$JOURNAL"
etape "génération sous Pn, demandes d'entraînement"
python generation.py generer --model $M 2>&1 | tee -a "$JOURNAL"
etape "fin"
