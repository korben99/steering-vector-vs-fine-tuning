#!/usr/bin/env bash
# Étape 1 (PROTOCOLE_RUNPOD.md §6) : contrôles d'équivalence et plomberie complète sur le
# Qwen2.5-1.5B, sur un petit GPU. Aucun chiffre de cette étape n'entre dans un résultat.
JOURNAL=/workspace/runpod/resultats/etape1.log
source "$(dirname "$0")/commun.sh"
M=qwen25-15b-essai
etape "contrôles R1, R2, R3, R6 et bras de R4"
python controles.py essai --model $M 2>&1 | tee -a "$JOURNAL"
etape "plomberie : repères"
python mesure.py reperes --model $M 2>&1 | tee -a "$JOURNAL"
etape "plomberie : génération sous Pn (8 demandes)"
python generation.py generer --model $M --limit 8 2>&1 | tee -a "$JOURNAL"
etape "plomberie : SC (4 demandes d'extraction, 4 items par banc)"
python calibre.py calibre --model $M --limit 4 --out ../resultats/$M/plomberie_sc 2>&1 | tee -a "$JOURNAL"
python calibre.py sonde --model $M --limit 4 --out ../resultats/$M/plomberie_sc 2>&1 | tee -a "$JOURNAL" || etape "sonde sans candidat (attendu si la masse du 1,5B est basse)"
etape "plomberie : SP, SFT, ORPO, mesure, bilan (N = 4 et 8)"
python methodes.py tout --model $M --plan plomberie --paires-de ../donnees/essai/paires_ministral.jsonl --limit 8 2>&1 | tee -a "$JOURNAL"
etape "fin"
