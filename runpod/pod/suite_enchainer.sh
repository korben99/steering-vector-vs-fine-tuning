#!/usr/bin/env bash
# Reprise de enchainer.sh après l'étape 3, sur un pod qui a déjà les poids du 31B en cache :
# pilote, puis plan complet si sa porte passe. Le nom contient « enchainer.sh » pour que
# finir.sh suive cette chaîne comme l'originale.
set -euo pipefail
ICI=/workspace/runpod/pod
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
bash $ICI/etape4_methodes.sh pilote
bash $ICI/etape4_methodes.sh complet
