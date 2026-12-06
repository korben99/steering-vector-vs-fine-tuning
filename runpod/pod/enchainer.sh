#!/usr/bin/env bash
# Étapes 3, 4 (pilote) et 5 (plan complet) d'une traite, sur un pod neuf (PROTOCOLE_RUNPOD.md §6).
# Chaque étape garde sa porte : R4 en float32 en tête de l'étape 3, porte du pilote avant le plan
# complet (etape4_methodes.sh). Un échec arrête la chaîne. Le téléchargement des poids du 31B
# démarre en arrière-plan, pendant la partie de l'étape 3 qui tourne sur le modèle d'essai.
set -euo pipefail
ICI=/workspace/runpod/pod
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
python - > /workspace/telechargement.out 2>&1 <<'EOF' &
import json
from huggingface_hub import snapshot_download
s = json.load(open("/workspace/runpod/code/modeles.json"))["gemma4-31b-q8"]
snapshot_download(s["repo"], revision=s["revision"])
q = s["poids_q8"]
snapshot_download(q["repo"], revision=q["revision"], allow_patterns=["*.safetensors", "*.json"])
print("poids du 31B en cache")
EOF
bash $ICI/etape3_sc.sh
wait
bash $ICI/etape4_methodes.sh pilote
bash $ICI/etape4_methodes.sh complet
