# Sourcé par les scripts d'étape, sur le pod.
set -euo pipefail
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf
# HF_TOKEN vient de l'environnement, transmis par pod/lancer.sh : sans lui, le Hub limite le
# débit des requêtes non authentifiées. Il n'est écrit dans aucun fichier du pod.
export TOKENIZERS_PARALLELISM=false
# Second verrou, en plus de use_kernels=False dans torchkit.charger : aucun noyau du Hub.
export USE_HUB_KERNELS=0
cd /workspace/runpod/code
mkdir -p ../resultats
etape() { echo "[$(date '+%F %T')] $*" | tee -a "$JOURNAL"; }
