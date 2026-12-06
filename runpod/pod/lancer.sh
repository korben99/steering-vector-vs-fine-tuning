#!/bin/zsh
# Sur le Mac : lance un script d'étape sur le pod, détaché, avec le jeton Hugging Face.
#   RUNPOD_HOTE=<ip> RUNPOD_PORT=<port> pod/lancer.sh etape2_gemma.sh [arguments]
# Le jeton est lu dans runpod/.env et passe par l'entrée standard de ssh : il n'est écrit dans
# aucun fichier du pod et n'apparaît pas dans la ligne de commande (visible par ps).
set -eu
: ${RUNPOD_HOTE:?RUNPOD_HOTE manquant} ${RUNPOD_PORT:?RUNPOD_PORT manquant}
ICI=${0:A:h:h}
SCRIPT=${1:?script d\'étape}
shift
JETON=$(sed -n 's/^HF_TOKEN=//p' "$ICI/.env" 2>/dev/null | tr -d '"'"'"' \r')
[ -n "$JETON" ] || { echo "HF_TOKEN absent de $ICI/.env" >&2; exit 1; }
SORTIE=/workspace/${SCRIPT%.sh}.out
print -r -- "$JETON" | ssh -p "$RUNPOD_PORT" -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
  -o "UserKnownHostsFile=$ICI/.ssh_known_hosts" \
  "root@$RUNPOD_HOTE" "read -r HF_TOKEN; export HF_TOKEN; cd /workspace && \
  setsid nohup bash runpod/pod/$SCRIPT $* > $SORTIE 2>&1 < /dev/null & echo \"lancé : $SCRIPT (pid \$!), sortie $SORTIE\""
