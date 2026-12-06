#!/bin/zsh
# Sur le Mac. Échange avec le pod par SSH, sans aucun secret écrit : l'adresse et le port du pod
# viennent de l'environnement (connexion « SSH over exposed TCP » de RunPod, clé SSH de
# l'utilisateur).
#   RUNPOD_HOTE=<ip> RUNPOD_PORT=<port> pod/synchro.sh envoyer     code, données, scripts, résultats
#   RUNPOD_HOTE=<ip> RUNPOD_PORT=<port> pod/synchro.sh envoyer-code  code, données, scripts
#   RUNPOD_HOTE=<ip> RUNPOD_PORT=<port> pod/synchro.sh rapatrier   résultats, sans adapters ni reprises
#   RUNPOD_HOTE=<ip> RUNPOD_PORT=<port> pod/synchro.sh adapters    les adapters aussi
# N'écrit que dans runpod/ (ce dossier) côté Mac.
set -eu
: ${RUNPOD_HOTE:?RUNPOD_HOTE manquant} ${RUNPOD_PORT:?RUNPOD_PORT manquant}
ICI=${0:A:h:h}
# Empreinte du pod gardée dans runpod/ : rien n'est écrit dans ~/.ssh.
# Guillemets internes : le chemin du dépôt contient des espaces, et rsync découpe -e en mots.
SSH="ssh -p $RUNPOD_PORT -o StrictHostKeyChecking=accept-new -o 'UserKnownHostsFile=$ICI/.ssh_known_hosts'"
DISTANT=root@$RUNPOD_HOTE:/workspace/runpod
case ${1:-} in
  envoyer)
    # -rlt et non -a : le volume réseau du pod refuse tout changement de propriétaire.
    rsync -rltz -e "$SSH" --exclude '__pycache__' "$ICI/code" "$ICI/donnees" "$ICI/pod" "$DISTANT/"
    # Les résultats aussi : un nouveau pod en a besoin (normes, paires, D4, R4). --update ne
    # remplace jamais un fichier plus récent sur le pod.
    rsync -rltz --update -e "$SSH" --exclude 'reprise*' --exclude '__pycache__' "$ICI/resultats" "$DISTANT/" ;;
  envoyer-code)
    # Pod d'un contrôle qui ne relit aucun résultat (R7 sans dropout) : ni résultats ni adapters.
    rsync -rltz -e "$SSH" --exclude '__pycache__' "$ICI/code" "$ICI/donnees" "$ICI/pod" "$DISTANT/" ;;
  rapatrier)
    rsync -az -e "$SSH" --exclude 'reprise*' --exclude '*.safetensors' --exclude '__pycache__' \
      "$DISTANT/resultats/" "$ICI/resultats/" ;;
  adapters)
    rsync -az -e "$SSH" --exclude 'reprise*' "$DISTANT/resultats/" "$ICI/resultats/" ;;
  *)
    echo "usage : synchro.sh envoyer | envoyer-code | rapatrier | adapters" >&2; exit 2 ;;
esac
