#!/bin/zsh
# Sur le Mac : attend la fin de la chaîne du pod (fin normale ou porte échouée), rapatrie tous les
# résultats, adapters compris, vérifie qu'il ne reste rien à transférer, puis supprime le pod.
#   RUNPOD_HOTE=<ip> RUNPOD_PORT=<port> pod/finir.sh
# La suppression utilise la clé que RunPod dépose dans l'environnement du conteneur (processus 1) :
# aucune clé n'est lue ni écrite côté Mac. Sans rapatriement complet et vérifié, le pod est laissé
# en marche : le crédit du compte borne alors la dépense.
set -u
: ${RUNPOD_HOTE:?RUNPOD_HOTE manquant} ${RUNPOD_PORT:?RUNPOD_PORT manquant}
ICI=${0:A:h:h}
# Journal hors de resultats/ : le rapatriement y recopie les fichiers du pod et écraserait les
# lignes écrites ici depuis le dernier envoi.
JOURNAL=$ICI/finir.log
# accept-new : sans empreinte connue, ssh poserait sa question au terminal, ce qui suspend un
# script lancé en tâche de fond.
OPT_SSH=(-o "UserKnownHostsFile=$ICI/.ssh_known_hosts" -o StrictHostKeyChecking=accept-new)
SSH=(ssh -p $RUNPOD_PORT $OPT_SSH[@] -o ConnectTimeout=30 root@$RUNPOD_HOTE)
log() { echo "[$(date '+%F %T')] $*" | tee -a $JOURNAL; }

log "attente de la fin de la chaîne"
while true; do
  r=$($SSH[@] 'pgrep -f "[e]nchainer.sh" >/dev/null && echo tourne || echo fini') || { sleep 120; continue; }
  [ "$r" = fini ] && break
  sleep 300
done
log "chaîne terminée : $($SSH[@] 'grep "^\[2026" /workspace/runpod/resultats/etape*.log | tail -1')"

for essai in 1 2 3; do
  RUNPOD_HOTE=$RUNPOD_HOTE RUNPOD_PORT=$RUNPOD_PORT $ICI/pod/synchro.sh adapters >> $JOURNAL 2>&1
  # Vérification : un rsync à blanc ne doit plus rien trouver à transférer.
  reste=$(rsync -an --itemize-changes --exclude 'reprise*' \
    -e "ssh -p $RUNPOD_PORT -o 'UserKnownHostsFile=$ICI/.ssh_known_hosts' -o StrictHostKeyChecking=accept-new" \
    root@$RUNPOD_HOTE:/workspace/runpod/resultats/ $ICI/resultats/ | grep -c '^>f')
  [ "$reste" = 0 ] && break
  log "rapatriement incomplet ($reste fichiers), nouvel essai"
done
if [ "$reste" != 0 ]; then
  log "rapatriement non vérifié : le pod reste en marche"; exit 1
fi
scp -P $RUNPOD_PORT $OPT_SSH[@] "root@$RUNPOD_HOTE:/workspace/*.out" $ICI/resultats/ >> $JOURNAL 2>&1
log "rapatriement vérifié ($(du -sh $ICI/resultats | cut -f1)) ; suppression du pod"
$SSH[@] 'set -a; source <(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(API_KEY|POD_ID)="); set +a
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"' >> $JOURNAL 2>&1
log "commande de suppression envoyée (code $?)"
