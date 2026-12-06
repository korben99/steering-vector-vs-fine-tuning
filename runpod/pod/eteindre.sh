#!/bin/zsh
# Sur le Mac, à côté de finir.sh : supprime le pod dès que finir.sh a écrit un rapatriement
# vérifié. La clé et l'identifiant du pod viennent de runpod_key.txt (lignes RUNPOD_KEY=… et
# RUNPOD_POD_ID=…, ignoré par git, jamais envoyé au pod) ; la clé ne passe que dans un en-tête
# HTTP, jamais dans l'URL ni dans le journal.
#   pod/eteindre.sh
set -u
ICI=${0:A:h:h}
CLES=$ICI/runpod_key.txt
# Lecture ligne à ligne et non par source : le fichier n'est jamais exécuté.
valeur() { grep -m1 "^$1=" $CLES | cut -d= -f2- | tr -d '\r" '; }
RUNPOD_API_KEY=$(valeur RUNPOD_KEY) RUNPOD_POD_ID=$(valeur RUNPOD_POD_ID)
: ${RUNPOD_API_KEY:?RUNPOD_KEY absent de runpod_key.txt} ${RUNPOD_POD_ID:?RUNPOD_POD_ID absent de runpod_key.txt}
JOURNAL=$ICI/finir.log
log() { echo "[$(date '+%F %T')] eteindre : $*" | tee -a $JOURNAL; }
# GraphQL répond 200 même sur une erreur métier : le corps est lu, pas seulement le code HTTP.
appel() {
  curl -s -w '\nHTTP %{http_code} %{errormsg}' -H "Content-Type: application/json" \
    -H "Authorization: Bearer $RUNPOD_API_KEY" -d "{\"query\":\"$1\"}" https://api.runpod.io/graphql
}

# Une clé refusée se voit tout de suite, et pas à la fin de la nuit.
rep=$(appel "query { pod(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }")
if ! print -r -- "$rep" | grep -q "\"id\":\"$RUNPOD_POD_ID\""; then
  log "clé ou identifiant refusé : $(print -r -- "$rep" | tr '\n' ' ' | cut -c1-200) ; rien n'est fait"; exit 1
fi
log "clé acceptée, attente du rapatriement vérifié"
# Seules les lignes écrites après le lancement comptent : le journal garde celles des runs passés.
depart=$(wc -l < $JOURNAL)
while true; do
  nouveau=$(tail -n +$((depart + 1)) $JOURNAL)
  if print -r -- "$nouveau" | grep -q "rapatriement vérifié"; then break; fi
  if print -r -- "$nouveau" | grep -q "reste en marche"; then
    log "rapatriement non vérifié : le pod est laissé en marche"; exit 1
  fi
  sleep 60
done
rep=$(appel "mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }")
log "suppression du pod demandée : $(print -r -- "$rep" | tr '\n' ' ' | cut -c1-200)"
