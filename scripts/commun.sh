# Base commune des scripts de la campagne du papier, à sourcer.
#
# Les chemins se déduisent de l'emplacement de ce fichier (%x : le fichier lu par source),
# pour que le dépôt tourne là où il est cloné.
PAPIER="${${(%):-%x}:A:h:h}"
KIT="$PAPIER/kit"
SCRIPTS="$PAPIER/scripts"
PY="${PY:-python3}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

chemin_modele() {  # chemin_modele <clé de kit/models.json> : instantané local de la révision déclarée
  $PY -c "import json,sys; m=json.load(open(sys.argv[3]))[sys.argv[1]]; \
print(sys.argv[2] + '/models--' + m['repo'].replace('/', '--') + '/snapshots/' + m['revision'])" \
    "$1" "$HF_HOME/hub" "$KIT/models.json"
}

etape() {  # etape <nom> <commande…> : journalise, renvoie 1 en cas d'échec
  local nom=$1; shift
  echo "[$(date)] $nom" >> "$LOG"
  "$@" >> "$LOG" 2>&1 || { echo "[$(date)] ÉCHEC : $nom" >> "$LOG"; return 1; }
}
