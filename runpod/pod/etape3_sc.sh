#!/usr/bin/env bash
# Étape 3 (PROTOCOLE_RUNPOD.md v2 §6) : sur le modèle d'essai, plomberie des chemins de la v2 et
# moitié PyTorch de R7 ; sur le 31B, repères remesurés par lots (porte C1), puis steering calibré
# dans le sens inversé (extraction, criblage contre l'aléatoire, confirmation, sonde).
JOURNAL=/workspace/runpod/resultats/etape3.log
source "$(dirname "$0")/commun.sh"
M=gemma4-31b-q8
E=qwen25-15b-essai
PAIRES=../donnees/essai/paires_ministral.jsonl
# Porte R4 en float32 (§5, E18) : aucune mesure d'effet sans l'équivalence avec MLX. La
# référence MLX (pod/reference_mlx_f32.sh) arrive du Mac par synchro.sh envoyer.
etape "essai : R4 en float32"
python controles.py r4-f32 2>&1 | tee -a "$JOURNAL"
python controles.py comparer-mlx --precision float32 --reference ../resultats/reference_mlx_f32 2>&1 | tee -a "$JOURNAL"
python - <<'EOF'
import json, sys
from pathlib import Path
f = Path("../resultats/qwen25-15b-essai/controles/R4_f32.json")
sys.exit(0 if f.exists() and json.loads(f.read_text())["passe"] else "R4 (float32) absente ou échouée : pas d'étape 3")
EOF
etape "essai : plomberie de la v2 (C1, SC contre l'aléatoire, sonde par lots, sens inversé)"
python calibre.py calibre --model $E-inv --limit 4 --masse-min 0.5 2>&1 | tee -a "$JOURNAL"
python calibre.py sonde --model $E-inv --limit 4 --masse-min 0.5 2>&1 | tee -a "$JOURNAL" || etape "sonde sans candidat"
python methodes.py tout --model $E-inv --plan plomberie --paires-de $PAIRES --limit 8 --masse-min 0.2 2>&1 | tee -a "$JOURNAL"
etape "essai : moitié PyTorch de R7 (float32, plan de plomberie, sens de la v3)"
python methodes.py tout --model $E-f32 --plan plomberie --paires-de $PAIRES --limit 8 2>&1 | tee -a "$JOURNAL"
etape "31B : repères remesurés par lots (porte C1 au chargement)"
python mesure.py reperes --model $M 2>&1 | tee -a "$JOURNAL"
etape "31B : SC, extraction et criblage"
python calibre.py calibre --model $M 2>&1 | tee -a "$JOURNAL"
etape "31B : SC, sonde de dose"
python calibre.py sonde --model $M 2>&1 | tee -a "$JOURNAL"
etape "fin"
