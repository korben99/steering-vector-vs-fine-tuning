#!/usr/bin/env bash
# Sur un pod neuf : moitié PyTorch de R7 sans dropout (PROTOCOLE_RUNPOD.md §5), installation
# comprise. Lancé par pod/lancer.sh (jeton Hugging Face). Le nom contient « enchainer.sh » pour
# que finir.sh attende la fin avant de rapatrier.
set -euo pipefail
bash /workspace/runpod/pod/installer.sh
JOURNAL=/workspace/runpod/resultats/etape_r7sd.log
source "$(dirname "$0")/commun.sh"
etape "essai : moitié PyTorch de R7 sans dropout (float32, plan de plomberie)"
python methodes.py tout --model qwen25-15b-essai-f32-sd --plan plomberie \
  --paires-de ../donnees/essai/paires_ministral.jsonl --limit 8 2>&1 | tee -a "$JOURNAL"
python - <<'EOF' 2>&1 | tee -a "$JOURNAL"
import json, sys
from pathlib import Path
d = {f.parent.name: json.loads(f.read_text())["lora"]["dropout"]
     for f in Path("../resultats/qwen25-15b-essai-f32-sd/ft").glob("*/entrainement.json")}
print("dropout consigné :", d)
sys.exit(0 if d and all(v == 0 for v in d.values()) else "un run a été entraîné avec dropout")
EOF
etape "fin"
