#!/usr/bin/env bash
# Sur le pod, une fois par volume : environnement Python dans /workspace, qui survit à l'arrêt
# du pod. Les versions sont figées ici et relevées dans resultats/environnement_pod.txt.
set -euo pipefail
cd /workspace
if [ ! -x /workspace/venv/bin/python ]; then
  # --system-site-packages : le torch CUDA de l'image RunPod est repris tel quel.
  python3 -m venv --system-site-packages /workspace/venv
fi
source /workspace/venv/bin/activate
pip install --upgrade pip
# Image Ubuntu sans PyTorch : la roue CUDA de PyTorch embarque ses bibliothèques, seul le
# pilote NVIDIA de l'hôte est requis.
python -c "import torch" 2>/dev/null || pip install torch
pip install "transformers==5.25.0" "peft==0.22.0" accelerate safetensors huggingface_hub tokenizers numpy
python - <<'EOF'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "peft", peft.__version__)
assert hasattr(transformers, "AutoModelForImageTextToText")
EOF
mkdir -p /workspace/runpod/resultats
pip freeze > /workspace/runpod/resultats/environnement_pod.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv >> /workspace/runpod/resultats/environnement_pod.txt
