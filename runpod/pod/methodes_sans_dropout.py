"""Moitié MLX de R7 sans dropout : methodes.py du papier, LoRA à dropout nul.

Copié par pod/r7_mlx_sans_dropout.sh à côté de la copie de methodes.py, puis lancé à sa place,
avec les mêmes arguments. methodes.py lit LORA à chaque construction des couches LoRA et à
chaque écriture de entrainement.json : la valeur posée ici avant main() s'applique partout et
se trouve consignée dans les résultats. Le script du papier n'est pas modifié.
"""
import sys

import methodes

methodes.LORA["dropout"] = 0.0

if __name__ == "__main__":
    sys.exit(methodes.main())
