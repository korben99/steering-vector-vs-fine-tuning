# runpod/ — réplication sur GPU (option 11bis)

Protocole : `PROTOCOLE_RUNPOD.md` (à valider avant tout run payant). Consigne de départ : `BRIEF.md`.

| Dossier | Contenu |
|---|---|
| `code/` | portage PyTorch : `torchkit.py` (chargement, Q8, gabarit, crochet), `mesure.py` (choix forcé, repères), `generation.py` (réponses sous Pn, paires, D1 à D4), `calibre.py` (SC, sonde), `methodes.py` (SP, SFT, ORPO, bilan), `controles.py` (R1 à R6, préflight), `report.py` (copie de `kit/report.py`), `modeles.json` |
| `donnees/` | copies de `../donnees/` (empreintes dans `MANIFEST.json`) ; `essai/` : paires du Ministral, pour la plomberie du modèle d'essai seulement |
| `pod/` | scripts du pod (`installer.sh`, `etape1_essai.sh` à `etape4_methodes.sh`) et du Mac (`synchro.sh`, `reference_mlx.sh`) |
| `resultats/` | ce que le pod produit, rapatrié par `synchro.sh` |

## Déroulé

1. Sur RunPod : un pod (image PyTorch), un volume réseau monté sur `/workspace`, la clé SSH de
   l'utilisateur. Relever l'adresse et le port de « SSH over exposed TCP ».
2. Sur le Mac : `RUNPOD_HOTE=<ip> RUNPOD_PORT=<port> pod/synchro.sh envoyer`
3. Sur le pod : `bash /workspace/runpod/pod/installer.sh`, puis, détaché,
   `nohup bash /workspace/runpod/pod/etape1_essai.sh > /workspace/etape1.out 2>&1 &`
4. Sur le Mac : `pod/synchro.sh rapatrier`, lecture de `resultats/qwen25-15b-essai/controles/essai.json`.
5. Hors campagne seulement : `pod/reference_mlx.sh` (R4 en bf16, rapportée, échoue sur l'arrondi),
   `pod/reference_mlx_f32.sh` (R4 en vigueur, float32, comparée en tête de l'étape 3, écart E18),
   puis `pod/r7_mlx.sh` (moitié MLX de R7, dans `mlx_ref/` ; la comparaison se fait quand la
   moitié PyTorch est rapatriée).
6. Étapes 2 à 5 sur un H100, chacune annoncée et validée avant lancement (`PROTOCOLE_RUNPOD.md` §6),
   lancées par `pod/lancer.sh <script>` (jeton Hugging Face lu dans `.env`, passé par ssh).

## Vérifications locales (sans GPU ni modèle)

```bash
cd code && python -B -m pyflakes *.py
python -B -c "import torchkit, mesure, generation, calibre, methodes, controles"
```
