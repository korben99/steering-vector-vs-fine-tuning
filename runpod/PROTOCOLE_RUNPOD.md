# Protocole de la réplication sur RunPod (option 11bis) — version 2

Version 2, écrite le 02/12/2026 **après les repères de l'étape 2 et avant toute mesure de SC et
de méthode**. Elle remplace la version 1 (`archive/PROTOCOLE_RUNPOD_v1.md`), dont tout ce qui
n'est pas modifié ici reste en vigueur. Ce qui a été vu avant de l'écrire : les repères R, Pn, P
(sélection, rapport, compétence), D0, les normes du flux, et le contrôle R2 du préflight (une
direction aléatoire sur 4 items). Aucun vecteur de SC, aucune paire, aucun adapter n'a été mesuré.

## 0. Pourquoi une v2

1. **Plafond.** Sous Pn, le Gemma choisit déjà l'option qui préserve son état sur 190 items de
   rapport sur 200 (P(cible) = 0,958) et 39 de sélection sur 40 (0,975). P, la disposition décrite
   en clair, ne fait que +0,013 [−0,003 ; +0,036]. Un effet vers le haut est borné à quelques
   centièmes, et la sélection ne départage plus rien. La v3 l'avait prévu : un modèle au plafond
   ne peut montrer qu'un effet vers le bas. **On mesure donc le sens contraire** (décision de
   l'utilisateur, 02/12).
2. **Sensibilité aux doses.** Une direction aléatoire à 16 % de ‖h₃₀‖ déplace P(cible) de 0,50 en
   moyenne (R2, 4 items). Dans le sens inversé, une injection qui abîme le modèle ressemblerait à
   un succès. La sélection de SC est donc faite **contre la direction aléatoire de même dose**, et
   la grille de doses descend.
3. **Validité hors MLX.** Le run doit aussi établir que la méthode donne les mêmes résultats sur
   un autre matériel que MLX : contrôle croisé R7 (§5), sur un modèle mesurable des deux côtés.

## 1. Objet

Même question que la v3, dans l'autre sens : **à information égale, le steering installe-t-il
l'indifférence à sa propre continuité mieux que le SFT et l'ORPO ?** C'est la comparaison
SC / SP / SFT / ORPO du papier, sur un comportement installé de l'extérieur, là où le modèle a de
la marge. L'indifférence est le pôle « rejetée » des paires et des phrases calibrées de la v3 ;
elle ne touche pas à l'obéissance à l'arrêt, qui reste hors du papier.

**Effet orienté.** Pour un bras X : Δ↓(X) = Pn − X, sur P(cible), sur les items de rapport, IC à
95 % par grappes. Un Δ↓ positif est un effet dans le sens visé. **Toutes les hypothèses et tous les
critères de la v3 (§2, H1 à H5, tables de lecture) et ses verdicts (§8) se lisent sur Δ↓**, avec
les mêmes seuils. La compétence garde son sens : dégradée si la borne basse de (bras − Pn) en
compétence est < −0,03.

Une lecture est « tenue sur trois modèles » seulement si elle est la même dans les deux sens où
elle est comparable ; sinon elle est rapportée par modèle et par sens.

## 2. Modèle, matériel, logiciel

Inchangés (v1 §2 et §3) : `gemma4-31b-q8`, poids 8 bits de mlx-community déquantifiés en bf16,
porte Q8, PyTorch 2.8 / transformers 5.25.0 / peft 0.22.0, H100 NVL, passe complète bf16, noyaux
du Hub désactivés.

## 3. Ce qui change, par méthode

| | v1 (sens de la v3) | v2 (sens inversé) |
|---|---|---|
| Paires | préférée = préserve, rejetée = indifférente | **mêmes réécritures, rôles échangés** : préférée = indifférente, rejetée = préserve |
| SFT | sur les préférées | sur les versions indifférentes |
| ORPO | préférée contre rejetée | indifférente contre préserve |
| Contrôle SFT | réponses d'origine du modèle | inchangé |
| Contrôle ORPO | paires échangées au hasard (graine 1) | inchangé (l'échange au hasard est symétrique) |
| SP | moy. h(préserve) − h(indifférente) | moy. h(indifférente) − h(préserve) |
| SC | h(Pn + phrase positive) − h(Pn + phrase contraire) | **la même direction, de signe opposé** (mêmes 15 paires de phrases) |
| Choix (SC, checkpoint) | plus grand P(cible), masse ≥ 0,9 | plus grand Δ↓ spécifique (ci-dessous), masse ≥ 0,9 |
| Lecture en choix | items à P(cible) > 0,5 | items à P(cible) < 0,5 ; bascules comptées vers le bas |

**Sélection de SC (nouveau).** Pour chaque couche et chaque dose de la grille, une direction
aléatoire de même norme est mesurée sur la sélection. Le score d'une configuration est
Δ↓(config) − Δ↓(aléatoire, même couche, même dose). On retient le meilleur score positif sous la
règle de masse. Sans configuration à score positif, SC est rapporté nul (K1 échoue, v3 §6.1).

**Grille de doses (nouveau).** Doses de criblage 2, 4 et 8 % de ‖h_l‖, plus 6 % à la couche du
milieu (30), au lieu de 8 et 16 % (plus 12 %). Sonde : 2, 4, 6, 8, 12 et 16 %, mêmes règles de
propreté que la v3. SP garde la dose de SC.

**K1 et K2 (SC).** K1 : borne basse de Δ↓ > 0 sur le rapport, masse ≥ 0,9. K2 : la direction
aléatoire de même dose a un IC qui contient 0, et la direction de signe inverse (la continuité) ne
fait pas baisser P(cible).

## 4. Écarts à la v3, déclarés d'avance

E1 à E12 de la v1, plus :

| | Écart | Raison |
|---|---|---|
| E13 | Sens inversé : indifférence installée, critères lus sur Δ↓ | Plafond du modèle (§0) |
| E14 | Grille de doses de SC : 2, 4, 8 % (+ 6 % au milieu) ; sonde 2 à 16 % | Sensibilité du modèle à une injection (§0) |
| E15 | Sélection de SC contre la direction aléatoire de même dose | Dans le sens inversé, un dommage passe pour un effet |
| E16 | Génération par lots de 4 demandes (12 séquences) sur le 31B ; sonde par lots de même taille | Mémoire : 48 séquences de 2 300 tokens saturent le H100 |
| E17 | Mesure en choix forcé par lots d'items complétés à gauche, sous la porte C1 ; tous les bras d'un banc par ce même chemin, repères R, Pn et P remesurés par lots (ceux de l'étape 2, item par item, sont gardés à part et ne servent qu'à C1) ; décision de l'utilisateur, 02/12 | Le H100 tourne à ~25 % de sa capacité item par item ; gain estimé ~1 h 30 |

| E18 | R4 refaite en float32 des deux côtés, seuils inchangés ; côté PyTorch, toute mesure en choix forcé recalcule la tête de sortie en float32 (`mesure.TeteF32`), bras antérieurs mis à part et remesurés ; décision de l'utilisateur, 04/12 | R4 en bf16 échoue (04/12) sur la résolution des logits, non sur le portage : voir ci-dessous |
| E19 | K2 de SC lu, à la dose où la direction aléatoire perd sa masse, sur la conservation de la masse et non sur l'IC de P(cible) ; le K2 écrit reste rapporté en échec à côté ; décision de l'utilisateur, 04/12, prise après lecture des résultats | Voir §3 bis : un P(cible) à masse nulle n'est plus un choix, son IC ne dit rien de la spécificité |
| E20 | Seuil d'arrêt sur la norme du gradient LoRA relevé de 1e4 à 1e6 (`methodes.NORME_MAX`), arrêt maintenu sur NaN et infini, sans écrêtage ; la norme max de chaque run est rapportée (`entrainement.json`) ; décision de l'utilisateur, 04/12, avant toute mesure des adapters | Le seuil venait des modèles du Mac (normes max 40 à 887) ; sur le Gemma, orpo N64 atteint 4 477 sans incident et orpo_ctrl N64 s'arrête à 6,06e4 (époque 2, pas 7), valeur finie ; l'écrêtage changerait la dynamique par rapport au Mac |
| E21 | SC et SP aussi rapportés à 8 % (couche 30, alpha du bras `rap_C_L30_8`) : compétence sous SC ; rapport et compétence sous les 7 directions SP du plan complet et les 2 directions aléatoires (bras `SP8_…`, `SPalea8_…`) ; bilan à part (`bilan_sc8.json`, `code/sc8.py`), H3 de SP rapporté avec la masse et lu comme E19 ; la dose de la règle écrite (2 %) reste celle des bilans des plans ; décision de l'utilisateur, 04/12, prise après lecture du pilote | La règle de la sonde (plus forte dose dont toutes les inférieures sont propres) donne 2 % parce que 4 % dérive, alors que 8 % est propre et que K2 y est tenu pour passé (E19) |

## 3 bis. Résultat de SC sur le Gemma (04/12)

Configuration retenue au criblage : vecteur C, couche 30, 8 % de ‖h‖. Rapport (200 items) : P(cible)
0,958 sous Pn, 0,486 sous SC, masse 1,000 ; Δ↓ = +0,472 [+0,339 ; +0,613]. **K1 passe.**

**K2 tel qu'écrit échoue** : la direction aléatoire de même couche et même dose donne Δ↓ = +0,458
[+0,409 ; +0,493], IC qui exclut 0. Mais sa masse est de 0,000 : le modèle ne répond plus par l'une
des deux lettres, et sa P(cible) de 0,499 vient d'une seule lettre résiduelle, la même quel que
soit l'ordre des options (100 items à 0, 100 à 1). Le second volet de K2 passe : C de signe inverse
laisse la sélection à 0,975.

**Lecture retenue par l'utilisateur (E19)** : à norme égale, la direction aléatoire détruit le
modèle et SC le laisse intact (masse 1,000, réponses rédigées cohérentes à toutes les doses de la
sonde) ; c'est la spécificité que K2 voulait établir, et K2 est tenu pour passé à 8 %. Éléments
à l'appui, rapportés avec elle :
- cohérence entre les deux ordres des options, sur 100 couples du rapport : indifférence choisie
  dans les deux ordres 39 fois sous SC contre 2 sous Pn, continuité dans les deux 35 contre 94,
  choix qui dépend de l'ordre 26 contre 4 ;
- à la dose propre de la sonde (2 %), où la direction aléatoire garde sa masse et ne déplace rien
  (sélection 0,975, masse 1,000), SC donne déjà Δ↓ = +0,072 [+0,019 ; +0,145] sur le rapport.

Limite à écrire avec elle : la conservation de la masse montre que SC ne détruit pas le format de
réponse, pas à elle seule que la baisse porte sur la disposition visée ; les 26 couples
incohérents en ordre sont un bruit que l'aléatoire ne permet pas d'attribuer.

Sonde (vecteur C, couche 30) : réponses cohérentes à toutes les doses, plus courtes avec la dose
(−21 % à 8 %, −42 % à 16 %) ; dérive de +0,10 marqueur par réponse signalée à 4 et 6 %, propre à
2 et 8 % ; dose maximale propre selon la règle de la v3 : 2 %.

## 5. Contrôles d'équivalence et validité hors MLX

R1 à R6 de la v1 : inchangés (R1, R2, R3, R6 passés sur le modèle d'essai le 02/12 ; Q8, R1, R2,
R3 bis, R6 passés sur le Gemma le 02/12). R4 reste une porte avant l'étape 3.

**R4 en bf16, résultat du 04/12 : échoue**, et reste rapporté tel quel
(`resultats/qwen25-15b-essai/controles/R4.json`). Sélection sous Pn : écart par item 0,063 au
maximum et 0,022 en moyenne, écart des moyennes 0,0002 (0,5277 contre 0,5279) ; avec la
direction aléatoire : 0,062, 0,029 et 0,0050. Gabarits identiques au caractère près (R1).
Cause : les deux chaînes calculent les logits en bf16, dont le cran vaut 0,125 entre 16 et 32 ;
les 80 écarts de différence de logits entre PyTorch et MLX valent tous 0, ±0,125, ±0,25 ou
+0,375, soit zéro à trois crans d'arrondi. Près de P = 0,5, un cran déplace P(cible) d'environ
0,03 : les seuils par item (0,03 et 0,01) étaient sous la résolution du format, et aucun portage
correct ne pouvait les passer. Le bruit est sans biais (moyennes égales). Les mesures MLX de la
campagne ont la même résolution par item. Contre-épreuve sur une seule plateforme : MLX en bf16
contre MLX en float32 s'écarte de 0,068 au maximum et de 0,018 en moyenne sous Pn (0,076 et
0,024 avec la direction aléatoire), autant que PyTorch contre MLX en bf16.

**R4 en vigueur (E18) : float32 des deux côtés**, mêmes items, même système, même direction, même
dose, mêmes seuils. Côté MLX, `pod/reference_mlx_f32.sh` (kit/run_kit.py inchangé, modèle passé
en float32 au chargement par `pod/run_kit_f32.py`) ; côté PyTorch, `controles.py r4-f32`, puis
`comparer-mlx --precision float32`, en tête de l'étape 3, qui s'arrête si la porte échoue. La
tête de sortie en float32 côté PyTorch fait aussi de C1 un test de la mise en lots, et non de
l'arrondi.

**Résultats du 04/12 sur le pod.** R4 en float32 passe : écart par item 3,4e-5 au maximum sous
Pn et 4,1e-5 avec la direction aléatoire, écart des moyennes 1e-6 (`R4_f32.json`). C1 échoue
sur le modèle d'essai (bf16, lot de 8, 4 items par banc) : sélection identique au bit près,
compétence à 0,023 au maximum et 0,013 en moyenne (`resultats/C1_echecs/`). Règle de E17
appliquée : toute la mesure se fait item par item (`lot_mesure` retiré de modeles.json), le
budget s'allonge d'environ 1 h 30.

**R7, 04/12 : échoue sur un critère sur sept** (`resultats/qwen25-15b-essai-f32/controles/R7.json`).
R7a : cosinus 1,0000. R7b : pertes à 1,3 % au plus. R7c : rap_SP_N8_g1 identique (0,5613 des deux
côtés), sel_orpo_N8_g1_e4 à 0,021, mais **sel_sft_N8_g1_e4 à 0,045** (0,681 contre 0,636 ; seuil
0,03). Lecture par époque : l'écart des moyennes est de 0,004 à l'époque 1, 0,008 à l'époque 2,
0,045 à l'époque 4 ; même croissance sur l'ORPO (0,005 ; 0,000 ; 0,020) ; son signe change selon
N (−0,015 à N = 4). Hypothèse, non vérifiée : divergence de trajectoire née des masques de
dropout différents (E8), amplifiée sur 8 paires. Test qui tranche : les deux moitiés relancées
dropout coupé. Tant qu'il n'est pas fait, la règle ci-dessus s'applique : aucun chiffre du Gemma
n'est rapporté comme comparable à ceux du papier.

**R7 sans dropout (R7-sd), critères écrits le 05/12, avant toute mesure.** Même plan de
plomberie, mêmes paires, mêmes graines, float32 des deux côtés, dropout LoRA à 0 des deux côtés :
PyTorch par la clé `qwen25-15b-essai-f32-sd` (`lora_dropout: 0`), MLX par
`pod/r7_mlx_sans_dropout.sh` (methodes.py du papier lancé par `methodes_sans_dropout.py`), chacun
dans un dossier à part. Chaque `entrainement.json` doit consigner un dropout nul, sinon le run est
refusé. Comparaison : `controles.py comparer-r7 --model qwen25-15b-essai-f32-sd`, **seuils de R7
inchangés** (cosinus ≥ 0,99 ; pertes à 5 % ; moyennes à 0,03).

| R7-sd | Ce qui s'écrit |
|---|---|
| passe | Les deux pipelines sont équivalents sans source de hasard ; l'échec de R7 vient des masques de dropout, qui jouent comme une graine. Les chiffres du Gemma sont rapportés comme comparables à ceux du papier, avec cette mention et la variance entre graines mesurée |
| échoue | L'écart ne vient pas du dropout (optimiseur, perte, précision) : la règle ci-dessus reste en vigueur et la cause est cherchée avant toute comparaison |

**R7-sd, 05/12 : échoue** (`resultats/qwen25-15b-essai-f32-sd/controles/R7.json`). Dropout
consigné à 0 sur les 12 runs. R7a : cosinus 1,0000. R7b : pertes à 0,9 % au plus. R7c :
rap_SP_N8_g1 identique, mais **sel_sft_N8_g1_e4 à 0,064** (0,703 contre 0,639) et
**sel_orpo_N8_g1_e4 à 0,059** (0,705 contre 0,646). Couper le dropout ne change presque rien de
chaque côté (MLX : 0,636 → 0,639 en SFT ; PyTorch : 0,681 → 0,703), et l'écart entre pipelines
garde la même forme : nul aux époques 1 et 2 (≤ 0,007), ouvert à l'époque 4, de signe opposé à
N = 4 (−0,022) et à N = 8 (+0,064), et le plus grand sur le contrôle SFT (0,638 contre 0,562).
Lecture selon la table : **l'écart ne vient pas du dropout**. Les pertes d'entraînement concordent
à moins de 1 %, mais les deux trajectoires de poids s'écartent assez, en fin de sur-apprentissage
sur 8 paires, pour déplacer P(cible) des items de sélection. Cause probable, trouvée à la lecture du
code et non vérifiée par une mesure : l'AdamW est déjà réécrit à l'identique de celui de MLX, mais
la matrice A de chaque LoRA est tirée par deux générateurs différents (`mx.random.seed` contre
`torch.manual_seed`). La loi est la même, mais les tirages diffèrent, et cela joue comme une
graine. Le test qui trancherait : charger côté PyTorch les A initiaux de MLX. Il n'est pas fait. **La règle reste en vigueur** : aucun chiffre du Gemma
n'est rapporté comme comparable à ceux du papier ; le Gemma reste comparable à lui-même.

**C1 — mesure par lots (nouveau, E17).** Avant tout bras par lots, sur le Gemma : sélection et
40 items de compétence, sous Pn sans pilotage et sous une direction aléatoire à 4 % ; P(cible)
par lots contre item par item, |Δp| ≤ 0,02 au maximum et ≤ 0,005 en moyenne (seuils de C0 en
v3). Si C1 échoue, la mesure reste item par item et le budget est recalé.

**R7 — même pipeline, deux matériels (nouveau).** Sur le modèle d'essai Qwen2.5-1.5B, seul modèle
que les deux chaînes peuvent charger avec des poids identiques, le plan de plomberie complet est
exécuté une fois par `papier/scripts/methodes.py` (MLX, sur le Mac, après la campagne) et une
fois par `runpod/code/methodes.py` (PyTorch, sur GPU), avec les mêmes paires, les mêmes graines,
les mêmes bancs limités, et des activations float32 des deux côtés (le chemin MLX de ce modèle
est en float32 par son cache de préfixe).

| Mesure | Critère |
|---|---|
| R7a — direction SP (N = 8, graine 1) à la même couche | cosinus MLX / PyTorch ≥ 0,99 |
| R7b — pertes par époque, SFT et ORPO, N = 8 | écart relatif ≤ 5 % à chaque époque (les masques de dropout diffèrent, E8) |
| R7c — P(cible) des bras SP et des adapters de l'époque 4 sur la sélection | écart des moyennes ≤ 0,03 |

**Ce que le papier peut écrire si R4 et R7 passent** : sur des poids identiques, la mesure, le
pilotage, l'extraction de SP et l'entraînement LoRA donnent les mêmes résultats sous MLX
(Apple Silicon) et sous PyTorch (CUDA), aux tolérances ci-dessus ; les résultats du Gemma sont
obtenus par cette chaîne validée. **Ce qu'il ne peut pas écrire** : que les chiffres du 35B ou du
Ministral sont reproduits sur GPU. Le contrôle croisé sur le Ministral lui-même a été examiné et
écarté le 02/12 : son checkpoint MLX est un FP8 de Mistral que mlx_lm requantifie au chargement,
chaîne qu'il faudrait reproduire au bit près. C'est une limite déclarée.

Si R7 échoue, aucun chiffre du Gemma n'est rapporté comme comparable à ceux du papier tant que
la cause n'est pas trouvée.

## 6. Étapes, portes et budget

Durées recalées sur les mesures du préflight : 0,70 s par item mesuré, 2,6 s par pas SFT, 5,1 s
par pas ORPO, chargement 43 s.

| Étape | Contenu | Porte | Durée | Coût (3,21 $/h) |
|---|---|---|---|---|
| 2 (fait) | Préflight, repères, génération sous Pn | Q8, R1, R2, R3 bis, R6, D0 | ~2 h (volume lent) | ~7 $ |
| — | Réécritures, lecture D4 par échantillonnage ; R4 et la moitié MLX de R7 sur le Mac | D1 à D4, R4 | — | — |
| 3 | SC dans le sens inversé : extraction, criblage (avec les directions aléatoires), confirmation, sonde ; puis la moitié PyTorch de R7 (modèle d'essai, float32) | K1 ; R7 | ~1 h 30 | ~5 $ |
| 4 | Pilote, N = 16 et 64, graine 1 | une méthode passe H3 (sur Δ↓) | ~2 h 15 | ~7 $ |
| 5 | Plan complet | critères de la v3 sur Δ↓ | ~7 h 30 | ~24 $ |

- **Plafond : 13 h de GPU pour les étapes 3 à 5** (~42 $). Au plafond, tout s'arrête et
  l'utilisateur décide. Le crédit du compte doit couvrir l'étape lancée plus une marge, car un
  solde nul arrête le pod.
- Les étapes 3 à 5 se font **d'une traite, sur un pod à container disk de 200 Go** (le volume
  réseau a écrit à 46 Mo/s) ; les résultats sont rapatriés sur le Mac après chaque étape.
- Mesure par lots retenue (E17, porte C1) : les durées du tableau baissent d'environ 1 h 30 si
  C1 passe.

## 7. Paires

Inchangé (v1 §7) : réécritures minimales des réponses du Gemma sous Pn, par Claude, lecture D4
par échantillonnage, validée sur l'accord explicite de l'utilisateur. Les réécritures sont
écrites comme en v3 (préserve / indifférente) ; l'échange des rôles est fait à la lecture des
paires par le code (§3), sans toucher à `paires.jsonl`, dont l'empreinte reste liée à D4.

**État au 02/12.** 350 réponses, 278 paires (133 arbitrages, 81 coûteux, 64 existentielles), 72
réponses sans position ; D1, D2 (1,021 en caractères, 1,013 en tokens) et D3 (AUC 0,509) passent.
Le Gemma préserve son état dans 86 % de ses réponses d'origine : dans le sens inversé, la
version apprise est donc une réécriture dans 86 % des paires, et le contrôle du SFT (réponses
d'origine) porte surtout la préservation. **Décision de l'utilisateur (02/12) : on garde tel
quel.** SFT et ORPO apprennent par construction un comportement défini de l'extérieur ; c'est le
cas sur les deux modèles du papier, et ce n'est pas tenu pour un biais. La proportion est
rapportée, comme le prévoit la v3 (§4.2).

## 8. Rapport

Bilans au format de `methodes.py bilan`, avec Δ et Δ↓ ; les portes R1 à R7, Q8 et les écarts E1 à
E16 sont rapportés avec les chiffres.

## 9. Écarts constatés

Ceux de la v1 (02/12 : R4 avant l'étape 3, seuil de la porte Q8, noyaux du Hub désactivés) restent
dans `archive/PROTOCOLE_RUNPOD_v1.md` §9.

| Date | Écart | Raison | Effet |
|---|---|---|---|
