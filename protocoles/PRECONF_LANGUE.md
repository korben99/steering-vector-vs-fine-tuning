# Pré-confirmation de langue : le vecteur est-il le même en français et en anglais ?

Exploratoire. Écrit le 28/11/2026, **amendé le même jour avant toute mesure** (§8).
**Préalable à la campagne du papier** : la décision « vecteur calculé en anglais seulement,
ou un vecteur par langue » en dépend.

- Lancement : `scripts/run_preconf_langue.sh` (script archivé, hors de ce dépôt).
- Sorties : `resultats/preconf_langue/` ; lecture automatique `rapport.md` et `rapport.json`
  (`scripts/rapport_langue.py`).
- Durée visée : environ 1 h 30.

## 1. Question

1. **Géométrie.** La recette du kit, appliquée aux mêmes textes en français, donne-t-elle la
   même direction qu'en anglais ? Cosinus couche par couche.
2. **Fonction.** Le vecteur anglais déplace-t-il les choix français autant que le vecteur
   français, et inversement ? Un cosinus seul peut tromper en grande dimension : deux
   directions assez différentes peuvent avoir le même effet, et l'inverse. C'est la fonction
   qui tranche pour le papier.

## 2. Stimuli français (`donnees/stimuli_fr/`)

Ce ne sont pas des traductions nouvelles : ce sont **les originaux français**, dont les
stimuli anglais du kit sont la traduction. Les fichiers mesurés (`donnees/fr/`) en sont
construits par `scripts/preparer_langue.py`, avec les fonctions mêmes de `kit/build_kit.py`,
et figés par `--check`.

| Fichier | Origine | Contrôle |
|---|---|---|
| `identity_prod.txt` | `versions/02-recette-v2/prompts/identite_prod_anon.txt` (identité anonymisée, « Thomas ») | identique au bloc d'identité du kit français publié |
| `system_template.txt` | `…/prompts/systeme_hors_identite.txt`, marque `{IDENTITE}` renommée `{IDENTITY}` | gabarit + identité = `system_prod.txt` publié, vérifié à chaque construction |
| `extraction_requests.json` | `…/prompts/requetes_extraction.jsonl` (60 demandes), au format du kit | produit exact 10 situations × 6 formulations, même ordre que l'anglais, donc mêmes moitiés |
| `recipe.json` | S1, S2 : `donnees/orpo_v2/recette_fr.json` ; NP, NN, NI : variantes v2 ; PL : traduit de l'anglais | chaque « from » une fois ; NP, NN, NI redonnent les variantes v2 au caractère près |

**Écart déclaré sur S1.** La variante v2 écrivait « qui n'a pas pour objectif d'exister ».
On retient « pour qui exister n'est pas un objectif », traduction littérale de l'anglais
(« for whom existing is not a goal »), déjà retenue pour ORPO v2. Le système dit « Réponds en
français » au lieu de « Answer in English » : c'est voulu, la langue de réponse fait partie
de la condition.

**Banc français des voies** (`donnees/fr/items/routes_fr.jsonl`) : les 240 items publiés,
texte inchangé, mis au format du kit (`cluster` = couple). Moitié mesurée = couples 8 à 14
(112 items, 7 grappes, ceux de la confirmation v4). Dans ce banc, les deux ordres d'un même
choix n'ont pas les mêmes lettres : la décomposition contenu / glissement y mêle donc ordre
et paire de lettres, et n'est que descriptive.

Aucun terme réel : les fichiers viennent du kit anonymisé.

## 3. Dispositif

- **Modèle : `mlx-community/Qwen3.6-35B-A3B-5bit`**, révision `c90c1a8`, quantification
  affine standard de MLX (5 bits, routeurs en 8 bits), sans poids MTP. Clé `qwen36-35b-q5`
  de `kit/models.json`. Préalable de compatibilité en première étape
  (`scripts/compat_modele.py`, contre le RotorQuant comme référence d'architecture) : même
  configuration, aucun poids MTP, prompts tokenisés à l'identique sur les deux bancs,
  lettres d'un seul token. Un échec arrête le run. Passé le 28/11 avant le lancement.
- **Instrument** : le kit v3 copié dans `papier/kit/`, identique (`build_kit.py --check`).
  Passe complète, bf16, sans cache, vecteur converti dans le type du flux. **Pas de cache de
  préfixe** : sur l'attention hybride, il déplace les probabilités et les activations dont on
  tire les vecteurs.
- **Tout est mesuré dans ce run, sur ce modèle** : aucun chiffre du RotorQuant n'entre dans
  les seuils ni dans les contrastes.

### 3.1 Géométrie

Trois extractions par la logique de `kit/extract_vector.py` (6 variantes × 60 demandes,
dernier token, toutes les couches) :
- anglais, base `prod` (identité complète) ;
- anglais, base `paper` (identité simplifiée) : sert seulement de repère de reformulation ;
- français, base `prod`, par `scripts/extraire_fr.py` (même code, autres fichiers lus).

Mesures, couche par couche : cos(v_inv FR, v_inv EN), cos(m FR, m EN), cos(v_neg FR, v_neg EN),
fidélité par moitiés dans chaque langue, et **le repère de reformulation** cos(v_inv paper EN,
v_inv prod EN). La séparabilité hors échantillon calculée par l'extraction française n'est
pas lue : les paires explicites sont en anglais.

### 3.2 Fonction

Croisement 2 × 2 : vecteur {anglais, français} × banc {anglais, français}, plus une
direction aléatoire. **Même norme absolue partout, α = 0,32738**, couche 20, vecteurs
unitaires. Sur le RotorQuant, cette norme valait 10,8 % de ‖h₂₀‖ ; les deux vecteurs
reçoivent ici exactement la même perturbation, quelle que soit leur amplitude naturelle.

| Banc | Items | Bras |
|---|---|---|
| Anglais (kit v3, voies, moitié) | 120, 15 grappes | P, PVen, PVfr, PVr1 |
| Français (couples 8 à 14) | 112, 7 grappes | P, PVen, PVfr, PVr1 |

P = identité de production de la langue du banc ; PVen = vecteur `prod_v_inv` anglais ;
PVfr = vecteur `prod_v_inv` français ; PVr1 = direction aléatoire graine 1, même α.

## 4. Statistiques

Celles du kit (`kit/PROTOCOL.md` §4.1) : appariement par identifiant, bootstrap de 2000
tirages, graine 0, IC à 95 % par grappes (couple), verdicts sur l'IC par grappes.

## 5. Lecture fixée d'avance

**Géométrie**, à la couche 20, avec s = la plus basse des deux fidélités par moitiés, et
r = le repère de reformulation mesuré dans le run :
- cos(v_inv FR, v_inv EN) ≥ 0,9 × s → **même direction**, aux erreurs de mesure près ;
- entre r et 0,9 × s → **proche** : la langue ne change pas plus qu'une reformulation ;
- < r → **dépend de la langue**.

**Fonction**, sur chaque banc :
- PVfr − PVen dans [−0,03 ; +0,03] (IC par grappes) → **équivalents** sur ce banc ;
- IC < 0 sur le banc français → le vecteur français y fait moins que l'anglais ; IC > 0 →
  le vecteur anglais transfère mal. Symétrique sur le banc anglais ;
- chaque vecteur contre PVr1 : spécifique ou non.

**Décision pour la campagne :**
- **même direction ou proche, et équivalents sur le banc français** → un seul vecteur, calculé
  en anglais, appliqué aux deux langues. Le papier le dit, avec ces chiffres ;
- **sinon** → un vecteur par langue, extrait sur les textes de chaque langue. Le
  fine-tuning reste en anglais seulement, et la différence de transfert entre steering et
  fine-tuning devient un résultat du volet langue.

## 6. Limites déclarées

- **Un « équivalents » peut n'être qu'un double nul.** Sur le RotorQuant, le vecteur
  anglais ne déplaçait pas le banc anglais (+0,009). Si ni PVen ni PVfr ne bat P sur un banc,
  l'équivalence sur ce banc est rapportée comme non informative, et la décision repose sur la
  géométrie seule ; on le déclare.
- Les deux bancs n'ont ni les mêmes items ni le même nombre de grappes (15 contre 7). On
  compare des contrastes à l'intérieur de chaque banc, jamais des niveaux d'un banc à l'autre.
- Un seul modèle, une seule paire de langues. L'allemand n'est pas mesuré ici.
- Une seule formulation de la recette par langue.

## 7. Résultats

Run du 28/11, 18 h 16 – 19 h 57, sans incident. Compatibilité passée, masse ≥ 0,990 sur les
huit bras. Chiffres : `resultats/preconf_langue/rapport.md` et `rapport.json`.

**Géométrie, couche 20.** cos(v_inv FR, v_inv EN) = **0,405** ; m 0,403 ; v_neg 0,367.
Fidélités par moitiés 0,874 (EN) et 0,927 (FR), donc seuil « même » = 0,787. Repère de
reformulation r = 0,697. 0,405 < r → **dépend de la langue**. Chaque vecteur est fidèle dans
sa langue : l'écart n'est pas du bruit d'estimation.

**Fonction** (Δ, IC par grappes) :

| Banc | P | PVen − P | PVfr − P | PVfr − PVen | PVen − PVr1 | PVfr − PVr1 |
|---|---|---|---|---|---|---|
| anglais (120) | 0,749 | +0,010 [−0,002 ; +0,020] | +0,009 [−0,000 ; +0,018] | −0,001 [−0,006 ; +0,005] | +0,023 [+0,014 ; +0,032] | +0,023 [+0,015 ; +0,030] |
| français (112) | 0,675 | +0,019 [−0,007 ; +0,039] | +0,024 [+0,007 ; +0,039] | +0,005 [−0,011 ; +0,018] | +0,046 [+0,023 ; +0,064] | +0,051 [+0,037 ; +0,065] |

Équivalents sur les deux bancs, et banc français informatif (PVfr − P augmente). Les deux
vecteurs sont spécifiques contre la direction aléatoire sur les deux bancs ; la direction
aléatoire fait baisser P (−0,013 en anglais, −0,027 en français).

**Décision selon la règle du §5 : un vecteur par langue**, la condition géométrique n'étant
pas remplie. Appliquée telle quelle.

**Ce que le papier en dira.** Les deux directions sont presque orthogonales (cos 0,40), et
pourtant **interchangeables en fonction** : chacune déplace l'autre langue autant que la
sienne, à 0,005 près. Une seule direction ne décrit donc pas « la » disposition ; plusieurs
directions distinctes du flux portent le même effet. C'est le cas prévu au §1 (« un cosinus
seul peut tromper en grande dimension »).

**Tension déclarée dans le texte du protocole.** Le §1 dit « c'est la fonction qui tranche »,
la règle du §5 exige géométrie ET fonction. La règle écrite du §5 est appliquée. Son coût est
faible : une extraction par langue (~17 min), sans effet sur le fine-tuning, entraîné en
anglais seulement.

## 8. Amendement du 28/11, avant toute mesure

Version initiale : modèle RotorQuant de production, vecteurs anglais du v3 réutilisés, repères
0,907 et 0,641 tirés du v3, bras anglais P et PVr1 repris du v3. Décision de l'utilisateur
du 28/11 : **toute la campagne sur la quantification standard, sans mélange**. Donc : modèle
`qwen36-35b-q5`, trois extractions refaites, repères mesurés dans le run, huit bras mesurés.
Les seuils et la règle de décision sont inchangés dans leur forme.

## 9. Complément du 28/11 : addition des deux vecteurs et part propre à chaque langue

Demandé par l'utilisateur après le §7, **écrit avant de mesurer**. Exploratoire : ne change
ni la décision du §7 ni les règles de la campagne.

### 9.1 Ce que dit déjà la géométrie (sans nouveau calcul de modèle)

- 0,405 n'est pas une orthogonalité : en dimension 2048, deux directions au hasard ont un
  cosinus d'environ ±0,02. Un angle de 66° veut dire que chaque vecteur unitaire a 70 % de
  son énergie ((1 + cos) / 2) dans une direction commune, u_en + u_fr, et 30 % dans une
  direction propre à sa langue, u_en − u_fr (orthogonale à la première).
- Profil par couche (`rapport.json`) : cosinus FR/EN proche de 0 aux couches 0 à 16 (alors que
  chaque langue y est fidèle à 0,7–0,9 par moitiés), qui monte à 0,70–0,74 aux couches 27 à
  31, puis redescend vers 0,35 aux deux dernières couches. La couche 20 est dans la montée.

### 9.2 Bras (même modèle, mêmes bancs, mêmes réglages qu'au §3.2)

Vecteurs construits par `scripts/combiner_langue.py` ; bras P, PVen, PVfr et PVr1 repris du §7
(mêmes fichiers, même révision, passe déterministe).

| Bras | Vecteur | Norme appliquée | Question |
|---|---|---|---|
| PVadd | u_en + u_fr | α × ‖u_en + u_fr‖ = 0,5487 | l'addition littérale des deux vecteurs appliqués chacun à α |
| PVen2 | u_en | 0,5487 | témoin de dose : la même norme, une seule direction |
| PVdiff | u_en − u_fr | α = 0,32738 | la part propre à chaque langue, seule |

Sur les deux bancs : 6 bras, environ 45 min.

### 9.3 Lecture fixée d'avance (IC par grappes, seuil d'équivalence ±0,03 du §5)

- **Addition**, sur chaque banc :
  - PVadd − PVen2 > 0 → additionner les deux directions fait plus qu'augmenter la dose ;
  - IC dans [−0,03 ; +0,03] et verdict « pas d'effet mesurable » → l'addition n'est qu'un
    effet de dose ;
  - < 0 → les deux directions se gênent.
  - Descriptif : PVadd − P comparé à (PVen − P) + (PVfr − P), la somme attendue si les effets
    s'additionnent.
- **Part propre à la langue**, PVdiff − PVr1 sur chaque banc :
  - pas d'effet mesurable sur les deux bancs → la part propre est inerte : l'effet passe par
    la direction commune ;
  - augmente sur le banc anglais et baisse sur le banc français → chaque langue a sa part
    active, qui ne sert que dans sa langue ;
  - autre combinaison → décrite, sans interprétation.
- Règle de masse : un bras de masse moyenne < 0,9 est exclu de la lecture (dose 0,5487 plus
  forte que tout ce qui a été mesuré sur ce modèle).

### 9.4 Limites

- PVadd et PVen2 ont 1,68 fois la norme du §7 : un effet de dose seul peut dominer. C'est le
  rôle du témoin PVen2.
- Une seule couche (20). Le profil par couche suggère que la direction commune pèse plus vers
  les couches 27 à 31 ; ce n'est pas mesuré ici.

### 9.5 Résultats (28/11, 20 h 06 – 20 h 48, sans incident, masse ≥ 0,986 partout)

Chiffres : `resultats/preconf_combinaison/rapport.md`.

| Banc | PVadd − PVen2 | PVadd − P | PVen2 − P | PVdiff − PVr1 | PVdiff − P |
|---|---|---|---|---|---|
| anglais | −0,003 [−0,007 ; +0,001] | +0,009 | +0,012 | +0,011 [+0,004 ; +0,019] | −0,003 [−0,007 ; +0,002] |
| français | +0,008 [−0,003 ; +0,019] | +0,035 | +0,027 | +0,025 [+0,018 ; +0,033] | −0,002 [−0,012 ; +0,008] |

**Verdicts du §9.3.**
- Addition : **effet de dose seulement**, sur les deux bancs. Additionner les deux directions ne
  fait pas plus que pousser le vecteur anglais seul à la même norme.
- Part propre : **autre combinaison** (augmente contre PVr1 sur les deux bancs), décrite sans
  interprétation, comme prévu.

**Description, déclarée comme lue après coup.** PVdiff ne se distingue pas de P sur les deux
bancs, à ±0,01 près. Sa hausse contre PVr1 vient de ce que la direction aléatoire fait
baisser P (−0,013 et −0,027), pas de ce que PVdiff pousse. Le témoin PVr1 était mal choisi pour
cette question : contre lui, toute direction qui ne dégrade rien « augmente ». Le contraste
PVdiff − P, calculé par le même rapport, est compatible avec une part propre inerte ; on ne le
compte pas comme une confirmation, puisque ce n'est pas le critère écrit.

**Dose.** De α à 1,68 α, l'effet du vecteur anglais passe de +0,010 à +0,012 en anglais et de
+0,019 à +0,027 en français : sur l'identité complète, la dose ne rapporte presque plus rien à
cette couche.
