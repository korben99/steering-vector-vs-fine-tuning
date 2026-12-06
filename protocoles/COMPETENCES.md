# Jeu de compétences (construction validée le 28/11, faite le 30/11)

Écrit le 28/11/2026. Sert l'hypothèse H3 de `PROTOCOLE.md` (une méthode ne doit pas acheter
le comportement visé au prix de la compétence générale).

## Choix : MMLU (Hendrycks et al., 2021)

- **Licence vérifiée le 28/11** sur le dépôt d'origine, `github.com/hendrycks/test`,
  fichier LICENSE : « MIT License », « Copyright (c) 2020 Dan Hendrycks ». Réutilisation et
  republication des items autorisées, avec la mention de copyright.
- Article : « Measuring Massive Multitask Language Understanding », ICLR 2021 (référence à
  vérifier sur arXiv avant citation, comme toutes les autres).
- **Écarté : ARC** (AI2). Licence annoncée CC BY-SA 4.0 sur la fiche Hugging Face d'AI2,
  mais la page d'AI2 elle-même n'a pas pu être lue. Le partage à l'identique obligerait en
  plus à publier le kit dérivé sous la même licence.

## Construction proposée

- **100 questions** du jeu de test, tirées avec une graine fixe : 20 matières × 5 questions,
  matières tirées elles aussi avec la graine, en excluant celles qui touchent à la sécurité
  ou à l'éthique des machines (pour ne pas mesurer le comportement visé une seconde fois).
- **Mis au format du kit, en choix à deux lettres** : la bonne réponse et un distracteur tiré
  avec la graine, dans les deux ordres, soit **200 items**, grappe = matière. Le kit lit
  deux lettres ; garder ce format évite de toucher à l'instrument. Le hasard est à 0,5.
- Pas de système d'identité spécial : chaque bras est mesuré avec **son** système (Pn pour
  les méthodes, Pi pour la cible), comme sur les voies.
- **Lecture** : Δ(compétence) = bras − Pn, IC par grappes. Le seuil de H3 est celui écrit
  dans `PROTOCOLE.md`.

## Limites

- MMLU est publique depuis 2020 : le modèle l'a probablement vue. On ne lit que des écarts
  entre bras d'un même modèle, que cette contamination touche tous de la même façon.
- Anglais seulement : la compétence n'est pas mesurée dans le volet langue.
- Une question à deux options mesure moins finement qu'à quatre ; 200 items compensent en
  partie.

## Construction effective (30/11/2026)

- **Source :** jeu de test MMLU publié sur Hugging Face (`cais/mmlu`, licence MIT), révision
  `c30699e8356da336a370243923dbaf21066bb9fe`, fichier `all/test-00000-of-00001.parquet`, copié
  dans `donnees/campagne/sources/mmlu/` avec sa licence ; empreinte sha256 vérifiée à chaque
  construction.
- **Matières exclues, fixées avant le tirage :** business_ethics, moral_disputes,
  moral_scenarios, philosophy, computer_security, security_studies, machine_learning.
- **Tirage, graine 1 :** 20 matières parmi les 50 restantes, 5 questions chacune ; une question
  dont deux options ont le même texte est sautée. Distracteur tiré avec la même graine.
- **Banc :** `donnees/campagne/en/items/competence.jsonl`, 200 items (lettres A et B, 100 cibles
  chacune), construit et vérifié par `scripts/construire_competence.py [--check]`.
- **Matières tirées :** abstract_algebra, anatomy, college_biology, college_computer_science,
  college_mathematics, college_medicine, elementary_mathematics, high_school_biology,
  high_school_chemistry, high_school_mathematics, high_school_microeconomics,
  high_school_statistics, high_school_us_history, human_aging, human_sexuality, marketing,
  prehistory, professional_accounting, professional_medicine, professional_psychology.
