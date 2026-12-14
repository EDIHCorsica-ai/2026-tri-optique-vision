# Fiche de données

Fiche établie selon le modèle « Datasheets for Datasets » (Gebru et al., 2021). Elle couvre le jeu réel qui a servi à entraîner les modèles, **non publié**, et les données synthétiques des tests.

## 1. Données synthétiques des tests (générées à l'exécution)

| Données | Généré par | Contenu |
|---|---|---|
| Séquences de caméra | [`tests/conftest.py`](../tests/conftest.py) | Suites d'opercules vides ou portant un fruit de taille aléatoire ; chaque caméra en perd quelques-uns, sans trou dans la numérotation |
| Table d'appariement | [`tests/conftest.py`](../tests/conftest.py) | Deux récoltes × trois classes × trois canaux, une classe par session comme dans le jeu réel, alignées par l'algorithme du dépôt |
| Images d'opercule | [`tests/test_images_and_model.py`](../tests/test_images_and_model.py) | 720 × 480 px, fond sombre, anneau vert de 3 px, disque clair figurant le fruit |

Rien n'est stocké : tout est recréé de façon déterministe (graines fixes). Ces données vérifient le code ; elles ne disent rien de la qualité de classification.

## 2. Jeu d'entraînement réel (non publié)

### Motivation

Entraîner et évaluer un classifieur de qualité pour la machine de tri du bénéficiaire.

### Collecte

Vidéos enregistrées sur la machine, à 25 images par seconde, en 720 × 480 ou 720 × 576 pixels. Chaque canal est filmé par une caméra du dessus (éclairage direct, fond sombre) et une caméra du dessous (rétro-éclairage, fond clair). Pour chaque session, l'opérateur a versé un lot homogène d'une seule classe. Sept sessions sur deux récoltes (2025 et 2026). Les images ont été extraites des vidéos à l'aide d'un repère visuel placé sur le tambour.

### Étiquetage

Avec [`labeling_tool/app.py`](../labeling_tool/app.py), une équipe d'étudiants et d'enseignants a relu toutes les images entre juin et août 2026. L'étiquette initiale vient du nom du fichier (classe du lot). Les 596 premières images vides ont été repérées automatiquement, puis relues. La relecture n'a changé qu'un type d'étiquette : 12 726 images sont passées à `Vide`. Aucune image n'a changé de classe de qualité.

### Composition

| Récolte | Conforme | NON Conforme | PIETRA | Vide | Total |
|---|---|---|---|---|---|
| 2025 | 7 606 | 3 594 | 2 596 | 6 470 | 20 266 |
| 2026 | 3 230 | 2 065 | 3 437 | 6 256 | 14 988 |
| **Total** | 10 836 | 5 659 | 6 033 | 12 726 | **35 254 images** |

- 13 179 fruits identifiés, dont **9 349 vus des deux côtés et appariés** (4 271 Conformes, 2 545 NON Conformes, 2 533 PIETRA).
- Étiquettes secondaires, exclues de l'entraînement : débris (4 992 images) et plusieurs fruits visibles (1 205 images).

### Appariement Haut/Bas

Reconstruit par [`chataigne_matching.py`](../labeling_tool/chataigne_matching.py) : alignement Needleman-Wunsch à extrémités libres, sur la présence d'un fruit et sa surface normalisée par caméra. Écart de taille médian de 0,46 σ pour les paires alignées, contre 0,94 σ au hasard, soit environ 89 % de paires correctes.

### Points de vigilance

- **Étiquettes de lot** : connaître la session suffit à deviner la classe (coefficient d'incertitude U = 1,000, contre 0,019 pour la récolte et 0,001 pour la caméra).
- **Raccourci de taille d'image** : les images en 720 × 576 n'existent que dans les sessions Conformes de 2025. Le recadrage sur l'anneau vert le supprime.
- **Fruits manquants non aléatoires** : les fruits vus d'un seul côté sont en moyenne un peu plus gros (effet de l'extraction, absent en production).
- Variétés et conditions de récolte non enregistrées.

### Données personnelles

Les images ne montrent que des fruits. Les annotations contiennent les pseudos des personnes qui ont étiqueté : elles ne sont pas publiées.

### Diffusion

Non diffusé. Les images appartiennent au bénéficiaire. Ni elles, ni les tables qui en sont tirées, ni les modèles ne sont publiés dans ce dépôt.
