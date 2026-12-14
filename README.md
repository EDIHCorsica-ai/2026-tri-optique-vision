# 02 — Tri optique de fruits par vision et IA : étiquetage et entraînement

| | |
|---|---|
| **Prototype d'origine** | Remise en service d'une machine de tri optique de châtaignes sèches, pour un groupement de producteurs corses |
| **Secteur** | Agroalimentaire — filière fruits |
| **Prestataire** | Aflokkat-MIRA |
| **Période** | 2025-03 – 2026-10 |
| **Licence** | [EUPL-1.2](LICENSE) |

Outils et scripts qui ont produit le classifieur de la machine de tri, depuis les images extraites des vidéos jusqu'au modèle ONNX livré à l'application :

étiquetage des images → mesure de la surface des fruits → appariement des vues Haut et Bas d'un même fruit → table par fruit et découpages figés → entraînement (deux vues ou une vue) → choix du seuil de décision → export ONNX vérifié → fichier de référence pour le portage.

Ce dépôt est le code public d'un prototype réalisé par MIRA dans le cadre du programme « Test before invest » (WP3) de l'EDIH Corsica.ai. L'application embarquée qui exécute le modèle est publiée à part : [`2026-tri-optique-vision-application`](https://github.com/EDIHCorsica-ai/2026-tri-optique-vision-application). Ce dépôt ne contient ni images, ni annotations, ni modèles entraînés.

## Problème

La machine de tri du bénéficiaire filme chaque fruit par deux caméras par canal : une au-dessus, une au-dessous. Pour entraîner un classifieur de qualité à quatre classes (`Conforme`, `NON Conforme`, `PIETRA`, `Vide`), il fallait :

- relire et étiqueter plusieurs dizaines de milliers d'images extraites des vidéos ;
- retrouver quelle image du dessus et quelle image du dessous montrent le même fruit. Les deux vidéos avaient été lancées séparément, et certains fruits manquent d'un côté sans que la numérotation le montre ;
- atteindre une cible de **95 % de précision sur la classe Conforme** (la pureté du lot accepté), en mesurant honnêtement ce qui se passe sur une récolte jamais vue.

## Données de démonstration

Aucune donnée réelle n'est publiée, et le dépôt ne fournit pas de jeu de démonstration à entraîner. Les tests ([`tests/`](tests)) fabriquent à l'exécution des données synthétiques :

- des séquences de caméra avec sauts d'extraction, pour l'appariement ;
- des tables d'appariement complètes sur deux récoltes, pour les découpages ;
- des images d'opercule (anneau vert, fruit clair), pour le recadrage et la mesure de surface.

Pour utiliser la chaîne, il faut ses propres images dans `images/`, nommées `annee_label_Cam_{T|B}_{numCamera}_{numEchantillon}.jpg`. Le jeu de données réel est décrit, sans être publié, dans la fiche de données [`docs/datasheet.md`](docs/datasheet.md) (modèle « Datasheets for Datasets »).

## Méthode et architecture

```
images/  (vues Haut et Bas extraites des vidéos)
  │ labeling_tool/build_labels_csv.py      labels_principal.csv  (label déduit du nom de fichier)
  │ labeling_tool/app.py                   relecture et étiquetage (Streamlit)
  │ labeling_tool/extract_features.py      chataignes_features.csv  (surface du fruit dans l'anneau vert)
  │ labeling_tool/matching_app.py          chataignes_matching.csv  (appariement Haut/Bas, Needleman-Wunsch)
  ▼
training/build_pairs.py                    chataignes_paires.csv, splits_paires.csv  (3 classes)
training/build_pairs4.py                   splits_paires4.csv  (4 classes : ajoute les opercules vides)
  ▼
training/train_paired.py                   modèle à deux vues (MobileNetV3-Small partagé, fusion par concaténation)
training/train_single.py                   variante à une vue, décision moyennée sur les deux faces
training/reeval_notta.py                   seuil recalculé sans augmentation de test, comme en production
  ▼
training/export_paired_onnx.py             ONNX + deployment.json, avec garde-fous de parité
training/export_single_onnx.py
training/make_golden.py                    images de référence + golden.json pour vérifier le portage Rust
training/per_channel_report.py, report_single.py   performances par canal caméra
```

Points de méthode :

- **L'unité de travail est le fruit, pas l'image.** Les deux vues d'un fruit tombent toujours dans le même sous-ensemble, et les tests vérifient qu'aucune image n'apparaît dans deux sous-ensembles.
- **Deux protocoles figés avant tout entraînement.** `B_random` (70/15/15, groupé par fruit) est celui du modèle déployé, mais il partage les sessions d'acquisition entre entraînement et test : c'est une borne optimiste. `A1_test2026` teste sur toute la récolte 2026 après un entraînement sur 2025.
- **La décision est seuillée.** Un fruit est `Conforme` si p(Conforme) ≥ τ, sinon il prend la meilleure autre classe. τ est le plus petit seuil dont la borne basse de l'intervalle de Wilson dépasse la précision cible sur la validation.
- **L'export ONNX se vérifie lui-même.** Il refuse un graphe qui ne reproduit pas PyTorch à 1e-4 près, ou dont la sortie ne dépend pas de la vue du dessous.

Contrat des modèles exportés, prétraitement et règles de décision : [`docs/deploiement-deux-vues.md`](docs/deploiement-deux-vues.md) et [`docs/deploiement-une-vue.md`](docs/deploiement-une-vue.md). Détails de l'outil d'étiquetage et de l'appariement : [`labeling_tool/README.md`](labeling_tool/README.md).

## Résultats obtenus sur le prototype réel

Valeurs mesurées sur le prototype et rapportées dans le livrable D3.4. Elles ne peuvent pas être reproduites avec ce dépôt, qui ne contient ni les images ni les annotations.

| 2 126 fruits de test, protocole `B_random` | Deux vues (τ = 0,831) | Une vue, moyennée par fruit (τ = 0,497) |
|---|---|---|
| Précision `Conforme` (IC 95 %) | 0,977 [0,960 ; 0,986] | 0,970 [0,953 ; 0,981] |
| Rappel `Conforme` | 0,848 | 0,914 |
| Exactitude 4 classes | 0,929 | 0,936 |
| Latence CPU par cycle de 6 fruits | 17 ms | 13 ms |

- **Appariement Haut/Bas :** 9 349 fruits vus des deux côtés sur 13 179, avec environ 89 % de paires correctes (estimation calibrée).
- **Récolte jamais vue :** avec le protocole `A1_test2026`, la précision `Conforme` plafonne à 0,91, et la cible de 0,95 n'est atteinte à aucun seuil. Le modèle doit être réentraîné à chaque récolte.

## Ce que ce dépôt ne contient pas

- Les 35 254 images, les vidéos, et les tables qui en sont tirées (étiquettes, surfaces, appariements, découpages).
- Les modèles entraînés, leurs probabilités, leurs journaux et les images de référence `golden/`.
- Le script d'extraction des images depuis les vidéos, le notebook d'analyse du jeu de données, la recherche en grille et la file d'expériences préparées pour un article scientifique en cours.
- Aucun identifiant ni configuration d'accès au stockage des données.

## Installation et exécution

Prérequis : [uv](https://docs.astral.sh/uv/) (installe Python 3.12). Aucune clé d'API, aucun service externe : les poids ImageNet de torchvision sont téléchargés au premier entraînement.

```bash
uv sync
uv run pytest                     # tests sur données synthétiques
```

Avec ses propres images dans `images/` :

```bash
uv run python labeling_tool/build_labels_csv.py
uv run streamlit run labeling_tool/app.py
uv run python labeling_tool/extract_features.py
uv run streamlit run labeling_tool/matching_app.py     # mode « Aligner »
uv run python training/build_pairs.py
uv run python training/build_pairs4.py
uv run python training/train_paired.py --name c4_B_concat --protocol B_random \
    --splits-csv splits_paires4.csv --n-classes 4 --fusion concat --epochs 10 --image-size 176 --batch-size 64
uv run python training/reeval_notta.py c4_B_concat
uv run python training/export_paired_onnx.py c4_B_concat --tau 0.831
uv run python training/make_golden.py c4_B_concat --tau 0.831 -n 8
```

Les sorties vont dans `training/runs/`, qui n'est pas versionné.

## Fiche modèle

[`docs/model-card.md`](docs/model-card.md) (modèle « Model Cards ») : modèles à deux vues et à une vue, données, résultats, limites.

## Enseignements et suites possibles

- **Les étiquettes décrivent un lot, pas un fruit.** Chaque session d'acquisition ne contenait qu'une classe : connaître la session suffit à deviner la classe. Un modèle peut donc apprendre la session (éclairage, réglages) au lieu du fruit. Il faut l'annoncer avec chaque résultat, et le corriger par un réétiquetage fruit par fruit, par un expert, d'un sous-échantillon.
- **Tester sur une récolte jamais vue.** Le découpage aléatoire surestime la performance ; seul le protocole inter-récolte dit ce qui se passera à la récolte suivante.
- **La variante à une vue est plus simple et plus robuste.** À précision égale, elle récupère plus de bons fruits, et elle n'exige pas que les deux images soient du même instant.
- **Réutilisation :** l'appariement par alignement de séquences sert à toute paire de caméras filmées sans synchronisation. La sélection de seuil par borne de Wilson s'applique à tout tri sous contrainte de pureté.

## Financement

Ce dépôt fait partie du [canon de code public de l'EDIH Corsica.ai](https://github.com/EDIHCorsica-ai/canon) (livrable D3.5).

This project has received funding from the European Union's Digital Europe Programme under grant agreement No. 101083367. It is also co-financed by the European Union through the European Regional Development Fund (ERDF) and the Collectivité de Corse.

*Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union. Neither the European Union nor the granting authority can be held responsible for them.*

## Citer ce dépôt

Voir [`CITATION.cff`](CITATION.cff) — DOI Zenodo : [à ajouter à la version 1.0].

---

## English summary

Labeling, top/bottom view matching and training code behind the fruit classifier of a six-channel optical sorting machine. It covers a Streamlit labeling tool, fruit-size extraction, Needleman-Wunsch alignment of unsynchronized top and bottom camera sequences, fruit-level frozen splits (random and cross-harvest), training of a two-view MobileNetV3-Small classifier and of a single-view variant, threshold selection under a Conforme precision constraint (Wilson lower bound), and self-checking ONNX export with golden fixtures for the Rust port. It is the public code of a prototype built by MIRA for the EDIH Corsica.ai "Test before invest" programme (WP3).

No images, annotations or trained weights are included; tests run on synthetic data generated at test time. The original two-view model reached a Conforme precision of 0.977 [0.960; 0.986] at a recall of 0.848 on 2,126 test fruits, but only 0.91 on an unseen harvest. Run `uv sync` then `uv run pytest`. The documentation is in French. Licensed under EUPL-1.2.
