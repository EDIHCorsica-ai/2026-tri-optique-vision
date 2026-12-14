# Fiche modèle — classifieurs de fruits à deux vues et à une vue

Fiche établie selon le modèle « Model Cards for Model Reporting » (Mitchell et al., 2019). **Les modèles décrits ici ne sont pas publiés** : ils ont été entraînés sur les images réelles du bénéficiaire. Ce dépôt contient le code qui les entraîne et les exporte.

## Détails des modèles

| | Deux vues (`c4_B_concat`) | Une vue (`sv_B_extra`) |
|---|---|---|
| Code | [`train_paired.py`](../training/train_paired.py), [`paired_model.py`](../training/paired_model.py) | [`train_single.py`](../training/train_single.py), [`model.py`](../training/model.py) |
| Réseau | MobileNetV3-Small pré-entraîné ImageNet, poids partagés entre les deux vues, fusion par concaténation | MobileNetV3-Small pré-entraîné ImageNet, appliqué à chaque image |
| Entrées | `top`, `bottom` : `[batch, 3, 176, 176]` | `image` : `[batch, 3, 176, 176]` |
| Sortie | `probs` `[batch, 4]`, softmax appliqué | idem |
| Décision | `Conforme` si p₀ ≥ 0,831, sinon la meilleure autre classe | même règle sur la moyenne des deux vues d'un fruit, τ = 0,497 |
| Format | ONNX opset 18, graphe + poids externes (≈ 6,5 Mo) | idem (≈ 6,4 Mo) |

Prétraitement commun : recadrage carré sur l'anneau vert (marge 1,06 × rayon), redimensionnement bilinéaire 176 px, RGB, normalisation ImageNet. Entraînement : 10 époques, Adam (lr 3e-4, weight decay 1e-4), classes pondérées, augmentations (recadrage aléatoire, symétries, rotation ±15°, variation de couleur modérée), graine 42. Configuration complète : [`exemple-deployment.json`](exemple-deployment.json).

Auteur : MIRA (Aflokkat), dans le cadre du programme « Test before invest » (WP3) de l'EDIH Corsica.ai.

## Usage prévu

- Décider en ligne, fruit par fruit, de l'acceptation ou de l'éjection sur une machine de tri optique à deux caméras par canal.
- **Hors périmètre** : une autre machine ou une autre récolte sans réentraînement ; toute décision qui ne tolère pas d'erreur sans contrôle en aval. Le modèle à deux vues exige deux images du même instant.

## Données

Images réelles de la machine, deux récoltes (2025 et 2026) : voir [`datasheet.md`](datasheet.md). Unités de travail : 9 349 fruits vus des deux côtés, plus les opercules vides appariés (4 classes). Le modèle à une vue ajoute à l'entraînement les images de fruits vus d'un seul côté, sans toucher aux jeux de validation et de test.

## Résultats (prototype réel, 2 126 fruits de test, protocole `B_random`, sans augmentation de test)

| | Deux vues | Une vue moyennée |
|---|---|---|
| Précision `Conforme` (IC 95 %) | 0,977 [0,960 ; 0,986] | 0,970 [0,953 ; 0,981] |
| Rappel `Conforme` | 0,848 | 0,914 |
| Rappel à précision ≥ 0,95 | 0,902 | 0,944 |
| Exactitude 4 classes | 0,929 | 0,936 |
| `Vide` : précision et rappel | 1,000 | — |

Les deux modèles ne diffèrent pas significativement sur l'exactitude (McNemar apparié, p = 0,25). L'écart porte sur le classement des probabilités de `Conforme`, qui se traduit en rappel au point de fonctionnement visé. Ces valeurs sont rapportées dans le livrable D3.4 de l'EDIH Corsica.ai.

## Limites

- **Changement de récolte** : entraîné sur 2025 et testé sur 2026 (`A1_test2026`), le modèle à deux vues plafonne à 0,91 de précision `Conforme`. Les résultats ci-dessus ne garantissent rien sur une nouvelle récolte : il faut réentraîner à chaque campagne.
- **Étiquettes de lot** : une session d'acquisition ne contenait qu'une classe. Le modèle peut s'appuyer sur des indices propres à la session, et le protocole `B_random` partage les sessions entre entraînement et test.
- **Appariement estimé** : environ 89 % des paires d'entraînement sont correctes.
- **Deux vues seulement** : un défaut sur la tranche du fruit peut échapper au modèle.
- **Seuil solidaire du prétraitement** : changer la taille, le filtre, la marge, la normalisation ou l'augmentation de test impose de recalibrer τ.

## Considérations éthiques

Aucune donnée personnelle dans les images. Les pseudos des personnes qui ont étiqueté figurent dans les annotations réelles, qui ne sont pas publiées. Le risque principal est économique : laisser passer des fruits non conformes (précision) ou éjecter des fruits conformes (rappel). Le seuil privilégie la pureté du lot accepté.
