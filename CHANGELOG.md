# Journal des versions

## [1.0.0] — 2026-12-14

Première version publique, issue du dépôt de travail des données et de l'entraînement.

### Contenu

- `labeling_tool/` : étiquetage (Streamlit), surface des fruits, appariement Haut/Bas par Needleman-Wunsch et son audit.
- `training/` : tables par fruit et découpages figés, entraînement à deux vues et à une vue, recalcul du seuil sans augmentation de test, exports ONNX vérifiés, fichiers de référence pour le portage, rapports par canal.
- `docs/` : contrats de déploiement des deux modèles, fiche modèle, fiche de données.

### Modifications par rapport au dépôt de travail, pour la publication

- Retrait des images (suivies par DVC), de la configuration DVC, de toutes les tables d'annotation et d'appariement, des exécutions d'entraînement (modèles, probabilités, journaux, images de référence) et du rapport d'inventaire.
- Retrait du notebook d'analyse, de la recherche en grille (`grid_paired.py`, `report_paired.py`), de la file d'expériences de l'article (`run_article_queue.py`) et de l'ancienne chaîne image par image (`train.py`, `evaluate.py`, `export_onnx.py`, `make_splits.py`, `common.py`, `dataset.py`, fichiers `config*.yaml`).
- Nouveau `training/build_pairs.py` : reprend du notebook la table par fruit et les découpages. Seuls les protocoles `B_random` et `A1_test2026` sont conservés ; `build_pairs4.py` réutilise ses fonctions.
- `train_paired.py` : options `--splits-csv` et `--n-classes`, nécessaires pour reproduire le modèle à 4 classes.
- Nouveaux tests sur données synthétiques (`tests/`), environnement `uv` (`pyproject.toml`, `uv.lock`), CI.
- Imports inutilisés retirés ; nom du bénéficiaire retiré.
- Historique Git repris à zéro : l'historique du dépôt de travail contient les données réelles et des identifiants d'accès au stockage.
