# Outil de labelisation

Petite application Streamlit pour relire les images et renseigner `labels_principal.csv`
(le fichier de labels utilisé pour entraîner le classifieur).

Les images ne sont pas fournies dans ce dépôt : placer ses propres images dans `images/`, à la
racine, nommées `annee_label_Cam_{T|B}_{numCamera}_{numEchantillon}.jpg` (le motif exact, avec
l'éventuel numéro de lot, est `FILENAME_PATTERN` dans `chataigne_matching.py`).

## Installation

```
uv sync   # à la racine du dépôt
```

## Initialiser / mettre à jour le fichier de labels

À lancer une fois pour créer `labels_principal.csv`, et à relancer
si de nouvelles images sont ajoutées dans `images/` (n'écrase jamais les
lignes déjà labelisées) :

```
python labeling_tool/build_labels_csv.py
```

## Lancer l'outil

```
streamlit run labeling_tool/app.py
```

## Utilisation

1. Renseigne ton nom/pseudo dans la barre latérale (enregistré dans la colonne
   `labeled_by`).
2. Filtre par **année**, **catégorie** (déduite du nom de fichier), **position
   caméra** (T/B) et **numéro de caméra** pour travailler par paquets.
3. Pour chaque image :
   - coche les cases **Plusieurs châtaignes** / **Morceau / débris** /
     **Qualité mixte** si applicable,
   - clique sur le label principal (**Conforme**, **NON Conforme**, **PIETRA**,
     **Vide**) si le label pré-rempli (déduit du nom de fichier) doit être
     corrigé, ou sur **Suivant — confirmer le label affiché** si le label
     pré-rempli est correct.
4. Dans les deux cas, la ligne est immédiatement sauvegardée dans
   `labels_principal.csv` (`reviewed=True`, `labeled_by=ton pseudo`) et
   l'image suivante s'affiche.

Décocher "Afficher seulement les images non revues" permet de revenir en
arrière et de corriger une image déjà labelisée.

## Schéma de `labels_principal.csv`

| Colonne | Description |
|---|---|
| `filename` | nom du fichier image |
| `year`, `cam_position`, `cam_num`, `sample_num` | déduits du nom de fichier |
| `label_filename` | label déduit du nom de fichier (référence, jamais modifié) |
| `label_principal` | **cible d'entraînement** : `Conforme` / `NON Conforme` / `PIETRA` / `Vide` |
| `multiple` | plusieurs châtaignes visibles sur l'image |
| `chunk` | présence d'un morceau / débris (pas une châtaigne entière) |
| `mixed_quality` | mélange de qualités sur la même image (ex: 1 conforme + 1 piétra) |
| `reviewed` | l'image a été relue/validée par quelqu'un de l'équipe |
| `labeled_by` | pseudo de la personne ayant validé la ligne |

## Correspondance Haut / Bas des châtaignes

`matching_app.py` est un second outil Streamlit, indépendant de la labelisation
ci-dessus. Il apparie chaque châtaigne vue par la caméra du dessus (T) avec la
même châtaigne vue par la caméra du dessous (B), canal par canal.

```
python labeling_tool/extract_features.py     # une seule fois, ~5 min
streamlit run labeling_tool/matching_app.py
```

### Le problème

Les châtaignes arrivent par une goulotte, passent sur une opercule
transparente, et les caméras T et B les voient **au même instant réel**. Mais
les vidéos T et B ont été lancées/arrêtées de façon asynchrone, puis des
images en ont été extraites via un indicateur visuel cyclique — un seuil
parfois insuffisant a fait que **certaines châtaignes n'ont jamais été
extraites**, côté T comme côté B, indépendamment.

Le piège : **un saut d'extraction est invisible dans `sample_num`**. La
numérotation reste dense (0, 1, 2, …) et se décale silencieusement. Aucune
arithmétique de décalage ne peut donc le rattraper.

### Ce qui a été mesuré

| Signal | Utilisable pour apparier ? |
|---|---|
| `label_principal` | **Non** — chaque run ne contient qu'une seule classe non-Vide (`2025_PIETRA` → que du PIETRA…). Le label est donc binaire Vide/non-Vide. |
| `chunk` / `multiple` | **Non** — +2,8 % au-dessus du hasard seulement. Vérifié visuellement : ces tags dépendent de l'angle de vue et du cadrage. Gardés comme **validation indépendante**. |
| **Surface de la châtaigne** | **Oui** — +10 % au-dessus du hasard (jusqu'à +21 % sur certains canaux). Une grosse châtaigne est grosse des deux côtés. |
| Position, couleur | Non — dégradent le résultat (les caméras voient des faces opposées). |

### L'algorithme

Alignement de séquences **Needleman-Wunsch** à extrémités libres (les
extrémités libres absorbent le démarrage asynchrone des vidéos ; les gaps
internes représentent les sauts d'extraction), scoré sur :
- Vide / non-Vide,
- la similarité de **taille** (z-score par caméra, pour neutraliser les
  différences d'éclairage entre T et B).

### L'indice de confiance

La colonne `confidence` n'est pas un score arbitraire : elle est calibrée en
comparant la distribution réelle des écarts de taille à celle obtenue par
**appariement aléatoire** (permutation à l'intérieur de chaque canal).

| | écart médian |
|---|---|
| Paires alignées | 0,46 σ |
| Appariement aléatoire | 0,94 σ |

Le mélange des deux distributions donne : dispersion d'une vraie paire
σ = 0,71, dispersion aléatoire σ = 1,41 (soit exactement √2, la valeur
théorique attendue — le modèle est cohérent), et une proportion de paires
correctes estimée à **~89 %**.

`confidence` est la probabilité a posteriori qu'une paire soit correcte,
sachant son écart de taille. Elle plafonne à 0,94 : même une paire de tailles
identiques reste incertaine tant que ~11 % de l'alignement global peut être
erroné. C'est une **estimation de population** (quelle proportion des paires
ayant cet écart est correcte), pas une certitude sur une paire donnée.

Les paires sous 0,90 sont marquées `low_confidence` plutôt que présentées
comme sûres.

### `match.csv` — la liste des paires sûres

```
python -c "import sys; sys.path.insert(0,'labeling_tool'); import chataigne_matching as cm; print(cm.export_match_csv())"
```

ou le bouton **« 💾 Écrire match.csv »** du mode *Aligner* (avec seuil ajustable).

Fichier minimal à la racine du dépôt, **une paire par ligne, deux colonnes** :

```
top_filename,bottom_filename
2025_Conforme_1_Cam_T_1_100.jpg,2025_Conforme_1_Cam_B_1_113.jpg
2025_Conforme_1_Cam_T_1_101.jpg,2025_Conforme_1_Cam_B_1_114.jpg
```

Contient **toutes les châtaignes effectivement appariées des deux côtés** —
soit **9 379 paires** (70,4 % des 13 314 châtaignes). Seules les `missing_pair`
sont exclues, faute de contrepartie.

Le seuil d'export est à 0 par défaut : une revue visuelle a montré que les
paires sous 0,90 de confiance restent majoritairement correctes, et les
exclure coûtait plus (2 385 paires perdues) que ça ne protégeait — seules 84
paires (0,9 %) dépassent 2,5 σ d'écart. La colonne `confidence` reste
disponible dans `chataignes_matching.csv` pour filtrer plus finement, et le
seuil est ajustable dans l'interface.

Les tags `chunk`/`multiple` n'entrent pas dans ce filtre : ils dépendent de
l'angle de vue et n'indiquent pas qu'une paire est fausse.

### Descripteurs de taille

```
python labeling_tool/extract_features.py [--force]
```

Détecte l'anneau vert (ROI) de chaque image, segmente les pixels clairs à
l'intérieur, et met la surface en cache dans `chataignes_features.csv`
(~5 min pour tout le dataset, incrémental ensuite).

### Modes de l'application

- **Aligner** — relance l'alignement sur tout le dataset et affiche le résumé
  par run/canal (châtaignes, appariées, `low_confidence`, `missing_pair`).
- **Vérifier** — parcourt les châtaignes signalées (filtrables : douteuses par
  la taille, sans contrepartie, tags incohérents) ; permet de corriger le
  label (écrit dans `labels_principal.csv`) ou de choisir manuellement le bon
  partenaire sur l'autre caméra.
- **Galerie** — grille paginée des paires Top/Bottom, filtrable par run,
  canal et statut. Badges : ✅ sûre, ⚠️ douteuse (taille), 🚩 sans
  contrepartie, 🏷️ tags incohérents.

### Schéma de `chataignes_matching.csv`

Une **ligne par image** (Top et Bottom séparément) :

| Colonne | Description |
|---|---|
| `filename` | nom du fichier image |
| `year`, `run_id`, `cam_num`, `cam_position`, `sample_num` | déduits du nom de fichier |
| `label` | label qualité (`label_principal` de `labels_principal.csv`) |
| `chunk`, `multiple` | tags secondaires de cette image |
| `area` | surface occupée par la châtaigne (descripteur d'alignement) |
| `linked_filename`, `linked_sample_num`, `linked_label` | l'image liée sur l'**autre** caméra |
| `label_mismatch` | `True` si les labels des deux images diffèrent |
| `secondary_mismatch` | `True` si `chunk`/`multiple` diffèrent — **validation indépendante**, pas un critère d'alignement |
| `size_delta` | écart de taille entre les deux images, en écarts-types |
| `confidence` | **probabilité estimée que la paire soit correcte** (voir ci-dessous) |
| `low_confidence` | `True` si `confidence` < 0,90 — paire à revoir |
| `chataigne_id` | identifiant partagé par les deux lignes d'une même châtaigne |
| `missing_pair` | `True` si aucune contrepartie (saut d'extraction, ou début/fin de vidéo) |

### Auditer l'alignement

```
python labeling_tool/audit_matching.py
```

Affiche par run/canal le taux d'appariement, les `missing_pair`, les
`low_confidence`, et surtout le **lift de validation** : l'accord des tags
secondaires comparé au niveau attendu par hasard. Ces tags n'entrant jamais
dans le score, un lift positif signifie que l'alignement capte un vrai signal.

## Travailler à plusieurs

Pour limiter les conflits git sur `labels_principal.csv`, chaque personne peut
se réserver une tranche (ex : une année + une caméra) via les filtres, puis
committer/pousser son travail régulièrement :

```
git add labels_principal.csv
git commit -m "Labelisation: caméra 3, 2025"
git push
```
