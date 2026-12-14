# Intégration du classifieur deux-vues dans l'application de tri

> **Les modèles ne sont pas fournis dans ce dépôt** : ils ont été entraînés sur les images réelles
> du bénéficiaire, qui ne sont pas publiables. Les chemins `training/runs/...` ci-dessous sont ceux
> que les scripts écrivent quand on les relance sur ses propres données.

Modèle : `training/runs/paired/c4_B_concat/model_paired.onnx` (360 ko de graphe, opset 18)
**plus `model_paired.onnx.data` (6,16 Mo de poids) — les deux fichiers sont indissociables.**
ONNX Runtime résout le chemin des poids *relativement au dossier du `.onnx`* : ils doivent
rester côte à côte et garder exactement ces noms, sinon le chargement échoue au démarrage.
Carte de déploiement lisible par la machine : `training/runs/paired/c4_B_concat/deployment.json`

## 1. Ce que le modèle décide, et sur quoi

L'unité de décision est **le couple de frames synchronisées (Haut, Bas)** d'un même canal, pas
l'image. À chaque déclenchement, l'opercule porte un fruit ou il est vide, et le modèle range ce
couple dans une des 4 classes :

| index | classe |
|---|---|
| 0 | `Conforme` |
| 1 | `NON Conforme` |
| 2 | `PIETRA` |
| 3 | `Vide` |

**Contrainte non négociable : les deux images d'une inférence doivent être le même instant réel.**
Le modèle a appris la relation entre deux faces du même fruit ; lui donner deux frames décalées
produit une prédiction sans valeur, sans le moindre signal d'erreur.

## 2. Chaîne de traitement, par couple de frames

```
frames T et B synchronisées (RGB, 720x480 ou 720x576)
  -> 1. détection de l'anneau vert          -> (cx, cy, r)
  -> 2. recadrage carré autour de l'anneau  -> image carrée
  -> 3. redimensionnement bilinéaire        -> 176 x 176
  -> 4. mise à l'échelle                    -> pixels / 255
  -> 5. normalisation ImageNet              -> tenseur CHW float32
  -> 6. inférence ONNX (top, bottom)        -> probs[4], softmax déjà appliqué
  -> 7. règle de décision seuillée          -> classe
```

### 1. Détection de l'anneau vert (ROI)

Un anneau vert est tracé à l'acquisition autour de l'opercule utile. Il sert de repère
géométrique : il neutralise les différences de cadrage et d'échelle entre les 12 caméras.

```
pour chaque pixel (r, g, b) :
    vert = (g > r + 25) et (g > b + 25) et (g > 60)

si nombre_de_pixels_verts < 50 :
    cx, cy = largeur/2, hauteur/2
    rayon  = 0.30 * min(hauteur, largeur)          # repli
sinon :
    cx, cy = moyenne des x, moyenne des y des pixels verts
    rayon  = moyenne des distances euclidiennes des pixels verts à (cx, cy)
```

### 2. Recadrage

Carré `[cx - 1.06r, cy - 1.06r, cx + 1.06r, cy + 1.06r]`, coordonnées arrondies vers l'entier
inférieur. **Le débordement hors image est rempli en noir (0, 0, 0)** — c'est le comportement de
`PIL.Image.crop` utilisé à l'entraînement, et il arrive réellement quand un fruit est en bord
d'opercule.

### 3 à 5. Mise en forme du tenseur

- redimensionnement **bilinéaire** en 176 × 176 ;
- ordre des canaux **RGB** (pas BGR : une inversion coûte des points de précision sans lever
  d'erreur) ;
- disposition **NCHW** ;
- `x = (pixel/255 - moyenne) / écart-type` avec
  `moyenne = [0.485, 0.456, 0.406]`, `écart-type = [0.229, 0.224, 0.225]`.

Vérifié : recadrer puis redimensionner directement en 176 donne le même résultat que la chaîne
d'entraînement (qui passait par une vignette 256 px) — écart de probabilité max 0,047, **0 décision
changée sur 64 fruits**. L'application peut donc redimensionner en une seule passe.

### 6. Inférence

| | nom | forme | type |
|---|---|---|---|
| entrée | `top` | `[batch, 3, 176, 176]` | float32 |
| entrée | `bottom` | `[batch, 3, 176, 176]` | float32 |
| sortie | `probs` | `[batch, 4]` | float32, **softmax déjà appliqué** |

L'axe `batch` est dynamique. Grouper les 6 canaux d'un cycle en un seul appel.

### 7. Règle de décision

```
si probs[0] >= 0.831  ->  Conforme
sinon                 ->  argmax(probs[1..3])   # NON Conforme, PIETRA ou Vide
```

Ce n'est **pas** un `argmax` sur les 4 classes. Le seuil est le paramètre qui achète la pureté du
lot conforme : le baisser augmente le rendement et dégrade la pureté, le monter fait l'inverse.

Mesuré sur les 2 126 couples de test (`probs_notta.npz`, écrit par `train_paired.py` et `reeval_notta.py`) :

| τ | précision Conforme | IC 95 % | rappel | fruits envoyés en conforme |
|---|---|---|---|---|
| 0,50 | 0,931 | [0,909 ; 0,948] | 0,953 | 655 |
| 0,70 | 0,949 | [0,929 ; 0,964] | 0,905 | 610 |
| 0,80 | 0,963 | [0,944 ; 0,976] | 0,856 | 569 |
| **0,831** | **0,977** | **[0,960 ; 0,986]** | **0,848** | 556 |
| 0,90 | 0,985 | [0,970 ; 0,992] | 0,803 | 522 |
| 0,95 | 0,992 | [0,979 ; 0,997] | 0,744 | 480 |

0,831 est le plus petit seuil dont la *borne basse* de l'intervalle de confiance dépasse encore
0,95 avec une marge nette. Si l'objectif est la précision ponctuelle et non garantie, 0,70 suffit
et rend 5,7 points de rendement.

## 3. Performances attendues

Mesurées sur 2 126 couples de test, seuil 0,831, **sans augmentation de test** :

- exactitude 4 classes : **0,929**
- Conforme : précision **0,977** [0,960 ; 0,986], rappel 0,848
- Vide : précision et rappel **1,000** (725 unités) — la détection d'opercule vide est un cas résolu
- précision Conforme par canal : 1,000 / 0,957 / 0,981 / 1,000 / 0,965 / 0,964 (canaux 1 à 6)

Latence ONNX Runtime CPU : **17 ms pour 6 fruits** (12 images), soit ~2,8 ms par fruit sur un
Apple M-series. À re-mesurer sur le matériel de tri, mais l'ordre de grandeur laisse une marge
confortable.

## 4. Cas limites à traiter côté application

| Situation | Conduite à tenir |
|---|---|
| Anneau vert non détecté (< 50 px verts) | le repli géométrique s'applique, mais **journaliser** : un anneau invisible signale un problème d'éclairage ou d'objectif |
| Recadrage débordant de l'image | remplir en noir, ne pas décaler la fenêtre — le modèle a vu ce cas à l'entraînement |
| Une caméra en panne | le modèle **exige deux vues** ; router le fruit vers le rebut et lever une alarme, ne pas dupliquer la vue disponible |
| Désynchronisation T/B suspectée | arrêter le tri : une paire décalée produit une prédiction plausible mais fausse |
| `probs[0]` juste sous le seuil | rien de particulier — c'est le fonctionnement voulu, ces fruits partent au rebut |

## 5. Ce qu'il ne faut pas modifier sans recalibrer

Le seuil 0,831 est solidaire de la chaîne exacte décrite ci-dessus. Toute modification de la liste
suivante invalide le seuil et impose de le recalibrer sur un lot annoté :

- taille d'entrée, filtre de redimensionnement, marge de recadrage (1,06) ;
- constantes de normalisation, ordre des canaux ;
- ajout ou retrait de l'augmentation de test (avec TTA 4 symétries : τ = 0,772, P = 0,968,
  R = 0,891) ;
- tout ré-entraînement, même « équivalent ».

## 6. Dérive et ré-entraînement

Le chiffre de 0,977 est mesuré sur un découpage où les campagnes d'acquisition 2025 et 2026 sont
toutes deux représentées à l'entraînement. **Sur une campagne jamais vue (entraînement 2025, test
2026), le même dispositif plafonne à 0,91 de précision Conforme, et la cible de 0,95 devient
inatteignable à tout seuil.**

Conséquences pour l'exploitation :

1. prévoir un **ré-entraînement à chaque campagne** avec un lot annoté de la récolte en cours ;
2. journaliser en continu la **distribution de `probs[0]`** et le taux de fruits classés Conforme
   par canal : un décalage de cette distribution est le signal d'alerte le plus précoce, bien avant
   qu'une baisse de qualité soit visible en sortie ;
3. un simple ré-étalonnage du seuil ne suffit pas à rattraper un changement de campagne — c'est
   mesuré, pas supposé.

## 7. Régénérer le modèle

```bash
python training/build_pairs.py                                    # table 3 classes + découpages
python training/build_pairs4.py                                   # table 4 classes (avec Vide)
python training/train_paired.py --name c4_B_concat --protocol B_random \
    --splits-csv splits_paires4.csv --n-classes 4 \
    --fusion concat --epochs 10 --image-size 176 --batch-size 64
python training/export_paired_onnx.py c4_B_concat --tau 0.831
```

L'export produit **deux** fichiers (`model_paired.onnx` + `model_paired.onnx.data`) : les copier
ensemble. Il refuse d'écrire un fichier qui ne reproduit pas le modèle PyTorch à 1e-4 près, ou dont
la sortie ne dépend pas de la vue du dessous. Ces deux garde-fous ne sont pas décoratifs : un export
en opset 17 a déjà produit silencieusement un graphe faux (écart de 0,13 sur les probabilités).
