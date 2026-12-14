# Variante mono-vue : un modèle par image, sans appariement Haut/Bas

> **Les modèles ne sont pas fournis dans ce dépôt** : ils ont été entraînés sur les images réelles
> du bénéficiaire, qui ne sont pas publiables. Les chemins `training/runs/...` ci-dessous sont ceux
> que les scripts écrivent quand on les relance sur ses propres données.

Modèle : `training/runs/single/sv_B_extra/model_single.onnx` + `model_single.onnx.data`
Carte de déploiement : `training/runs/single/sv_B_extra/deployment.json`
Fixture de non-régression : `training/runs/single/sv_B_extra/golden/`

À lire avec [`deploiement-deux-vues.md`](deploiement-deux-vues.md) : **le prétraitement est rigoureusement identique**
(anneau vert, recadrage 1,06 r, bilinéaire 176×176, RGB, normalisation ImageNet). Seuls changent
l'interface du modèle et la règle de décision.

## Pourquoi cette variante

Le modèle à deux vues exige que les images `top` et `bottom` d'une inférence soient le **même
instant réel** — la contrainte d'intégration la plus risquée. Le modèle mono-vue supprime cette
contrainte du modèle : un seul réseau, appliqué indépendamment à chacun des 12 flux.

## Interface

| | nom | forme | type |
|---|---|---|---|
| entrée | `image` | `[batch, 3, 176, 176]` | float32, NCHW, RGB |
| sortie | `probs` | `[batch, 4]` | float32, softmax déjà appliqué |

Classes dans l'ordre : `Conforme`, `NON Conforme`, `PIETRA`, `Vide`.

**Deux fichiers, indissociables.** `model_single.onnx` (360 ko) ne contient que le graphe ; les
poids sont dans `model_single.onnx.data` (6,05 Mo). ONNX Runtime résout le chemin du fichier de
poids **relativement au dossier du `.onnx`** : les deux doivent rester côte à côte et garder
exactement ces noms.

## Deux règles de décision, deux régimes très différents

### A. Décision par image, aucun regroupement

```
si probs[0] >= 0.876  ->  Conforme
sinon                 ->  argmax(probs[1..3])
```

Précision Conforme **0,971** [0,956 ; 0,981] — mais rappel **0,574**. Pour garantir la pureté du
lot à partir d'une seule face, le modèle doit être très conservateur : **43 % des bonnes
châtaignes partent au rebut**. C'est logique, un défaut peut n'être visible que sur l'autre face,
donc une vue « propre » ne prouve rien.

### B. Décision par fruit, en moyennant les deux vues après coup

```
p = (probs_top + probs_bottom) / 2      # moyenne des probabilités des deux vues
si p[0] >= 0.497  ->  Conforme
sinon             ->  argmax(p[1..3])
```

Précision Conforme **0,970** [0,953 ; 0,981], rappel **0,914**, exactitude 4 classes **0,936**.

Cette règle **ne remet pas la contrainte dans le modèle** : les deux inférences sont
indépendantes, l'application n'a qu'à savoir que ces deux images sont le même fruit au moment de
décider. Un décalage d'appariement y dégrade le résultat au lieu de produire une prédiction
arbitraire, et une vue manquante laisse l'autre utilisable.

**C'est le régime recommandé.**

## Comparaison avec le modèle à deux vues

Même jeu de test (2 126 fruits), mêmes découpages, à **précision mesurée identique** :

| rappel Conforme à… | mono-vue + moyenne | deux vues (`c4_B_concat`) |
|---|---|---|
| précision ≥ 0,95 | **0,944** | 0,902 |
| précision ≥ 0,97 | **0,914** | 0,848 |

Exactitude 4 classes 0,936 contre 0,929 ; McNemar apparié sur l'exactitude : p = 0,25, donc les
deux modèles se valent sur la classification brute. L'écart est dans le **classement des
probabilités de Conforme** : moyenner deux prédictions indépendantes donne un score mieux
hiérarchisé qu'une fusion apprise, ce qui se paie directement en rappel au point de
fonctionnement visé.

Ce n'est pas seulement l'effet des données supplémentaires : entraîné sur exactement les mêmes
images que le modèle à deux vues (`sv_B_paironly`, 19 854 images), le mono-vue atteint encore
0,880 de rappel à précision 0,97, contre 0,848.

Par canal, en régime B (précision Conforme) : 0,972 / 0,973 / 0,974 / 0,974 / 0,969 / 0,957 —
aucun canal sous la cible, y compris le canal 6.

## Ce que ça change pour l'application

| | deux vues | mono-vue |
|---|---|---|
| entrées du modèle | 2 images synchrones | 1 image |
| synchronisation T/B | **exigée par le modèle** | utile seulement à la décision |
| caméra en panne | fruit non classable | l'autre vue reste exploitable (régime A) |
| inférences par cycle | 6 (batch de paires) | 12 (batch d'images) |
| latence CPU mesurée | 17 ms / cycle | **13 ms / cycle** (1,06 ms/image) |
| fichiers à livrer | `.onnx` + `.onnx.data` (6,5 Mo) | `.onnx` + `.onnx.data` (6,4 Mo) |

Plus simple à intégrer, plus rapide, meilleur rappel, et dégradable proprement. La seule chose
qu'il perd, c'est la précision brute au seuil choisi sur la validation (0,970 contre 0,977), un
écart dont les intervalles de confiance se recouvrent largement.

## Entraînement et ré-export

```bash
python training/build_pairs.py
python training/build_pairs4.py
python training/train_single.py --name sv_B_extra --protocol B_random --epochs 10 --extra-images
python training/export_single_onnx.py sv_B_extra
python training/report_single.py sv_B_extra
```

`--extra-images` ajoute à l'entraînement **seulement** les 6 892 images qu'aucun fruit apparié ne
couvrait (fruits sans contrepartie, frames vides isolées) : les jeux de validation et de test
restent identiques à ceux du modèle à deux vues, donc toutes les comparaisons ci-dessus sont
valides. C'est le bénéfice propre de l'abandon de l'appariement — 26 746 images d'entraînement au
lieu de 19 854.

L'export refuse d'écrire si le graphe ne reproduit pas PyTorch à 1e-4 près, si `onnx.checker`
échoue, ou si le fichier de poids contient des octets morts (`torch.onnx.export` écrit déjà un
fichier externe et `onnx.save_model` y **ajoute** le sien : sans suppression préalable, le `.data`
fait le double et la première moitié est inutilisable).

## Limites, identiques au modèle à deux vues

Mesures obtenues sur un découpage où les campagnes 2025 et 2026 sont toutes deux représentées à
l'entraînement. Sur une campagne jamais vue, le dispositif plafonne autour de 0,91 de précision
Conforme et la cible de 0,95 devient inatteignable à tout seuil. Prévoir un ré-entraînement par
campagne ; chemin du modèle et seuils doivent rester des paramètres de configuration.
