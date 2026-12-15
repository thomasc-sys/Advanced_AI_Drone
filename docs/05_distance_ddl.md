# Étape 5 (partie de Thomas) — Estimer la distance du drone à partir du son

Notebook : `notebooks/05_distance_ddl.ipynb`. Code : `src/distance/` (`split.py`, `train.py`,
`evaluate.py`). Tests : `tests/test_distance.py`. Données : sortie de `01_donnees_ddl.ipynb`.

## La question

À partir de 0,5 s de son capté par un micro, peut-on dire **à quelle distance** est le drone ?
C'est utile pour un capteur passif : savoir qu'un drone est là ne suffit pas, il faut savoir
s'il est à 20 m ou à 200 m.

## Intuition

Plus un drone s'éloigne, plus son son s'affaiblit, mais surtout plus il **se fond dans le bruit
de fond** : les raies régulières des hélices (harmoniques) s'estompent, les aigus disparaissent
plus vite que les graves (l'air les absorbe davantage). Le spectre d'un drone lointain n'a donc
pas la même **forme** que celui d'un drone proche. C'est cette forme que le CNN doit apprendre.

Le **volume** seul est trompeur : il dépend aussi du vent, du site et du réglage du micro. Dans
DDL, le DJI Mini 2 est même plus fort à 125 m qu'à 25 m (voir `01_donnees_ddl.ipynb`).

## Méthode

```text
manifests/ddl_test_windows.csv (11 610 fenêtres, 36 vols, distance de chaque fenêtre)
  -> découpage PAR VOL : 24 train / 6 validation / 6 test (stratifié par distance)
  -> chaque fenêtre ramenée à -30 dBFS (volume neutralisé)
  -> log-mel 64 bandes (code de Louis), normalisé avec les statistiques du train
  -> CNN de Louis, 4 blocs conv, dernière couche : 1 sortie = distance / 100 m
  -> perte L1 (erreur absolue), arrêt anticipé sur l'erreur de validation
  -> évaluation : erreur moyenne en mètres, par tranche de 25 m, contre deux références
```

## Les choix, et pourquoi

| Choix | Pourquoi |
|---|---|
| Distance en mètres (régression), pas en tranches | plus précis ; on peut toujours en déduire des tranches |
| Découpage par vol | dans un vol, le bruit de fond est le même : un vol des deux côtés ferait « reconnaître le vol » |
| Stratification par distance (paquets de 6 vols voisins) | sinon la validation pourrait n'avoir que des vols proches |
| Volume ramené à -30 dBFS | le volume suit le vent et le site plus que la distance dans DDL |
| Perte L1 | c'est directement l'erreur en mètres, et elle est peu sensible aux fenêtres aberrantes |
| Cible divisée par 100 m | des valeurs autour de 1 sont plus faciles à apprendre que des centaines |
| Réutiliser le CNN de Louis | même représentation que la détection : comparaison cohérente, moins de code |

## Les deux références

Une erreur de « 30 m » ne veut rien dire seule. On la compare à :
- **moyenne du train** : toujours répondre la distance moyenne ; c'est l'erreur « sans rien savoir » ;
- **niveau sonore** : une droite apprise sur le train entre le volume de la fenêtre et la distance.

Si le CNN ne bat pas nettement la seconde, il n'a rien appris de plus que le volume.

## Vérifié avant de vous donner le notebook

Sur de faux vols synthétiques (harmoniques qui s'effacent dans le bruit avec la distance,
volume tiré au hasard par vol), le CNN atteint 14 m d'erreur moyenne en validation, contre
53 m pour la référence « niveau sonore » et 60 m pour la moyenne. Le pipeline apprend donc bien
la forme du spectre et pas le volume. Les vrais chiffres viendront de Colab.

## Itérations

### v1 — `05_distance_ddl.ipynb` (résultats conservés dans le notebook)

Validation : 6 vols, 2 102 fenêtres, entraînement en 2 min (28 époques).

| Méthode | Erreur moyenne | Erreur médiane | R² |
|---|---|---|---|
| **CNN** | **24,3 m** | **14,0 m** | **0,68** |
| Moyenne du train | 38,2 m | 18,7 m | ≈ 0 |
| Volume (droite) | 40,8 m | 18,7 m | < 0 |

- Le CNN bat nettement les deux références ; la référence « volume » fait moins bien que la
  moyenne : dans DDL, le volume ne renseigne pas sur la distance (choix de le neutraliser validé).
- Entre 25 et 100 m : 9 à 24 m d'erreur.
- **Problème identifié** : le vol le plus lointain (310321-T014, ~248 m) est tombé en
  validation, alors que l'entraînement s'arrêtait à 199 m. Erreur de 79 m sur ce vol, toujours
  sous-estimée : le réseau ne sait pas **extrapoler** hors de la plage apprise. Sans ce vol,
  l'erreur moyenne serait d'environ 16 m.

### v2 — `05b_distance_ddl_v2.ipynb`

Un seul changement : le vol qui descend le plus près et celui qui va le plus loin restent
toujours en entraînement (`distance.keep_extreme_sessions_in_train`). Validation et test sont
tirés parmi les 34 autres vols. Décision prise sur la validation ; le test n'a pas été utilisé.

Comme les vols de validation changent entre v1 et v2, le notebook compare aussi l'erreur
**vol par vol**, sur les vols présents dans les deux validations.

Résultats v2 (Colab) :

| | Erreur moyenne | Erreur médiane | R² |
|---|---|---|---|
| Validation (6 vols) | 14,3 m | 11,3 m | 0,86 |
| **Test (6 vols, évalué une fois)** | **18,4 m** | **13,7 m** | **0,58** |
| Test, référence « moyenne » | 39,4 m | 30,6 m | < 0 |
| Test, référence « volume » | 39,7 m | 31,9 m | < 0 |

- Sur les 2 vols communs aux validations v1 et v2, pas de gain (11,4 m puis 14,9 m) : la v2
  corrige la **mesure** (plus d'extrapolation impossible), pas l'apprentissage du son.
- Sur le test, l'erreur grandit avec la distance (13 m vers 25–75 m, 26 m à 150 m) et le
  modèle ramène ses réponses vers le milieu : +35 m sous 25 m, -20 m à 150 m.
- **Le test v2 est le résultat officiel** : il a été mesuré avant toute autre décision.

### v3 — `05c_distance_ddl_v3.ipynb`

Deux changements, décidés sur la validation v2 :
1. **cible logarithmique** (`distance.target_transform: log`) : le réseau apprend
   log(1 + distance) ; la perte L1 devient une erreur relative. But : réduire le « retour vers
   le milieu » aux extrêmes. Réentraînement nécessaire.
2. **lissage temporel** (`smooth_predictions`) : médiane des N dernières prédictions du même vol,
   fenêtres consécutives seulement, sans regarder le futur (comme en temps réel). N est choisi
   sur la validation parmi `distance.smoothing_candidates` (au plus 3 s de retard).

Même découpage que la v2 : **mêmes vols de validation**, donc comparaison directe. Le notebook
sépare l'effet du log et celui du lissage (v2 / v3, brut / lissé). Le test ayant déjà servi
pour la v2, un éventuel test v3 doit être présenté comme **réutilisé**.

Résultats v3 (validation, mêmes 6 vols que la v2) :

| Variante | Erreur moyenne | Erreur médiane | R² |
|---|---|---|---|
| v2 brut | 14,3 m | 11,3 m | 0,86 |
| **v2 + lissage (N = 6, 3 s)** | **11,8 m** | **9,8 m** | **0,92** |
| v3 (log) brut | 16,9 m | 11,7 m | 0,78 |
| v3 (log) + lissage (3 s) | 13,3 m | 9,7 m | 0,88 |

- **Logarithme rejeté** : meilleur aux extrêmes visés (< 25 m : 10,5 m contre 16,4 m ; vers
  100 m : 12,7 m contre 20,5 m) mais nettement moins bon vers 175 m (30,7 m contre 20,9 m) ;
  en erreur relative, une grosse erreur lointaine coûte peu. Validation instable (17 à 28 m).
- **Lissage retenu** : environ -2,5 m sur les deux versions ; l'erreur baisse encore à 3 s
  (limite choisie pour garder un retard acceptable).
- **Version retenue : modèle v2 + lissage.** La section test du notebook 05c applique ce
  lissage aux prédictions de test v2 déjà enregistrées (aucun modèle relancé) ; le test est
  alors regardé une seconde fois, ce qu'il faut écrire dans le rapport.

Test, modèle v2 + lissage (N = 6 choisi sur la validation ; test regardé une 2e fois) :

| | Erreur moyenne | Erreur médiane | R² |
|---|---|---|---|
| v2 brut (officiel) | 18,4 m | 13,7 m | 0,58 |
| **v2 + lissage 3 s** | **15,8 m** | **12,5 m** | **0,69** |

Gain du lissage sur le test (-2,5 m) identique à celui de la validation : il n'a pas été
« ajusté » aux vols de validation.

## Règle du test

Le test (6 vols) n'est évalué **qu'une fois**, à la fin (`EVALUER_TEST = True`). Tous les
réglages se font sur la validation. Sinon, on choisit sans le vouloir les réglages qui
réussissent sur ces 6 vols-là, et l'erreur annoncée est trop optimiste.

## Limites (à écrire dans le rapport)

- **36 vols** seulement, deux modèles de drone, un seul site d'enregistrement : le modèle n'a
  pas été testé sur un autre lieu, un autre micro ou un autre drone.
- Peu de fenêtres au-delà de 125 m (et aucune pour le Mini 2 au-delà de 150 m) : l'erreur y
  sera moins fiable.
- Les vols de validation et de test sont peu nombreux (6 chacun) : l'erreur varie selon les
  vols tirés. On peut le dire dans le rapport en changeant la graine (`seed`) une fois.

## Pistes si le temps le permet

- **Ablation du volume** : relancer avec `distance.normalize_level: false` et comparer. Si
  l'erreur baisse beaucoup, le volume porte de l'information dans DDL, mais elle ne
  généraliserait pas à un autre site.
- **Erreur relative** : prédire le logarithme de la distance (une erreur de 10 m n'a pas le même
  sens à 20 m et à 200 m).

## Questions probables du jury

**Pourquoi ne pas mélanger toutes les fenêtres et tirer 20 % au hasard ?**
Des fenêtres voisines d'un même vol sont presque identiques (même distance, même bruit) : le
modèle aurait vu la réponse pendant l'entraînement, et l'erreur annoncée serait fausse.

**Pourquoi enlever le volume, alors qu'un drone lointain est moins fort ?**
Parce que dans les données, le volume dépend surtout des conditions du vol : il est même plus
fort à 125 m qu'à 25 m pour le Mini 2. Un modèle qui s'appuie sur le volume échouerait dès
que le vent ou le micro change. On le vérifie avec la référence « niveau sonore ».

**Le CNN aurait-il pu tricher autrement ?**
Il pourrait reconnaître un vol par son bruit de fond ; c'est pour cela que les vols de validation
et de test ne sont jamais vus à l'entraînement.
