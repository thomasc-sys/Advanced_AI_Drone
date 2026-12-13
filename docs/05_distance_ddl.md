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
