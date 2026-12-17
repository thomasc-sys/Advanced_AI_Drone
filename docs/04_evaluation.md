# Étape 4 — Évaluation finale : règle harmonique et CNN sur le test DDL

Notebook : `notebooks/04_evaluation.ipynb`. Code : `src/evaluation/` (`metrics.py`, `plots.py`,
`evaluate.py`). Paramètres : section `evaluation` de `configs/default.yaml`.
Tests : `tests/test_evaluation.py`.

## La question

Sur la validation DADS, le CNN bat nettement la règle (F1 0,973 contre 0,858). Mais cette
validation est probablement optimiste pour le CNN : DADS ne dit pas de quel enregistrement vient
chaque son, donc des extraits d'un même enregistrement peuvent être à la fois en entraînement et
en validation. **Le test DDL (vols réels de l'Université de Surrey, jamais vus) tranche** : quelle
méthode trouve le plus de drones, et jusqu'à quelle distance ?

## Flux

```text
réglages figés sur la validation
  models/baseline_reglage.json (τ, seuil)      models/cnn_best.pt (poids, seuil)
            │                                          │
manifests/ddl_test_windows.csv + prepared/ddl/*.npy (11 610 fenêtres, 36 vols)
            │                                          │
  score_baseline (5 calculs + agrégation)     predict_manifest (log-mel + CNN)
            │                                          │
results/baseline_test_scores.csv           results/cnn_test_scores.csv   ← écrits UNE fois
            └──────────────┬───────────────────────────┘
        metrics.py : rappel global, par modèle de drone, par tranche de 25 m (Wilson 95 %)
        plots.py   : rappel/distance, ROC (validation), distribution des scores
        → results/evaluation_metriques.json + 3 figures PNG
```

## Ce qui est mesuré, et où

| Mesure | Validation DADS | Test DDL |
|---|---|---|
| Rappel (part des drones trouvés) | oui | **oui : global, par modèle, par distance** |
| Précision, F1, fausses alarmes (taux et par heure), ROC-AUC | oui | non : DDL ne contient **que des drones** |
| Temps de calcul par fenêtre | — | oui, sur 1 000 fenêtres DDL, CPU, une fenêtre à la fois |

Sur DDL, `binary_metrics` renvoie NaN pour la précision, la F1, les fausses alarmes et l'AUC :
sans non-drones, la précision vaudrait mécaniquement 100 %, ce qui serait trompeur.

## Choix

- **Mêmes fonctions pour les deux méthodes** : `binary_metrics`, `recall_by_distance`, chaque
  méthode avec **son** seuil, choisi sur la validation par la même règle (F1 maximale).
- **Seuils relus, jamais recalculés** : τ et le seuil de la règle viennent de
  `baseline_reglage.json`, le seuil du CNN de son checkpoint.
- **Test calculé une seule fois** : `score_test_once` écrit les scores du test ; s'ils existent
  déjà, ils sont relus sans recalcul. Relancer le notebook ne change donc rien.
- **Intervalle de Wilson à 95 %** sur chaque rappel : il reste dans [0, 1] et reste correct pour
  les tranches de distance qui ont peu de fenêtres.
- **Distribution des scores** : elle montre si les drones DDL ressemblent aux drones ou aux
  non-drones de la validation. Utile pour expliquer un éventuel effondrement du rappel
  (changement de domaine : les drones DADS sont environ 40 dB plus forts que ceux de DDL).
- **Temps de calcul fenêtre par fenêtre, sur CPU** : la situation d'un capteur bas coût, sans
  carte graphique ni regroupement en lots.

## Pas fait ici (et pourquoi)

- **Robustesse au SNR et matrice de confusion par source de bruit** (prévues au cahier des
  charges) : elles demandent des sons de bruit de test. DDL n'en contient pas, et IDMT-TRAFFIC
  est désactivé (`datasets.idmt.enabled: false`).
- **Grad-CAM sur le CNN** (bonus) : non fait.

## Pièges évités

- **Régler sur le test** : aucun seuil n'est choisi ici ; le test n'est lu qu'une fois.
- **Fenêtres différentes entre méthodes** : le notebook vérifie que les deux tables de scores
  (validation et test) ont exactement les mêmes identifiants, dans le même ordre.
- **Précision à 100 % sur DDL** : évitée, elle vaut NaN (voir plus haut).

## Questions probables du jury

**Pourquoi ne pas mesurer les fausses alarmes sur DDL ?**
DDL ne contient aucun son sans drone. Les fausses alarmes se mesurent sur la validation DADS ;
c'est une limite du protocole, signalée dans le rapport.

**Pourquoi un seuil différent pour chaque méthode ?**
Les scores n'ont pas la même échelle (P(drone) pour le CNN, somme pondérée pour la règle). Ce qui
est commun, c'est la **règle** de choix : le seuil qui maximise la F1 sur la validation.

**Le test a-t-il servi à choisir quelque chose ?**
Non. Les scores du test sont écrits une fois ; le notebook refuse de les recalculer.
