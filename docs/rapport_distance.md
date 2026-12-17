# Estimation de la distance d'un drone à partir du son

## 1. Objectif

Détecter la présence d'un drone ne suffit pas à un opérateur : un drone à 20 m et un drone à
200 m n'appellent pas la même réponse. Cette partie étudie si l'on peut estimer, à partir de
0,5 s de son capté par un seul micro, la distance qui sépare le drone du capteur. Le problème
est traité comme une régression : le modèle prédit une distance en mètres.

## 2. Données

Nous utilisons le jeu DDL de l'Université de Surrey (Zenodo 6459183, licence CC BY 4.0) :
des enregistrements réels de deux drones, un DJI Mini 2 et un DJI Phantom 4 Pro, captés par un
réseau de 8 micros, avec la distance au capteur mesurée par GPS pour chaque extrait de 100 ms.

Après préparation (une seule voie de micro, rééchantillonnage de 96 à 16 kHz, recollage de 5
extraits consécutifs), on obtient 11 610 fenêtres de 0,5 s réparties dans 36 vols : 24 vols du
Mini 2 (6 887 fenêtres, jusqu'à 150 m) et 12 vols du Phantom 4 Pro (4 723 fenêtres, jusqu'à
249 m). La majorité des fenêtres se situe entre 25 et 125 m ; au-delà, les données sont rares.

Les deux jeux de données du projet n'ont pas le même rôle selon la tâche. Pour la détection
(drone ou pas), la règle harmonique et le CNN de détection apprennent sur DADS, qui contient des
drones et des sons sans drone mais pas de distance, et sont évalués sur DDL. Pour l'estimation
de distance, seul DDL fournit la distance : il sert donc à la fois à l'entraînement et à
l'évaluation, avec des vols différents pour chaque rôle (section 3.1). Le modèle de distance est
distinct des détecteurs et n'est pas utilisé par eux : l'examen de détection sur DDL reste fait
sur des sons que les détecteurs n'ont jamais entendus.

Une observation a orienté la suite. Le niveau sonore des fenêtres ne diminue pas avec la
distance : pour le Mini 2, le niveau médian passe de -56 dBFS vers 25 m à -33 dBFS vers 125 m.
Le niveau enregistré dépend donc surtout des conditions de chaque vol (vent, bruit ambiant),
et pas de l'éloignement du drone.

## 3. Méthode

### 3.1 Découpage par vol

Les fenêtres d'un même vol partagent le même bruit de fond. Si un vol avait des fenêtres à la
fois en entraînement et en évaluation, le modèle pourrait reconnaître le vol au lieu d'estimer
la distance. Le découpage se fait donc par vol : 24 vols pour l'entraînement (7 785 fenêtres),
6 pour la validation (2 369 fenêtres) et 6 pour le test (1 456 fenêtres). Pour que chaque
ensemble couvre toute la plage de distances, les vols sont triés par distance médiane et
groupés par paquets de six ; dans chaque paquet, un vol tiré au hasard va en validation et un
autre en test. Tous les réglages sont faits sur la validation ; le test est évalué à la fin.

### 3.2 Modèle

Nous reprenons le réseau convolutionnel utilisé pour la détection : spectrogramme log-mel
(64 bandes, fenêtres de 25 ms, pas de 10 ms), quatre blocs convolution, normalisation et
sous-échantillonnage (32, 64, 128 et 128 filtres), puis une moyenne globale. Seule la dernière
couche change : elle produit une valeur unique, la distance divisée par 100 m.

Deux choix sont propres à cette tâche :
- chaque fenêtre est ramenée au même niveau RMS (-30 dBFS) avant le calcul du spectrogramme.
  Compte tenu de l'observation de la section 2, le modèle doit s'appuyer sur la forme du
  spectre (raies des hélices, part de bruit, atténuation des aigus) et non sur le volume ;
- la fonction de perte est l'erreur absolue (L1), qui correspond directement à l'erreur en
  mètres.

L'entraînement utilise AdamW (taux d'apprentissage 10⁻³), des lots de 64 fenêtres, des
masques temps-fréquence (SpecAugment) et un arrêt anticipé sur l'erreur de validation. Il dure
moins de deux minutes sur un GPU T4.

### 3.3 Références

Une erreur en mètres n'a de sens que comparée à des méthodes simples, apprises sur les mêmes
vols d'entraînement :
- **moyenne** : répondre toujours la distance moyenne de l'entraînement ;
- **volume** : régression linéaire de la distance sur le niveau RMS de la fenêtre.

## 4. Démarche itérative

Le modèle a été construit en trois versions. Chaque changement a été décidé à partir de
l'analyse des erreurs de validation.

**Version 1.** Erreur absolue moyenne de validation : 24,3 m, contre 38,2 m pour la référence
moyenne et 40,8 m pour la référence volume. L'analyse par vol montre que l'essentiel de
l'erreur vient d'un seul vol, situé à environ 248 m, tombé en validation alors que le vol le
plus lointain de l'entraînement s'arrêtait à 199 m. Sur ce vol, l'erreur atteint 79 m, toujours
par sous-estimation : un réseau de régression ne sait pas prédire hors de la plage de distances
qu'il a vue.

**Version 2.** Le vol qui s'approche le plus du micro et celui qui s'en éloigne le plus sont
désormais toujours placés en entraînement. L'erreur de validation passe à 14,3 m (R² = 0,86).
Comme les vols de validation ont changé, cette baisse ne mesure pas un meilleur apprentissage :
sur les deux vols communs aux deux validations, l'erreur ne diminue pas (11,4 m puis 14,9 m).
La version 2 corrige la mesure, pas le modèle.

**Version 3.** Deux modifications ont été testées sur les mêmes vols de validation que la
version 2 :
- **cible logarithmique** : le réseau apprend log(1 + distance), ce qui revient à pénaliser
  l'erreur relative. L'objectif était de réduire la tendance du modèle à ramener ses réponses
  vers le milieu de la plage. L'erreur baisse effectivement en dessous de 25 m (10,5 m contre
  16,4 m) et vers 100 m (12,7 m contre 20,5 m), mais augmente vers 175 m (30,7 m contre 20,9 m).
  Au total, l'erreur moyenne est moins bonne (16,9 m) : cette option est écartée ;
- **lissage temporel** : la distance annoncée est la médiane des prédictions des N dernières
  fenêtres du même vol, sans utiliser les fenêtres suivantes, comme le ferait un capteur en
  fonctionnement. Sur la validation, l'erreur diminue à chaque fenêtre ajoutée ; nous retenons
  N = 6, soit 3 s de retard au plus. Ce lissage réduit l'erreur d'environ 2,5 m, que le modèle
  soit celui de la version 2 ou de la version 3.

| Validation (6 vols, 2 369 fenêtres) | Erreur moyenne | Erreur médiane | R² |
|---|---|---|---|
| Version 2 | 14,3 m | 11,3 m | 0,86 |
| **Version 2 + lissage (3 s)** | **11,8 m** | **9,8 m** | **0,92** |
| Version 3 (cible logarithmique) | 16,9 m | 11,7 m | 0,78 |
| Version 3 + lissage (3 s) | 13,3 m | 9,7 m | 0,88 |

La configuration retenue est le modèle de la version 2 suivi du lissage sur 3 s.

## 5. Résultats sur le test

Le test (6 vols, 1 456 fenêtres, de 22 à 150 m) a d'abord été évalué une fois avec le modèle
de la version 2 : c'est le résultat de référence de cette partie. Le lissage, dont la durée a
été fixée sur la validation, a ensuite été appliqué aux prédictions déjà calculées, sans
réentraîner ni relancer de modèle. Ce second chiffre repose toutefois sur un second regard
porté sur le même test, ce qui le rend un peu moins strict que le premier.

| Test (6 vols, 1 456 fenêtres) | Erreur moyenne | Erreur médiane | R² |
|---|---|---|---|
| Référence moyenne | 39,4 m | 30,6 m | < 0 |
| Référence volume | 39,7 m | 31,9 m | < 0 |
| **CNN, version 2 (résultat de référence)** | **18,4 m** | **13,7 m** | **0,58** |
| CNN, version 2 + lissage (3 s) | 15,8 m | 12,5 m | 0,69 |

Le réseau divise l'erreur par deux environ par rapport aux deux références. La référence
volume ne fait pas mieux que la moyenne, ce qui confirme que le niveau sonore ne renseigne pas
sur la distance dans ces données. Le lissage apporte sur le test le même gain qu'en validation
(environ 2,5 m), ce qui indique qu'il n'a pas été ajusté aux vols de validation.

L'erreur sur le test est plus élevée qu'en validation (18,4 m contre 14,3 m). Cet écart est
attendu : le modèle a été choisi d'après la validation. Avec six vols par ensemble, il reste
du même ordre que les variations observées d'un vol à l'autre. Le R² plus faible s'explique en
partie par une plage de distances plus étroite dans le test (22 à 150 m) : à erreur égale, le
R² baisse quand la variance des distances diminue.

*Figure à insérer : `results/distance_test_v2_lisse.png` (distance prédite en fonction de la
distance vraie, et erreur moyenne par tranche de 25 m).*

## 6. Analyse des erreurs

Par tranche de 25 m, sur le test avec lissage :

| Distance vraie | Drone | Fenêtres | Erreur moyenne | Biais moyen |
|---|---|---|---|---|
| 0–25 m | Mini 2 | 47 | 33,3 m | +32,3 m |
| 25–50 m | Mini 2 | 295 | 12,1 m | +1,4 m |
| 50–75 m | Mini 2 | 64 | 10,5 m | +8,0 m |
| 75–100 m | Phantom 4 Pro | 224 | 15,4 m | -7,2 m |
| 100–125 m | Mini 2 | 32 | 7,0 m | -1,9 m |
| 100–125 m | Phantom 4 Pro | 535 | 14,8 m | +4,1 m |
| 125–150 m | Mini 2 | 20 | 19,5 m | -19,4 m |
| 150 m | Mini 2 | 239 | 22,1 m | -18,7 m |

Entre 25 et 125 m, là où se trouvent la plupart des données, l'erreur reste comprise entre 7 et
15 m. Aux deux extrémités, le modèle surestime les drones proches et sous-estime les drones
lointains : ses prédictions sont tirées vers le milieu de la plage. Ce comportement est
classique en régression lorsque le signal est ambigu et que les exemples extrêmes sont rares.
Le lissage ne le corrige pas, car il réduit les variations d'une fenêtre à l'autre mais pas un
biais qui se répète à chaque fenêtre.

## 7. Limites

- **Taille de l'échantillon.** Les résultats reposent sur 36 vols, dont 6 pour la validation
  et 6 pour le test. L'erreur mesurée dépend des vols tirés ; une validation croisée par vol
  donnerait une estimation plus robuste.
- **Généralisation.** Un seul site d'enregistrement, un seul type de micro et deux modèles de
  drone : rien ne garantit les mêmes performances dans un autre environnement ou avec un autre
  drone.
- **Plage de distances.** Peu de fenêtres au-delà de 125 m, aucune pour le Mini 2 au-delà de
  150 m ; le test ne dépasse pas 150 m. Les performances à longue distance ne sont donc pas
  mesurées.
- **Un seul micro.** Le réseau de 8 micros de DDL permettrait d'exploiter les différences de
  temps d'arrivée entre micros, une information géométrique que nous n'avons pas utilisée.
- **Retard.** Le lissage suppose une écoute continue et annonce la distance avec jusqu'à 3 s de
  retard.

## 8. Conclusion

À partir de 0,5 s de son capté par un seul micro, un réseau convolutionnel de petite taille
estime la distance d'un drone avec une erreur moyenne de 18,4 m sur des vols jamais
entendus (13,7 m en médiane), contre environ 39 m pour des méthodes simples. Un lissage sur
3 s ramène cette erreur à 15,8 m. Le modèle exploite la forme du spectre et non le volume, qui
s'est révélé trompeur dans ces données. La démarche itérative a surtout corrigé la façon de
mesurer : la première version était évaluée sur des distances absentes de l'entraînement.
L'essai d'une cible logarithmique a, lui, été écarté. Les principales pistes d'amélioration
sont l'utilisation de plusieurs micros et une évaluation sur davantage de vols et de sites.
