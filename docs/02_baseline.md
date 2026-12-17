# Étape 2 — Baseline harmonique (règle écrite à la main)

Notebook : `notebooks/02_baseline.ipynb`. Code : `src/features/stft.py`, `src/models/baseline.py`.
Paramètres : section `baseline` de `configs/default.yaml`. Tests : `tests/test_baseline.py`.

## La méthode en une phrase

Pour chaque fenêtre de 0,5 s, on cherche un **peigne de raies harmoniques** (f0, 2·f0, 3·f0…)
qui dépasse du bruit de fond, avec 5 calculs écrits à la main et une somme pondérée. Il n'y a
pas d'apprentissage : seuls deux seuils sont réglés sur la validation.

## Intuition

Les hélices frappent l'air à un rythme régulier, comme une corde de guitare qui vibre : on
entend une note principale (la **fondamentale f0**, environ 80 à 400 Hz pour un petit drone) et
des notes cachées exactement 2, 3, 4… fois plus aiguës (les **harmoniques**). Si l'on trie le
son par hauteur (le **spectre**), le bruit du vent ou de la ville forme un « tas » sans forme,
alors que le drone dessine des pics bien droits et régulièrement espacés : les dents d'un
peigne posé sur le tas. La règle cherche ce peigne.

Plus le drone est loin, plus le peigne s'enfonce dans le tas : le son perd environ 6 dB à chaque
doublement de distance. Au-delà d'une certaine distance, les dents ne dépassent plus et la
règle ne voit plus le drone. C'est ce que mesurera la courbe rappel/distance.

## Flux des données

```text
manifests/dads_windows.csv (split == "val") + prepared/dads/val.npy   ← mêmes fenêtres que le CNN
  -> NpyWindowStore : fenêtre int16 -> float32 [-1, 1], 8 000 échantillons
  -> 1. spectre : fenêtre de Hann + FFT sur 0,5 s, en dB (résolution 2 Hz)
  -> 2. plancher de bruit : médiane glissante sur ±80 Hz le long des fréquences
  -> 3. émergence = spectre − plancher (dB)
  -> 4. somme harmonique S(f0), f0 de 80 à 400 Hz par pas de 1 Hz, 8 dents, tolérance ±4 Hz
        -> f0 retenue = argmax S(f0)
  -> 5. pour cette f0 : émergence et décalage de chaque dent, contraste du pic de S(f0)
  -> agrégation (pour un τ donné) : 4 indicateurs entre 0 et 1, poids 0,4 / 0,3 / 0,2 / 0,1
  -> réglage de τ et du seuil : F1 maximale sur la validation (même règle que le CNN)
  -> results/baseline_validation_scores.csv  (id, score, label, distance, source + explications)
     models/baseline_reglage.json            (τ, seuil : relus tels quels à l'étape 4)
```

## Les 5 calculs, et pourquoi

| # | Calcul | Pourquoi ainsi |
|---|---|---|
| 1 | **Spectre** : fenêtre de Hann + FFT sur les 8 000 échantillons, en dB | Le peigne n'est visible que dans le spectre. La fenêtre de Hann évite de fausses raies dues aux bords coupés. Les dB rendent comparables sons forts et faibles |
| 2 | **Plancher de bruit** : médiane glissante sur ±80 Hz | Le bruit change selon le lieu et le moment. Les raies du drone sont rares et étroites : la médiane les ignore et suit le bruit ; une moyenne serait tirée vers le haut |
| 3 | **Émergence** = spectre − plancher | Un rapport signal/bruit local : la règle ne dépend plus du volume global |
| 4 | **Somme harmonique** S(f0) | Un pic seul ne prouve rien (sifflement, oiseau). C'est l'alignement de plusieurs pics qui signe un drone. Seule l'émergence positive « vote » |
| 5 | **Régularité** : dents au-dessus de τ, émergence moyenne, alignement, contraste | Plusieurs indices se rattrapent : le bruit donne parfois 2-3 pics par hasard, rarement 6 bien alignés |

**Agrégation** : score = 0,4 × dents + 0,3 × émergence + 0,2 × alignement + 0,1 × contraste,
chaque indicateur ramené entre 0 et 1. Une somme pondérée garde chaque décision lisible ; le
nombre de dents pèse le plus car c'est l'indice le plus dur à imiter par hasard.

## Choix faits et alternatives écartées

Décidés en groupe le 17/12/2026 : on garde la méthode ci-dessous, mais réglage, seuil, fenêtres
et format de sortie sont **identiques à ceux du CNN**.

- **Une FFT par fenêtre plutôt qu'une STFT (n_fft = 4096).** Dans 0,5 s, une STFT de 4 096
  points ne donne qu'environ 5 trames, trop peu pour une médiane dans le temps, et une
  résolution de 3,9 Hz. Une FFT sur toute la fenêtre donne 2 Hz : on sépare mieux les dents.
- **Plancher par médiane en fréquence (`freq_median`) plutôt que dans le temps
  (`time_median`).** Les fenêtres DADS ne sont pas consécutives : une médiane dans le temps n'y
  a pas de sens. Le CNN juge aussi chaque fenêtre seule : la baseline fait de même.
- **Pas de lissage temporel des décisions** (prévu au départ : médiane sur 3 fenêtres). Il
  exige des fenêtres consécutives (absent sur DADS) et donnerait à la baseline une information
  que le CNN n'a pas. Comparaison équitable = une décision par fenêtre pour les deux.
- **Score à 5 indicateurs plutôt que la seule somme harmonique.** La somme seule confond
  « quelques raies très fortes » et « un vrai peigne régulier ». Les indicateurs restent
  lisibles un par un.
- **Seuil choisi par F1 maximale sur la validation**, comme le CNN (`train_cnn.py`). Une
  première version visait « au plus 5 % de fausses alarmes » : abandonné, car deux règles de
  seuil différentes rendraient les résultats incomparables.
- **Réglage sur la validation des manifestes**, pas sur DADS lu en direct : mêmes fenêtres que
  le CNN, découpage train/validation sans fuite fait à l'étape 1.

## Pièges évités

- **Régler sur le test** : DDL n'est jamais lu ici. τ et le seuil sont figés dans
  `models/baseline_reglage.json` et relus tels quels à l'étape 4.
- **Dépendre du volume** : l'émergence est relative au plancher, donc multiplier le son par
  100 ne change pas le score (vérifié par un test). Important : les drones DADS sont environ
  40 dB plus forts que ceux de DDL.
- **Rater une dent pour un arrondi** : tolérance de ±4 Hz autour de chaque k·f0 (vibrato du
  régime moteur, arrondi à la case de 2 Hz).
- **Dent au-delà de Nyquist** : la grille refuse une configuration dont la dernière dent
  dépasserait 8 kHz.

## Limites (à écrire dans le rapport)

- **Moteurs et machines** : eux aussi produisent un peigne harmonique. Si leur f0 tombe dans
  80-400 Hz, la règle peut les confondre avec un drone (fausses alarmes à analyser).
- **Poids et plages fixés à la main** : f0 80-400 Hz, 8 dents, poids 0,4 / 0,3 / 0,2 / 0,1. Ils
  reposent sur la physique et l'observation, pas sur une optimisation.
- **Validation optimiste** : τ et le seuil sont choisis sur la validation, puis mesurés dessus.
  La vraie mesure est le test DDL.
- **DDL ne contient que des drones** : sur le test, on mesure le rappel selon la distance, pas
  la précision (voir `docs/01_donnees_ddl.md`).

## Questions probables du jury

**Pourquoi dites-vous « sans apprentissage » alors que vous réglez des seuils ?**
On règle 2 nombres (τ et le seuil) par essai-erreur sur une grille, comme on règle la
sensibilité d'un détecteur de fumée. La logique de décision (les 5 calculs) est écrite à la
main. Le CNN, lui, ajuste environ 240 000 paramètres à partir d'exemples.

**Pourquoi une médiane et pas une moyenne pour le bruit ?**
Les raies du drone occupent quelques cases sur 160 Hz. La médiane ne bouge pas si quelques
valeurs sont très hautes ; la moyenne, si. Le plancher reste donc sous les raies.

**Comment la règle peut-elle se tromper ?**
De deux façons : un drone lointain dont les dents passent sous τ (raté), ou un moteur qui
produit un peigne dans la même plage de f0 (fausse alarme). Les figures de la partie 7 du
notebook montrent un exemple de chaque.

**Pourquoi le score ne dépend-il pas du volume, et pourquoi est-ce important ?**
L'émergence est une différence de dB entre le spectre et son propre plancher : multiplier le
son par un gain décale les deux de la même valeur. Or les drones DADS (réglage) sont environ
40 dB plus forts que ceux de DDL (test) : une méthode sensible au volume serait pénalisée
pour une raison qui n'a rien d'acoustique.

**Combien de temps de calcul ?**
Mesuré dans le notebook (partie 8) : de l'ordre de la milliseconde par fenêtre de 0,5 s sur un
CPU, donc compatible avec un capteur bas coût en temps réel.
