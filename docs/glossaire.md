# Glossaire

Ce glossaire est complété au fil des étapes. Les termes sont classés par ordre alphabétique.

**Anti-repliement (filtre)** : filtre passe-bas appliqué avant de réduire la fréquence
d'échantillonnage. Sans lui, les sons plus aigus que la moitié de la nouvelle fréquence
(8 kHz à 16 kHz) se « replieraient » et apparaîtraient à de fausses fréquences.

**CNN (réseau de neurones convolutionnel)** : réseau qui apprend des motifs locaux dans
des images ou des tableaux. Ici, il apprend à distinguer les motifs temps-fréquence des
spectrogrammes log-mel.

**Colab (Google Colaboratory)** : un service qui exécute des notebooks Python sur un serveur
distant de Google, avec un GPU en option. Les fichiers du serveur sont effacés à chaque
déconnexion.

**dBFS (décibels pleine échelle)** : niveau d'un signal numérique par rapport au maximum
représentable. 0 dBFS correspond au maximum, et les valeurs sont négatives en dessous. En 16 bits,
le plus petit pas vaut environ -96 dBFS.

**DDL (Drone Detection and Localization)** : jeu de données de l'Université de Surrey.
Il contient des extraits de 100 ms enregistrés par 8 micros en cube, avec la distance du
drone mesurée par GPS. Il sert uniquement de test.

**Émergence** : de combien de décibels une fréquence dépasse le plancher de bruit (spectre −
plancher). C'est un rapport signal/bruit local : il ne dépend pas du volume global du son.

**Époque** : passage complet (ou, si la limite de temps est atteinte, partiel) sur les lots
d'entraînement une fois.

**Extrait / fenêtre** : un *extrait* est un fichier DDL de 100 ms ; une *fenêtre* est l'unité
analysée par les deux méthodes : 0,5 s, soit 5 extraits consécutifs recollés.

**F1** : moyenne harmonique de la précision et du rappel, entre 0 et 1. Elle sert à choisir le
seuil de décision de la baseline et du CNN sur la validation (même règle pour les deux).

**Fenêtre de Hann** : pondération en cloche appliquée à un morceau de son avant la FFT. Elle
adoucit les bords coupés, qui créeraient sinon de fausses raies dans le spectre.

**FFT / spectre** : la transformée de Fourier rapide décompose un son en fréquences. Le spectre
indique l'énergie à chaque fréquence ; sur 0,5 s à 16 kHz, une case fait 2 Hz.

**Fuite de données (data leakage)** : une information du jeu de test ou de validation qui se
retrouve dans l'entraînement. Les scores deviennent alors trop optimistes. Exemple : des
fenêtres d'un même enregistrement placées à la fois dans le train et la validation.

**Graine aléatoire (seed)** : le nombre qui initialise les générateurs pseudo-aléatoires.
Avec la même graine, on obtient les mêmes tirages, donc des résultats reproductibles.

**Harmonique / fondamentale (f0)** : un son périodique contient une fréquence de base f0 et ses
multiples 2·f0, 3·f0… Pour un drone, f0 vient du rythme des pales (environ 80 à 400 Hz).

**Hash audio** : empreinte SHA-256 de l'onde décodée, utilisée pour regrouper les doublons
audio exacts dans le même split. Elle ne remplace pas un identifiant de session ou de source.

**Log-mel** : représentation temps-fréquence dont l'énergie est regroupée en bandes selon
l'échelle Mel, puis exprimée en logarithme. Elle forme une image compacte du son.

**Manifeste** : un fichier CSV qui liste les fenêtres d'un découpage (train, validation, test),
avec leurs métadonnées : identifiant, label, source, distance, etc. C'est la référence commune
aux deux méthodes.

**PCM int16** : stockage de l'audio en entiers signés sur 16 bits (de -32 768 à 32 767). Il prend
deux fois moins de place que des nombres décimaux sur 32 bits.

**Peigne harmonique** : dans le spectre, la suite de raies régulièrement espacées aux k·f0. C'est
la signature que cherche la baseline.

**Plancher de bruit** : niveau du bruit de fond à chaque fréquence. La baseline l'estime par une
médiane glissante le long des fréquences (méthode de type CFAR : seuil adaptatif au bruit).

**Précision** : quand le détecteur dit « drone », part des fois où c'est vrai. Elle dépend de la
proportion de sons sans drone dans le jeu évalué.

**Rappel (recall)** : part des vrais drones que le détecteur trouve. Sur DDL, qui ne contient
que des drones, c'est la principale mesure, calculée par tranche de distance.

**Rééchantillonnage** : changement de la fréquence d'échantillonnage, c'est-à-dire du nombre de
mesures du son par seconde. Ici, on passe de 96 000 à 16 000 mesures par seconde.

**Session (DDL)** : un enregistrement continu d'un vol, par exemple `310321-T012`. Toutes les
fenêtres d'une session forment un seul groupe, pour qu'aucun vol ne soit partagé entre
entraînement et test.

**SNR (rapport signal/bruit)** : différence, en décibels, entre le niveau du signal utile et
celui du bruit. Un SNR positif signifie que le signal est plus fort que le bruit ; un SNR
négatif signifie l'inverse.

**Somme harmonique** : pour une f0 candidate, somme de l'émergence aux fréquences f0, 2·f0,
3·f0… La f0 qui donne la plus grande somme est celle du peigne le plus net.

**SpecAugment** : augmentation qui masque des bandes de fréquences ou des trames dans un
spectrogramme afin de rendre le modèle moins dépendant d'un détail isolé.

**Test / validation / entraînement** : l'*entraînement* sert à apprendre les poids du modèle,
la *validation* à régler les seuils et les hyperparamètres, et le *test* à mesurer la
performance finale. On n'utilise le test qu'une seule fois, à la fin.
