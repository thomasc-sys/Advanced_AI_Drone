# Étape 1 — Préparation de DADS

## Intuition

DADS fournit des enregistrements de durées variables. Le CNN, lui, attend des exemples de
taille fixe. La préparation découpe donc les ondes en fenêtres de 0,5 seconde, comme on
couperait des bandes de longueur identique avant de comparer des sons. Un manifeste fait
office d'index : il associe chaque fenêtre à sa ligne dans le tableau NPY et conserve son
label et son split.

## Flux de données

```text
Hugging Face DADS (audio + label)
    -> cache brut local /content/raw/huggingface
    -> AudioDecoder torchcodec -> mono float32
    -> SHA-256 de l'onde décodée avant rééchantillonnage
    -> rééchantillonnage à 16 kHz
    -> clips < 0,25 s écartés ; clips 0,25–0,5 s complétés par du bruit faible
    -> fenêtres de 8 000 échantillons sans recouvrement, PCM int16
    -> split train/val par groupe de hash
    -> prepared/dads/dads.npy + manifests/dads_windows.csv sur Drive
```

Le manifeste a exactement les colonnes `window_id`, `audio_path`, `audio_index`, `label`,
`split` et `hash_audio`. `audio_path` est relatif à `paths.prepared` et vaut
`dads/dads.npy`. Les indices de fenêtres commencent à zéro et correspondent à l'ordre des
lignes du tableau. Le tableau est de forme `(n_fenetres, 8000)` et de type `int16`.

## Choix retenus

- **Décodage** : les objets audio renvoyés par le jeu sont des `AudioDecoder`. Le code appelle
  `get_all_samples()`, récupère `.data` et `.sample_rate`, puis moyenne les voies si le
  décodeur renvoie un tableau channels-first. Le notebook vérifie le premier exemple avant le
  long parcours complet.
- **Hash** : SHA-256 est calculé sur l'onde mono float32 décodée et sa fréquence d'origine,
  avant rééchantillonnage. Ainsi, les doublons audio exacts restent dans un même groupe. Le
  dataset n'ayant pas de source/session par fichier, ce hash ne peut pas retrouver les liens
  entre extraits différents d'un même enregistrement.
- **Fenêtrage** : un clip sous `min_clip_s` est éliminé. Un clip plus court que la fenêtre
  mais au-dessus du minimum reçoit une queue de bruit blanc dont le RMS cible vient de
  `pad_noise_dbfs`. Les clips plus longs produisent des fenêtres complètes espacées de
  `hop_s`; le reliquat final trop court est ignoré.
- **Stockage** : les audio bruts restent dans le cache local Hugging Face. Les fenêtres sont
  d'abord ajoutées en continu à un fichier temporaire local, puis transférées vers un seul
  NPY sur le Drive. Cette approche limite la RAM, au prix d'un espace temporaire local pouvant
  atteindre la taille du tableau préparé pendant la finalisation. Avec environ 61 heures d'audio à
  16 kHz mono et 16 bits, le tableau final pourrait approcher 7 Go ; la taille exacte sera
  affichée dans le notebook et doit être vérifiée par rapport à l'espace Drive disponible.
- **Split** : les hash uniques sont mélangés avec `config["seed"]`; 20 % des groupes vont en
  validation par défaut. Tous les clips identiques restent du même côté. Comme le découpage
  n'est pas stratifié, les proportions de classes peuvent varier légèrement d'un split à
  l'autre.
- **Reprise** : si CSV et NPY existent et correspondent au contrat, ils sont réutilisés.
  Si un seul des deux existe, la préparation s'arrête explicitement plutôt que d'écraser un
  artefact incomplet.

## Alternatives écartées et limites

Un split aléatoire par fenêtre ferait fuiter des doublons d'un même clip vers train et
validation. Une liste Python contenant toutes les matrices audio pourrait aussi multiplier
l'usage mémoire : la préparation écrit plutôt les échantillons par lots de clips dans un
fichier temporaire.

Le hash protège contre les doublons exacts, pas contre une même prise découpée différemment,
réencodée ou issue de la même session. Les sources sous-jacentes étant mélangées et non
identifiées, cette limite doit être mentionnée dans le rapport. Le volume préparé est lié à
la durée retenue : les fenêtres PCM 16 kHz mono en int16 occupent environ 32 Ko par seconde,
auxquels s'ajoutent le manifeste et les fichiers temporaires.

## Questions probables du jury

**Pourquoi ne pas mettre les fenêtres au hasard dans train et validation ?**
Parce que deux fenêtres ou copies identiques pourraient alors se retrouver de part et d'autre
et donner une mesure de validation trop optimiste. On partage les groupes d'empreintes avant
de compter les scores.

**Le hash identifie-t-il la source audio d'origine ?**
Non. Il identifie l'onde décodée exacte. DADS n'expose pas d'identifiant de source par ligne,
donc des extraits différents d'une même session peuvent encore traverser les splits.

**Pourquoi compléter un clip court avec du bruit plutôt que du silence ?**
Une fin parfaitement nulle crée une coupure artificielle. Un bruit très faible évite ce
silence numérique tout en laissant la majeure partie de l'extrait inchangée.

**Pourquoi n'y a-t-il qu'un fichier NPY ?**
Le contrat du pipeline demande un seul tableau indexé par `audio_index`; le CNN peut le lire
avec `NpyWindowStore` en mémoire mappée, sans charger tout le jeu en RAM.

## Résumé en cinq lignes

1. DADS est chargé dans le cache local de Colab et son premier `AudioDecoder` est vérifié.
2. Les ondes sont réduites en mono et identifiées par un hash avant leur rééchantillonnage.
3. Le fenêtrage respecte les durées du YAML et convertit les fenêtres en PCM int16.
4. Les groupes de hash sont séparés entre train et validation avec la graine fixée.
5. Le NPY unique et le manifeste CSV sont conservés sur le Drive partagé.
