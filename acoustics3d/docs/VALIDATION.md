# Validation et qualification

## Principe

La validation est organisée en quatre niveaux qui ne doivent pas être
confondus :

1. **contrat logiciel** : tailles, unités, rejets et invariants ;
2. **vérification numérique** : comparaison à une solution exacte ou à la
   relation de dispersion du schéma ;
3. **qualification d'implémentation** : CPU séquentiel, OpenMP et CUDA donnent
   des résultats compatibles ;
4. **validation physique** : la chambre simulée reproduit des mesures qui
   n'ont pas servi à régler les mêmes paramètres.

Une image VTK ou une courbe qui ressemble à la mesure ne franchit aucun de ces
niveaux à elle seule.

## Tests locaux présents

La suite `acoustics3d_tests` couvre actuellement :

- construction exacte d'une grille de pièce ;
- conversion absorption/impédance à incidence normale ;
- partition air/solide et listes intérieur/bord ;
- refus d'une classification intérieure incompatible avec les six voisins ;
- préservation exacte d'une pression uniforme en boîte rigide ;
- rejet d'une CFL instable ;
- fréquence d'un mode axial comparée à la dispersion discrète ;
- convergence de ce mode sur `nx=16/32/64`, avec deux taux observés supérieurs
  à `1,8` ;
- conservation de l'énergie discrète en boîte rigide à moins de `5e-12` de
  dérive relative sur le cas testé ;
- dissipation d'un mode par une frontière résistive ;
- estimation du RT60 d'une décroissance exponentielle synthétique.
- contrat du stub sans CUDA et parité élémentaire CPU/GPU conditionnelle quand
  le binaire CUDA détecte un périphérique.

Dans l'environnement de référence du 28 septembre 2026, ces douze tests passent
avec CMake en Debug, Release et ASan/UBSan sous AppleClang fourni par les
Command Line Tools autonomes. La syntaxe stricte GCC 15 et l'ancienne voie
bitcode/LLVM JIT passent également. CUDA reste absent ; aucune parité GPU n'est
donc revendiquée. Cette limitation doit rester visible dans `STATUS.md`.

Exécution CPU autonome :

```sh
cmake --preset debug -DACOUSTICS_CUDA=OFF
cmake --build --preset debug
ctest --preset debug --output-on-failure

cmake --preset release -DACOUSTICS_CUDA=OFF
cmake --build --preset release
ctest --preset release --output-on-failure
```

Pour les changements de mémoire, topologie ou parallélisme, employer le preset
ASan/UBSan séquentiel :

```sh
cmake --preset sanitizers
cmake --build --preset sanitizers
ctest --preset sanitizers --output-on-failure
```

Les résultats ne doivent être copiés dans `STATUS.md` qu'après exécution.

## Campagne numérique requise

### Modes propres d'une boîte rigide

Pour une boîte de dimensions `Lx`, `Ly`, `Lz`, les fréquences continues sont :

```text
f(l,m,n) = c/2 sqrt[(l/Lx)² + (m/Ly)² + (n/Lz)²].
```

La campagne doit inclure au moins :

- les modes `(1,0,0)`, `(0,1,0)`, `(0,0,1)` ;
- un mode oblique tel que `(1,1,1)` pour mesurer l'anisotropie ;
- trois pas de grille dans le régime asymptotique ;
- une mesure d'erreur de fréquence et de phase à durée physique identique ;
- une régression d'ordre, pas seulement trois valeurs affichées.

Critère initial proposé : ordre observé proche de deux pour les modes lisses,
puis erreur de fréquence à 2 kHz publiée pour `h=2 cm`, `1 cm` et un contrôle
plus fin. Le seuil d'acceptation final doit être fixé avant la campagne.

### Bord résistif

Construire un tube 1D ou quasi-1D terminé par une impédance réelle connue.
Mesurer le coefficient de réflexion complexe pour plusieurs fréquences et au
moins deux pas de grille. Comparer amplitude et phase à :

```text
R = (Z - Z0) / (Z + Z0).
```

La simple baisse de l'énergie démontre la passivité, pas la justesse du
coefficient de réflexion.

### Géométrie voxelisée

Comparer une boîte alignée, puis un obstacle décalé d'une fraction de cellule.
Séparer :

- erreur du stencil en domaine régulier ;
- erreur de position de la surface ;
- effet d'un objet plus fin qu'un voxel ;
- variation de volume d'air avec le raffinement.

Une tête de lit, un tapis ou un rideau ne doit pas disparaître silencieusement
à la résolution grossière.

### Analyse de réverbération

Conserver le test exponentiel de `1,6 s`, puis ajouter :

- un signal synthétique bruité avec fenêtre d'intégration contrôlée ;
- une décroissance à deux pentes qui doit signaler la dépendance à la plage ;
- les filtres de tiers d'octave vérifiés par sinus et bruit de bande ;
- EDT, T20 et T30 avec critères de plage dynamique et `R²` ;
- une comparaison à un outil indépendant sur une réponse impulsionnelle libre.

Le protocole de mesure de référence devra suivre ISO 3382-2 ou documenter
explicitement ses écarts. La page du standard est :
[ISO 3382-2:2008](https://www.iso.org/standard/36201.html).

## Qualification OpenMP

Pour chaque changement de parallélisme :

1. exécuter la suite à un thread ;
2. comparer un, deux et le nombre de cœurs physiques sur le même cas ;
3. vérifier le champ final et toutes les traces ;
4. mesurer Release, sorties désactivées ;
5. publier temps total, pas par seconde, cellules-pas par seconde et taille de
   grille ;
6. ne conserver une optimisation que si elle améliore le cas visé sans
   dégrader les petits oracles.

## Qualification CUDA

Sur la future machine NVIDIA :

```sh
cmake --preset cuda-release
cmake --build --preset cuda-release
ctest --preset cuda-release --output-on-failure
```

Puis exécuter Compute Sanitizer sur les tests GPU et un petit cas avec bord
résistif. La matrice minimale de comparaison est :

| cas | observables |
|---|---|
| champ uniforme rigide | invariance, absence de NaN |
| impulsion en espace libre borné | trace, phase et symétrie |
| mode axial | fréquence et dérive énergétique |
| paroi résistive | énergie, amplitude et phase réfléchie |
| obstacle voxelisé | champ final et microphones |

Comparer le champ final en normes `L∞` et `L2`, les traces microphone par erreur
relative et décalage de phase, et les métriques dérivées. Une tolérance unique
sur un seul scalaire est insuffisante.

Le benchmark doit séparer :

- préparation et transferts hôte→GPU ;
- boucle temporelle seule ;
- échantillonnage des microphones ;
- rapatriement du champ final ;
- écriture disque.

La conception CUDA des FDTD acoustiques de pièce est notamment discutée par
[Webb et Bilbao (2011)](https://doi.org/10.1109/ICASSP.2011.5946404). Cette
référence motive l'architecture, mais ses performances ne sont pas les nôtres.

## Campagne de validation de la chambre

### Données d'entrée

Avant toute calibration, relever :

- dimensions de la pièce et position des ouvertures ;
- géométrie et position du lit, du matelas, de la tête de lit et du tapis ;
- rideau, distance au mur, plissage et surface couverte ;
- température et, si possible, humidité ;
- position et directivité de la source ;
- position et orientation du microphone ;
- réponses impulsionnelles brutes, pas uniquement une capture de RT.

### Séparation calibration/validation

Employer plusieurs couples source/microphone. Ajuster les paramètres de
matériaux sur une partie des positions, puis évaluer les autres sans retouche.
Sinon, les absorptions peuvent simplement compenser dispersion, géométrie
manquante ou erreur de mesure.

### Caractérisation de la réverbération haute fréquence

Déterminer les bandes de calibration à partir de mesures répétées. Pour chaque
bande où une décroissance longue est observée de manière répétable :

1. conserver les mêmes coordonnées physiques sur tous les raffinements ;
2. simuler assez longtemps pour observer la décroissance sous la plage de fit ;
3. appliquer le même filtrage à la mesure et à la simulation ;
4. comparer niveau relatif, décroissance, EDT/T20/T30 et variation spatiale ;
5. répéter au moins une mesure pour estimer l'incertitude expérimentale.

Une anomalie limitée à une seule mesure ou position peut être un artefact, un
nœud/ventre local ou une interférence ; elle ne suffit pas à identifier la
paroi responsable.

## Barrière avant « simulateur de chambre validé »

Le titre ne pourra être utilisé que lorsque :

- l'ordre volumique aura été observé ;
- la loi de bord aura été vérifiée en amplitude et phase ;
- les filtres et métriques par bande auront un oracle indépendant ;
- CPU et CUDA auront été comparés ;
- les résultats à `2 cm` et `1 cm` montreront une tendance expliquée, avec un
  contrôle plus fin ciblé si nécessaire ;
- un jeu de mesures indépendant aura été prédit avec des incertitudes publiées.
