# Optimisation de forme, CFD et FEM

Le dépôt réunit un solveur Navier–Stokes compressible 2D, l'optimisation de
profils NACA, l'élasticité linéaire par éléments finis et un sous-projet
autonome d'acoustique 3D structurée.

Le prototype adjoint historique reste accessible au [commit
`438f5cd`](https://github.com/ThibaultMaurelOujia/Optimisation2Forme/tree/438f5cd30956ccb93b539326a6458d7cb89b6ebc).
Le code sur `main` est la version actuelle. Pour comparer les deux versions
côte à côte après clonage, utiliser `git worktree add --detach ../Optimisation2Forme-historique 438f5cd`.

[Organisation des applications](app/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Documentation](docs/README.md)

## CFD et mécanique en volume

Les nouvelles applications [pde_flow3d et pde_elasticity3d](docs/VOLUME.md)
emploient le même maillage extrudé. Le mode plan utilise une couche par défaut.
[Conditions et options CFD](docs/VOLUME.md#options-de-pde_flow3d) ·
[Conditions et options FEM](docs/ELASTICITY3D.md). Les solveurs 2D précédents
restent disponibles. [L'état du projet](STATUS.md) précise les contrôles
effectués et les limites de la validation numérique.

### Compilation CUDA optionnelle

Avec le toolkit NVIDIA installé, `cmake --workflow --preset cuda` compile
les applications et leurs tests sous `build/cuda`. Cette commande ne
lance aucun calcul. Pour `pde_flow3d` et `pde_elasticity3d`,
`--backend cpu` reste la valeur par défaut.
`--backend cuda` active la marche CFD ou le solveur linéaire FEM sur GPU.
Le mode `--backend compare` demande explicitement les deux exécutions.
Pour la CFD, `--repeat` vaut 1 par défaut. Le [guide de mesure](docs/BENCHMARK_VOLUME.md)
décrit la comparaison sur quatre résolutions et la vérification des champs.
La version de référence se construit avec le préréglage `release` sans CUDA.

## Démarrage rapide

- [Compiler sur Windows, macOS ou Linux](#compiler-et-tester).
- [Compiler et tester sous Windows avec Visual Studio 2022 ou WSL2](docs/WINDOWS.md).
- [Lancer l'optimisation de forme libre sur le NACA 0012 à 0°](#déformation-libre-du-profil).
- [Simuler l'acoustique d'une pièce rectangulaire](acoustics3d/README.md).

Les scripts, géométries Gmsh et petits maillages de test sont versionnés.
Les compilations, sorties volumineuses, checkpoints locaux et données privées
de chambre restent sur la machine qui les contient.

## Déformation libre du profil

Après compilation Release, lancer depuis la racine avec Python 3 et Tkinter.
Le lanceur ouvre un suivi des contours, résidus et points acceptés. Sous
macOS ou Linux, remplacer `py` par `python3`.

```powershell
py -3 tools/run_free_form.py
```

Ce cas part du NACA 0012 à 0°, Mach 0,3, avec 8 threads et 10 contrôles sur
chaque côté. Il fixe une amplitude de 0,02 corde et une limite de 20 itérations.
`--controls`, `--threads` et `--iterations` modifient ces choix. Le lanceur
utilise `--resolution 0.5`, `--cfl 0.83` et `--max-steps 160000`. Cette limite
s'applique à chaque forme essayée. Le calcul s'arrête plus tôt si les
résidus et les forces satisfont les critères stationnaires.

Par défaut, `--backend cpu` conserve le solveur 2D historique. Pour comparer
la même CFD sur une couche, choisir `--backend volume-cpu` sur processeur
ou `--backend cuda` sur carte NVIDIA. Le solveur linéaire de l'adjoint
utilise `--adjoint-backend cpu` par défaut. L'option `--adjoint-backend cuda`
active la factorisation QR sur GPU avec la CFD CUDA. Le CPU conserve
l'assemblage de la jacobienne, les sensibilités de forme et L-BFGS.

Après compilation avec le préréglage `cuda`, choisir l'une des deux commandes.

```powershell
py -3 tools/run_free_form.py --backend cuda --adjoint-backend cpu
py -3 tools/run_free_form.py --backend cuda --adjoint-backend cuda
```

`--dry-run` affiche les paramètres sans lancer de calcul. `--no-viewer`
désactive la fenêtre. Fermer la fenêtre laisse le solveur tourner.
Utiliser Ctrl+C dans le terminal pour arrêter le calcul.

### Optimisation résidente sur GPU

Après compilation CUDA, cette commande utilise 25 paramètres par côté et
un maillage de 10 426 nœuds. Les points bleus sur la forme retenue repèrent
les 50 fonctions de déformation.

```powershell
py -3 tools/run_free_form.py --backend resident --resolution 1 --controls 25
```

Le [chemin résident](docs/SHAPE_OPTIMIZATION.md#optimisation-résidente-sur-gpu)
garde les champs, la jacobienne et les calculs de forme sur la carte.
La préparation Gmsh, le pilotage des appels et le suivi restent sur l'hôte.
Les trois autres modes restent disponibles.

L'exécutable `pde_optimize_naca` accepte directement `--free-form N` de 3 à 100
par côté, `--max-displacement r` dans ]0, 0.1] (0,03 par défaut) et
`--threads n` (0 automatique). Le mode libre utilise l'adjoint par défaut.
Sans `--free-form`, il conserve la famille NACA à trois paramètres et les
différences finies totales par défaut. Voir les [contraintes et fichiers de
résultats](docs/SHAPE_OPTIMIZATION.md#déformation-libre).

## Architecture

Le terme « généraliste » désigne ici une architecture capable d'accueillir
plusieurs familles d'équations et plusieurs discrétisations. Il n'existe pas de
schéma unique adapté à Navier–Stokes, l'élasticité, les problèmes de Cauchy et
la cinétique nucléaire. Le projet partage donc le maillage, les champs, les
algorithmes algébriques, les entrées/sorties et l'orchestration, puis spécialise
les opérateurs numériques quand les mathématiques l'exigent.

## État actuel

Le socle actif fournit :

- maillages 2D triangles/quadrilatères avec géométrie orientée et adjacences
  CSR ;
- import Gmsh MSH 2.2/4.1 ASCII pour éléments linéaires ;
- audit déterministe de qualité FV : jacobiens, angles, non-orthogonalité,
  skewness, expansion, paroi et sillage ;
- stockage SoA contigu des variables conservatives ;
- parallélisme partagé OpenMP activé par défaut sur les boucles CFD/FEM
  mesurées, avec oracle séquentiel et contrôle explicite du nombre de threads ;
- reconstruction MUSCL d'ordre deux, gradients quadratiques P2 k-exacts sur
  moyennes de cellule et limiteur de Venkatakrishnan ;
- flux convectif HLLC avec repli local Rusanov en cas de singularité ;
- intégration temporelle SSP-RK2 et pas global CFL ;
- flux visqueux compressibles à viscosité et nombre de Prandtl constants ;
- fermeture sous-maille Vreman optionnelle avec filtre tensoriel de cellule ;
- flux exact aux parois, farfield caractéristique, entrée imposée et
  extrapolation ;
- sortie VTK legacy lisible par ParaView : champs aérodynamiques, `Cp`,
  Schlieren brut et vorticité ;
- visualisation temps réel SFML optionnelle avec `Cp` comparable, Schlieren,
  vorticité et vecteurs de vitesse limités au domaine fluide ;
- vue couplée optionnelle dans la même fenêtre : l'un des huit champs fluides,
  flèches optionnelles et l'un des huit champs structurels avec palettes
  distinctes ;
- checkpoints autonomes avec restart strict ou warm-start explicite, doublés
  d'un record monotone qui ne régresse pas lors d'une reprise plus ancienne ;
- charges `CL/CD`, résidus adimensionnés et arrêt stationnaire contrôlé ;
- optimisation NACA/Navier–Stokes : remaillage Gmsh audité, L-BFGS/Armijo et
  choix entre différences finies totales et adjoint discret stationnaire ;
- élasticité linéaire 2D sur triangles P2 à six nœuds, en contraintes ou
  déformations planes, avec assemblage CSR déterministe, Dirichlet symétrique,
  gradient conjugué Jacobi et ordres manufacturés déplacement/déformation
  proches de 3/2 ;
- maillages Gmsh de l'intérieur du NACA reprenant exactement les nœuds et
  arêtes de la peau fluide, puis transfert CFD → FEM conservant résultante et
  moment sur cette interface ;
- exécutable `pde_fsi` de couplage statique à sens unique depuis un checkpoint
  CFD, avec sortie VTK des déplacements, efforts, déformations et contraintes ;
- smoke FSI automatisé : checkpoint CFD d'un pas, contour solide à écart nul,
  contrôle complet du VTK et invariance sous doublement de l'épaisseur ;
- tests de topologie, parsing, thermodynamique, reconstruction, conservation,
  frontières, viscosité, SGS, optimisation, FEM, couplage et intégration
  temporelle.

Le gradient non limité est vérifié à l'ordre deux sur des maillages perturbés :
la campagne Python Delaunay mesure `1.997` en norme L2 et le test C++ avec
mesure séparée donne `2.000` sur le domaine et `1.965` sur les seules cellules
touchant une frontière. Ces résultats ne constituent pas encore une preuve
d'ordre du solveur Navier–Stokes complet.

Le mode `--viscosity 0` résout Euler. Une viscosité positive active le terme
laminaire Navier–Stokes, mais ce dernier n'est pas encore qualifié pour un usage
d'ingénierie : les cas de Couette, Poiseuille et couche limite restent à
valider quantitativement.

Le mode `--sgs-model vreman` ajoute une fermeture LES testée sur ses invariants
algébriques. Un calcul strictement 2D ne possède toutefois pas la cascade
turbulente tridimensionnelle : ce mode sert aujourd'hui à vérifier
l'implémentation, pas à revendiquer une LES physique. Les limites et la voie de
qualification 3D sont détaillées dans [docs/NUMERICS.md](docs/NUMERICS.md).

```sh
./build/release/pde_solve \
  --mesh /chemin/vers/maillage.msh \
  --viscosity 1.8e-5 \
  --sgs-model vreman \
  --vreman-coefficient 0.07 \
  --turbulent-prandtl 0.7
```

## Compiler et tester

Une seule commande configure et compile les exécutables sur Windows,
macOS et Linux. À la racine du dépôt, choisir Release ou Debug.

```sh
cmake --workflow --preset release
cmake --workflow --preset debug
```

Les binaires sont dans `build/release` ou `build/debug`, avec le suffixe
`.exe` sous Windows. Les deux commandes s'arrêtent à la compilation.
CMake 3.25 ou plus récent sélectionne le générateur natif. Un générateur
comme Ninja peut aussi être choisi via `CMAKE_GENERATOR` dans un build neuf.
Le projet C++20 partage ses cibles et ses options entre les plateformes.

- Sous Windows x64, installer les outils C++ de Visual Studio 2022.
  CMake utilise OpenMP LLVM fourni par Visual Studio et récupère SFML 3.0.2
  et Gmsh 4.13.1 dans `build/tools` si nécessaire. Le
  [guide Windows](docs/WINDOWS.md) détaille les dépendances et le mode hors ligne.
- Sous macOS, installer les outils en ligne de commande Xcode, puis
  `brew install cmake ninja libomp sfml gmsh`. CMake cherche les préfixes
  Homebrew Apple Silicon et Intel et accepte aussi `CMAKE_PREFIX_PATH`.
- Sous Linux, prévoir un compilateur C++20 avec OpenMP, CMake, Make ou Ninja,
  SFML 3 et Gmsh. Les tests de scripts utilisent Bash et Python 3.

Pour tester les binaires en excluant le calcul d'optimisation du profil,
utiliser la commande suivante. Remplacer `release` par `debug` si nécessaire.

```sh
ctest --preset release -E '^pde_naca_optimization_integration_tests$'
```

La suite complète `ctest --preset release` inclut ce calcul si Gmsh est présent.

OpenMP est requis par défaut. `pde_solve` et `pde_fsi` acceptent
`--threads <n>` ; la valeur `0` est le défaut. Si `OMP_NUM_THREADS` est défini,
elle le conserve. Sinon, sur macOS à processeur hétérogène, elle sélectionne
les cœurs de performance (`hw.perflevel0.logicalcpu`) plutôt que d'ajouter les
cœurs d'efficacité, qui ralentissent ici ce calcul. Les autres plateformes
gardent le choix du runtime OpenMP. Par exemple :

```sh
./build/release/pde_solve --threads 8 --nx 96 --ny 64 --time 2e-4
OMP_NUM_THREADS=4 ./cases/naca_multilevel/run.sh high-angle 25 0.06 schlieren von-mises
./build/release/pde_solve --threads 1 --nx 48 --ny 32 --time 2e-4
```

La dernière commande force l'oracle séquentiel. CTest impose automatiquement
`OMP_NUM_THREADS=1` à toutes les suites ordinaires ; un test séparé exécute le
même calcul à un, quatre, six et huit threads et exige une solution bit à bit
identique.
Une machine sans OpenMP peut encore construire le chemin séquentiel
explicitement :

```sh
cmake -S . -B build/no-openmp -G Ninja -DPDE_ENABLE_OPENMP=OFF
cmake --build build/no-openmp
```

La campagne indépendante de gradients et ses commandes reproductibles sont
décrites dans [verification/gradients/README.md](verification/gradients/README.md).

Validation mémoire avec GCC ou Clang et les runtimes ASan et UBSan

```sh
cmake --preset sanitizers
cmake --build --preset sanitizers
ctest --preset sanitizers
```

SFML 3 est requise lorsque le visualiseur est activé. Pour choisir
explicitement une compilation sans interface graphique, utiliser ces commandes.

```sh
cmake -S . -B build/no-live -G Ninja -DPDE_ENABLE_LIVE_VIEWER=OFF
cmake --build build/no-live
```

## Exécuter un premier cas

Maillage triangulaire de démonstration :

```sh
./build/debug/pde_solve --nx 48 --ny 32 --time 2e-4 --output solution.vtk
```

Maillage Gmsh existant :

```sh
./build/debug/pde_solve \
  --mesh /chemin/vers/maillage.msh \
  --mach 0.2 \
  --time 2e-4 \
  --output solution.vtk
```

Génération puis visualisation temps réel du cas NACA multibloc, en niveau
rapide :

```sh
gmsh -2 meshes/naca2412_multiblock.geo \
  -setnumber resolution_factor 1 \
  -format msh41 \
  -o /private/tmp/pde-naca2412-multiblock-fast.msh

./build/release/pde_mesh_quality \
  --mesh /private/tmp/pde-naca2412-multiblock-fast.msh \
  --wake-half-height 0.01

./build/release/pde_solve \
  --mesh /private/tmp/pde-naca2412-multiblock-fast.msh \
  --mach 0.2 \
  --cfl 0.4 \
  --time 5e-3 \
  --live \
  --live-field cp \
  --live-every 100 \
  --output /private/tmp/pde-naca2412-multiblock-fast-t005.vtk
```

Les champs disponibles sont `pressure`, `cp`, `density`, `mach`, `speed`,
`schlieren`, `schlieren-dark` et `vorticity`. `schlieren` reprend la palette
historique noir-bleu-blanc ; `schlieren-dark` conserve le monochrome. `cp`
emploie l'échelle fixe `[-1,1]`; les autres
champs utilisent une échelle robuste adaptée à leur nature. Des flèches de vitesse sont affichées par
défaut uniquement à l'intérieur du fluide ; `--live-no-vectors` les masque. La
fenêtre conserve le dernier état jusqu'à sa fermeture ou à la touche Échap.
`--live-no-hold` rend immédiatement la main après le calcul. Fermer la fenêtre
pendant la simulation désactive seulement l'affichage : le calcul et le VTK
final continuent.

Le niveau rapide contient 10 176 quadrilatères. Le niveau moyen emploie
`resolution_factor=2` et en contient 40 704 ; il est sensiblement plus
coûteux. Le maillage triangulaire `naca2412_unstructured.geo` est conservé
comme diagnostic de topologie, pas comme référence aérodynamique. Les audits
quantitatifs du maillage et du bord de fuite se trouvent dans
[meshes/README.md](meshes/README.md) et
[verification/naca/README.md](verification/naca/README.md). À `5 ms`, le cas
ne représente encore que `0.34` temps convectif de corde ; l'image montre un
transitoire et ne constitue pas une solution aérodynamique convergée.

Sur l'installation macOS actuelle, le VTK final s'ouvre avec le nom interne du
bundle ParaView, sans numéro de version :

```sh
open -a ParaView /private/tmp/pde-naca2412-multiblock-fast-t005.vtk
```

## Forte incidence, reprise et optimisation

Le démonstrateur construit d'abord le domaine montant historique, puis applique
une rotation rigide finale de `-alpha` autour du quart de corde.
Il utilise le fichier distinct `meshes/naca2412_high_angle_multiblock.geo` : le
maillage initial conserve donc sa sortie verticale et son sillage horizontal.
Après rotation, l'aile est inclinée vers le bas à droite, le sillage est
horizontal et la vitesse vaut simplement `(U,0)`. L'air arrive de la gauche et
attaque le dessous du profil : l'incidence relative reste exactement
`+alpha`, mais son sens se lit directement sur l'image.
Les angles `20°`, `25°` et `30°` ont été audités sur deux raffinements ; `25°`
est le défaut. La vorticité est généralement la vue la plus lisible à faible
Mach :

```sh
./cases/naca_high_angle/run.sh 25 0.06 vorticity
```

La rampe depuis le repos est désactivée par défaut : elle créait surtout des
bandes de vorticité au farfield. Le démarrage uniforme direct concentre le
transitoire initial sur l'aile ; un warm-start convergé reste préférable pour
une étude physique.

Relancer la même commande avec un temps final supérieur reprend le checkpoint
automatiquement. Le Schlieren s'active avec :

```sh
./cases/naca_high_angle/run.sh 25 0.06 schlieren
```

L'optimiseur NACA utilise par défaut les différences finies totales pour les
paramètres `m/p/t`.

```sh
./build/release/pde_optimize_naca \
  --work-directory "$(mktemp -d)/run" \
  --resolution 1 \
  --target-lift 0.2 \
  --max-iterations 5
```

Pour calculer le gradient par adjoint discret, utiliser un nouveau dossier de
travail.

```sh
./build/release/pde_optimize_naca \
  --work-directory "$(mktemp -d)/run" \
  --resolution 1 \
  --target-lift 0.2 \
  --max-iterations 5 \
  --gradient-method adjoint
```

Chaque forme essayée par L-BFGS/Armijo repart à froid et doit satisfaire les
critères stationnaires et les seuils de qualité de maillage. L'adjoint évalue
les dérivées partielles numériquement et réutilise le dernier état direct pour
calculer son gradient. Le dossier de travail reçoit les journaux CSV, dont
`adjoint.csv` pour les diagnostics du solveur adjoint. La qualification d'un
optimum aérodynamique demande encore une étude sur plusieurs raffinements.

Dans `pde_solve`, un groupe physique dont le nom contient `Wall`, `Airfoil` ou
`Paroi` est interprété comme une paroi ; `Outlet` ou `Sortie` sélectionne
l'extrapolation et les autres noms utilisent l'état lointain. L'optimiseur est
volontairement plus strict : sa géométrie doit fournir les mots entiers
`Airfoil`, `Farfield` et `Outlet` (hors casse), et tout autre groupe est une
erreur fatale de contrat.
Ces conventions restent provisoires : une configuration explicite par groupe
physique est prévue avant les cas aérodynamiques de référence.

## Élasticité et couplage statique CFD → FEM

La vue simultanée du cas à forte incidence se lance directement avec :

```sh
./cases/naca_structure/run_live_coupled.sh 25 0.06
```

Les deux arguments suivants choisissent le champ fluide, puis le champ solide ;
le dernier conserve ou masque les flèches :

```sh
./cases/naca_structure/run_live_coupled.sh \
  25 0.06 pressure shear-stress vectors

./cases/naca_structure/run_live_coupled.sh \
  25 0.06 vorticity displacement no-vectors
```

Les champs structurels sont `von-mises`, `stress-xx`, `stress-yy`,
`shear-stress`, `strain-xx`, `strain-yy`, `shear-strain` et `displacement`.
Sans précision, le script affiche `pressure`, `von-mises` et les flèches.
Von Mises et le déplacement emploient une palette structurelle séquentielle ;
les composantes signées emploient une palette divergente vert-blanc-violet.
Les deux échelles et unités figurent dans le titre de la même fenêtre. À chaque image, les charges
instantanées sont transférées et l'équilibre élastique statique est résolu ; la
bijection d'interface et la matrice FEM ne sont construites qu'une fois. Le VTK
structurel final est écrit à côté du checkpoint sous le suffixe
`-solid-latest.vtk`.

Le script reprend le checkpoint existant. Pour revoir l'évolution depuis
l'état uniforme sans supprimer manuellement ce checkpoint :

```sh
PDE_FRESH_START=1 ./cases/naca_structure/run_live_coupled.sh 25 0.06
```

Le matériau se règle avec `PDE_SOLID_YOUNG_MODULUS`,
`PDE_SOLID_POISSON_RATIO`, `PDE_SOLID_THICKNESS` et
`PDE_SOLID_PLANE_MODEL=stress|strain`. `PDE_LIVE_EVERY` change l'intervalle
d'affichage, fixé à 100 pas par défaut.

Le solveur structurel actif est maintenant un triangle de Lagrange P2 à six
nœuds. Il enrichit la triangulation Gmsh linéaire avec un milieu partagé par
arête, puis écrit une vraie topologie VTK quadratique. Sur une solution
manufacturée lisse, les ordres L2 observés sont `2.873/2.962` pour le
déplacement et `1.975/1.998` pour la déformation, cohérents avec les cibles
`O(h^3)` et `O(h^2)`. Les arêtes géométriques restent droites afin de coïncider
exactement avec le fluide. La torsion d'une aile réelle ne peut pas être
représentée par cette coupe 2D ; elle demandera ensuite un continuum 3D
quadratique ou une coque de Reissner–Mindlin vérifiée. Un modèle de poutre
restera seulement une référence rapide pour la flexion/torsion globale, pas le
modèle de contrainte local autoritatif.

L'intérieur structurel reprend le contour du MSH fluide au même raffinement,
puis Gmsh maille seulement son intérieur. Pour générer de manière autonome le
profil horizontal du cas forte incidence :

```sh
./cases/naca_structure/generate_mesh.sh high-angle 1 \
  /private/tmp/pde-naca-solid-high-angle-r1.msh
```

Les deux géométries disposent aussi d'une chaîne grossier→fin complète. Le
niveau r1 contient 10 176 cellules fluide et 726 triangles structure ; r2 en
contient 40 704 et 2 884. Le premier lancement calcule jusqu'à
`PDE_COARSE_TIME=0.003` sur r1, prolonge le checkpoint avec un transfert
conservant les moyennes et d'ordre deux observé, puis continue sur r2. Les
lancements suivants reprennent directement le checkpoint r2 :

```sh
./cases/naca_multilevel/run.sh base 0.06 pressure von-mises
./cases/naca_multilevel/run.sh high-angle 25 0.06 pressure von-mises
```

La pression, les flèches et von Mises P2 s'affichent ensemble par défaut.
`PDE_LIVE=0 PDE_LIVE_STRUCTURE=0` désactive la fenêtre ;
`PDE_FRESH_START=1` recommence les deux niveaux et `PDE_RETRANSFER=1` refait
explicitement le prolongement r1→r2.

Pour imposer r1 jusqu'à `t=5e-3`, puis r2 jusqu'à `t=0.06`, y compris si un
checkpoint fin existe déjà :

```sh
PDE_FRESH_START=1 PDE_COARSE_TIME=5e-3 \
  ./cases/naca_multilevel/run.sh high-angle 25 0.06 pressure von-mises
```

Les pas de temps restent adaptatifs par CFL ; `PDE_MAXIMUM_STEPS` est un
plafond de sécurité, pas la durée demandée.

À partir d'un checkpoint CFD existant, le raccourci suivant génère le solide,
transfère les charges de la peau, résout l'élasticité et écrit le VTK :

```sh
./cases/naca_structure/run_coupled.sh high-angle \
  /private/tmp/mon-calcul.pdechk 1 \
  /private/tmp/pde-fsi-high-angle-r1.vtk
```

Le MSH fluide d'origine doit porter le même préfixe que le checkpoint
(`/private/tmp/mon-calcul.msh` dans cet exemple), ou être désigné par
`PDE_FLUID_MESH`. Le solide reprend ainsi exactement ses nœuds et arêtes de
profil ; le wrapper refuse de régénérer silencieusement une autre interface.

La commande équivalente, avec propriétés mécaniques explicites, est :

```sh
./build/release/pde_fsi \
  --fluid-checkpoint /private/tmp/mon-calcul.pdechk \
  --solid-mesh /private/tmp/pde-naca-solid-high-angle-r1.msh \
  --output /private/tmp/pde-fsi-high-angle-r1.vtk \
  --young-modulus 70e9 \
  --poisson-ratio 0.33 \
  --thickness 1 \
  --plane-stress
```

Les charges CFD 2D sont des forces par unité d'envergure. `pde_fsi` les
multiplie par l'épaisseur hors plan avant le second membre structurel, tandis
que la même épaisseur entre dans la rigidité. Par défaut, la pression uniforme
du farfield est soustraite des charges : la section est supposée déjà
équilibrée à l'ambiante. `--pressure-reference <Pa>` choisit une autre pression
de référence ; `--absolute-pressure`, mutuellement exclusif, conserve au
contraire la pression totale si ce chargement absolu est recherché.

Le groupe physique `Clamp` bloque actuellement les deux déplacements sur un
petit segment de nez. Ce support artificiel rend le problème 2D bien posé,
mais ne modélise pas l'emplanture tridimensionnelle d'une aile.

Ce chemin est un couplage statique à sens unique sur géométrie non déformée. Il
n'inclut encore ni retour du déplacement vers le fluide, ni ALE, ni itérations
d'interface, ni dynamique ou non-linéarité structurelle. Les maillages, preuves
et limites sont détaillés dans
[cases/naca_structure/README.md](cases/naca_structure/README.md). Le smoke
reproductible complet se trouve dans
[verification/fsi_static/README.md](verification/fsi_static/README.md).

## Sous-projet acoustique 3D structuré

[`acoustics3d`](acoustics3d/README.md) est volontairement un sous-projet
autonome. Il résout l'équation d'onde linéaire dans une pièce sur une grille
cartésienne dense avec un stencil FDTD, sans convertir le volume en maillage
non structuré ni en matrice CSR. Cette spécialisation évite les indices de
voisins inutiles et prépare un backend CUDA à accès contigus.

Le socle CPU en double couvre actuellement les modes d'une boîte rigide, les
parois résistives constantes, les obstacles voxelisés, les sources et
microphones, ainsi que les sorties CSV/VTK. Douze cas de test CPU vérifient
notamment un ordre modal observé supérieur à `1,8`, la conservation énergétique
rigide et RT60 synthétique de `1,6 s`. Le code CUDA est présent, mais il n'est
pas qualifié tant qu'il n'a pas été compilé et comparé sur une machine NVIDIA.
Les matériaux dépendant de la fréquence, l'analyse par tiers d'octave et la
chambre meublée calibrée restent des jalons futurs.

## Choix de maillage

Le cœur CFD/FEM reste non structuré afin de représenter les profils,
interfaces et géométries complexes. L'acoustique de salle possède au contraire
son opérateur structuré spécialisé : la généralité du dépôt vient de contrats,
preuves et outils cohérents, pas de l'emploi forcé d'une discrétisation unique
pour des EDP différentes.

## Documentation

- [hiérarchie documentaire et carte des composants](docs/README.md) ;
- [architecture](docs/ARCHITECTURE.md) ;
- [méthodes numériques](docs/NUMERICS.md) ;
- [optimisation de forme](docs/SHAPE_OPTIMIZATION.md) ;
- [feuille de route](docs/ROADMAP.md) ;
- [état vérifié](STATUS.md) ;
- [suivi des jalons](SUIVI_AVANCEMENT.md) ;
- [consignes de reprise après perte de contexte](README_IA.md) ;
- [règles obligatoires pour les agents](AGENTS.md) ;
- [sous-projet acoustique 3D structuré](acoustics3d/README.md).

Les dépendances optionnelles et leur justification sont consignées dans
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
