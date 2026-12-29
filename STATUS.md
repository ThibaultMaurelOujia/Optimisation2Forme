# État du projet

État de la branche courante.

## Statut global

Le dépôt contient un socle exécutable, vérifié sur ses contrats locaux. Il ne
constitue pas encore un solveur généraliste qualifié ni un solveur
Navier–Stokes/LES prêt pour des calculs d'ingénierie.

## Calcul volumique et optimisation de forme

Sous Windows x64, MSVC 2022 avec OpenMP et SFML passe les 34 tests en
Debug et Release. Avec NVCC 11.7.64 et une GeForce RTX 2070, la suite CUDA
passe ses 42 tests, dont les comparaisons CFD et FEM sur petits maillages.
Le solide conserve un assemblage CPU.

L'[optimisation de forme](docs/SHAPE_OPTIMIZATION.md) peut intégrer la CFD
sur une couche en CPU ou CUDA. La résolution adjointe utilise GMRES sur CPU
par défaut. Avec la CFD CUDA, le QR sur GPU est également disponible.
Les chemins hybrides assemblent la jacobienne et les dérivées de forme
sur CPU. Pour le NACA 0012 à 0° et Mach 0,3, le mode expérimental
`resident` les calcule aussi sur GPU, avec les mesures de convergence,
la déformation et L-BFGS. La préparation, les appels aux bibliothèques
et les journaux restent sur CPU.
Sur le canal laminaire de 72 cellules, l'écart maximal des trois
composantes du gradient est inférieur à 0,011 % par rapport aux différences
finies de simulations indépendantes. Sur le NACA 0012 à 0°, Mach 0,3,
2 544 cellules et 20 variables, le champ initial converge en 52 100 pas.
Le contrôle directionnel de la jacobienne donne un écart de 0,00535 %
sur le profil initial. En monocouche, la dérivée est recalculée si l'écart
dépasse 0,1 %. Un échec persistant interrompt l'optimisation.
La convergence de la CFD après déformation demeure une limite. Cette mesure
locale ne qualifie ni le gradient complet du NACA, ni les efforts physiques.

## Capacités vérifiées

- compilations C++20 avec avertissements stricts. Les 25 suites CTest ont été
  exécutées avec Gmsh en Debug, Release et sous ASan/UBSan ;
- compilation commune CMake du solveur 2D. Sous Windows x64, Visual Studio
  2022, OpenMP LLVM, SFML 3.0.2 et Gmsh 4.13.1 ont permis d'exécuter avec
  succès les 27 tests en Debug et Release. Le rendu couplé est vérifié sur
  un NACA 0012 fixe à incidence nulle. Voir le [guide Windows](docs/WINDOWS.md).
- [forme libre](docs/SHAPE_OPTIMIZATION.md#déformation-libre) en 6 à 200
  variables autour d'une référence NACA. Le cas à 50 variables sur 10 176
  cellules accepte une première déformation sur GPU. Le mode résident propose
  un [lissage optionnel](docs/SHAPE_OPTIMIZATION.md#limiter-les-ondulations)
  du déplacement vertical, sans borne angulaire stricte. Il peut aussi
  [préconditionner les directions de recherche](docs/SHAPE_OPTIMIZATION.md#répartir-la-déformation-sur-le-profil)
  avec la matrice de lissage. Aucune indépendance
  en maillage ni optimalité démontrée.
- parallélisme partagé OpenMP activé par défaut : gradients/reconstruction,
  flux CFD, accumulation conservative, CFL, diagnostics, étages SSP-RK2 et
  produit matrice-vecteur CSR FEM sont parallélisés sans modifier le schéma.
  CTest force les oracles ordinaires à un thread et un test dédié exige une
  identité bit à bit entre un, quatre, six et huit threads ;
- maillages non structurés 2D triangles/quadrilatères, stockage compact
  SoA/CSR, faces orientées et détection non-manifold ;
- import Gmsh MSH 2.2 et 4.1 ASCII pour éléments linéaires ;
- géométrie et moments surfaciques `Mxx/Mxy/Myy` de chaque cellule ;
- audit déterministe de maillage : qualité native des triangles et
  quadrilatères, angles, aspect, non-orthogonalité, skewness, expansion,
  métriques de paroi, support du bord de fuite et alignement du sillage ;
- conversion gaz parfait conservative/primitive et consistance HLLC ;
- flux inviscide de paroi exact, avec masse et énergie strictement nulles ;
- condition lointaine caractéristique pour les régimes subsoniques et
  supersoniques, testée en entrée, sortie et inversion locale du sens ;
- gradient conservatif P2 k-exact : QR de Householder pivoté, stencil
  topologique cible de 15 cellules, normalisation affine anisotrope et poids
  pré-calculés en CSR ;
- reproduction des moyennes quadratiques à environ `1e-14` ;
- ordre L2 du gradient observé à `2.000` en C++ sur triangles perturbés,
  `1.965` sur les seules cellules touchant le bord et `1.997` dans l'oracle
  Python Delaunay indépendant ;
- projection initiale en moyenne conservative par quadrature de Dunavant de
  degré cinq ;
- résidu nul d'un écoulement uniforme, avec et sans viscosité, et préservation
  par SSP-RK2 ;
- programme temporel de l'état de référence évalué exactement aux deux étages
  SSP-RK2 ;
- fermeture SGS Vreman optionnelle : invariants algébriques, filtre tensoriel
  `G=12M`, conservation des faces, dissipation positive, CFL diffusif et
  diagnostics testés ; le mode désactivé est identique bit à bit au chemin
  laminaire ;
- charges aérodynamiques issues du flux de paroi actif, séparées en
  pression/visqueux et projetées en `CL/CD` dans le repère du courant ;
- suivi stationnaire par résidus adimensionnés et fenêtre de stabilité de
  `CL/CD`, avec statuts explicites de convergence ou de budget épuisé ;
- noyau moderne d'optimisation de forme : L-BFGS projeté borné, recherche
  d'Armijo, ensemble actif cohérent, différences finies totales d'ordre deux,
  infaisabilité explicite et géométrie NACA 4 chiffres normale à la cambrure ;
- boucle NACA/Navier–Stokes exécutable : remaillage Gmsh sans shell, barrière
  quantitative de qualité, convergence stationnaire, forces, objectif
  `CD+w(CL-CLcible)^2`, gradient total et journaux CSV ; le smoke intégré
  exerce sept solves froids pour le gradient initial, accepte ensuite un vrai
  pas Armijo et vérifie une baisse stricte de l'objectif (14 solves sur le run
  de référence) ;
- adjoint discret stationnaire optionnel dans `pde_optimize_naca`, Jacobienne
  CSR différenciée par coloration et GMRES/ILU(0). Sur un canal laminaire
  effectivement convergé, la comparaison à six solves stationnaires donne un
  écart relatif maximal de `1,05e-4` sur les trois dérivées et un résidu
  adjoint de `4,83e-10`. Un pas Armijo réduit l'objectif en deux solves directs ;
- noyau FEM d'élasticité linéaire 2D : triangles de Lagrange P2 à six nœuds,
  créés par un milieu partagé sur chaque arête de la triangulation linéaire,
  contraintes et déformations planes explicites, matériau isotrope homogène,
  deux ddl par nœud en SoA, rigidité globale CSR symétrique déterministe,
  élimination de Dirichlet symétrique et contrôle des trois modes rigides par
  composante ; le P1/CST reste un oracle ;
- solveur creux par gradient conjugué préconditionné Jacobi, avec produit CSR
  OpenMP au-delà de 4 096 inconnues et réductions scalaires conservées
  séquentielles pour préserver la trajectoire exacte ; résidu vrai, cible
  publiée et refus explicite d'une diagonale, symétrie ou courbure invalide.
  La tolérance relative par défaut `1e-9` est réglable dans `pde_fsi` et dans
  la vue couplée. Les matrices constitutives, 36 coefficients P1,
  reproduction quadratique P2,
  patch affine dans les deux hypothèses planes, système SPD analytique et
  rejets sont couverts par tests. Une solution manufacturée sur quatre
  raffinements observe les ordres L2 `2.873/2.962` du déplacement et
  `1.975/1.998` de la déformation ;
- maillage Gmsh de l'intérieur du NACA conforme à la peau fluide : une source
  commune définit le profil et sa discrétisation tangentielle, puis le solide
  de couplage reprend exactement les nœuds et arêtes du MSH fluide. Base et
  forte incidence aux niveaux 1/2 donnent `726/2 884` triangles,
  `122/244` nœuds et arêtes de contour, un écart maximal nul et une qualité
  minimale `0.493/0.425` après cinq passes de lissage intérieur ; le p01 vaut
  `0.744/0.872` et la non-orthogonalité interne p95 `10.32°/7.78°`. Cette
  campagne vérifie géométrie et topologie, pas
  la convergence de la solution structurelle ;
- transfert conforme CFD → FEM testé : chaque arête de paroi doit être appariée
  bijectivement, la force intégrée est répartie P2 avec les poids
  `[1/6,2/3,1/6]` aux extrémités et au milieu, et résultante
  ainsi que moment sont conservés à l'arrondi près ; une translation contrôlée,
  une arête manquante et une interface décalée sont aussi testées ;
- exécutable `pde_fsi` intégré : restauration du checkpoint CFD et de son
  manifest, réemploi des charges du flux de paroi actif, retrait par défaut de
  la pression uniforme du farfield, référence explicite ou pression absolue,
  multiplication des N/m par l'épaisseur de la tranche, résolution FEM et VTK
  structurel atomique. Un smoke réel r2 de la géométrie de base a apparié
  exactement 244 arêtes, résolu 2 884 triangles P2/6 013 nœuds P2 et bloqué
  97 nœuds. Le CG converge en 1 851 itérations, avec résidu vrai
  `2.25429e-8`, `max|u|=5.56843e-5 m` et
  `von Mises max=2.2463e6 Pa`. Ces valeurs ne sont pas un benchmark mécanique
  ou aérodynamique. Un contrôle d'épaisseur `1 → 2` double les
  forces nodales écrites et laisse déplacement/contrainte inchangés à la
  précision affichée ;
- prolongement CFD grossier→fin : localisateur déterministe, reconstruction
  depuis les gradients k-exacts, conservation des quatre moyennes globales et
  protection de positivité explicite. Un état uniforme est préservé bit à bit
  et une densité quadratique converge en L2 aux ordres `2.000/2.000` ;
  `pde_transfer_checkpoint` conserve gaz, manifest, temps et pas. Les smokes
  NACA base/forte incidence passent de `10 176` à `40 704` cellules sans repli,
  avec facteur de positivité `1` et erreurs de moyenne `1.10e-14/1.23e-14` ;
- smoke FSI statique entièrement régénéré sous `mktemp` et enregistré dans
  CTest : maillage fluide forte incidence de 10 176 cellules, solide exact de
  726 triangles/425 sommets géométriques enrichis en 1 575 nœuds P2, 122
  arêtes appariées avec écart nul, checkpoint
  d'un pas à `t=1e-7`, puis deux résolutions `pde_fsi` en pression incrémentale.
  Le VTK contient tous les champs finis et non triviaux ; doubler l'épaisseur
  double exactement les forces nodales et conserve déplacements, déformations
  et contraintes dans la tolérance. Le test passe en Debug, Release et sous
  ASan/UBSan en `4.69/2.20/11.88 s` sur l'environnement de référence ;
- visualiseur SFML 3 optionnel : champ `Cp` à échelle fixe, autres champs à
  échelle robuste, deux rendus Schlieren, vorticité à compression `asinh`
  signée calibrée sur `q90/q99,5` des magnitudes, flèches régulières limitées
  aux cellules fluides, fermeture indépendante du calcul et build sans
  interface graphique ;
- vue SFML couplée optionnelle : huit champs fluides et huit champs
  structurels sélectionnables dans la même fenêtre, avec vecteurs activés par
  défaut mais masquables et palettes structurelles séquentielle/divergente
  indépendantes ; l'appariement
  conforme, la rigidité contrainte, le `Clamp` et la triangulation graphique
  sont préparés une fois, puis charges et équilibre statique sont actualisés
  aux seules images rendues. Un smoke réel a affiché un restart NACA de 10 176
  cellules et 122 arêtes à écart nul, puis avancé 18 pas avec sorties fluide et
  structure finies ;
- sortie VTK fluide de densité, pression, Mach, vitesse, `Cp`, norme du gradient
  de densité et vorticité ; sortie structurelle de déplacement/force nodale et
  déformation/contrainte/von Mises par cellule, avec installation atomique ;
- checkpoints binaires autonomes, versionnés et intègres : maillage, état SoA,
  gaz, configuration v2 incluant la longueur de référence de `CL/CD`, temps et
  nombre de pas ; temporaire exclusif unique, restart strict bit à bit et
  warm-start explicite sont testés séparément. Chaque checkpoint normal possède
  aussi un record monotone atomique : verrou interprocessus, priorité au temps
  puis au nombre de pas, rejet préservant corruption et incompatibilité ;
- cas Gmsh NACA 2412 multibloc dérivé de la topologie historique : huit blocs
  transfinis, 100 % de quadrilatères, bord de fuite fini et sillage central
  horizontal ; les niveaux de 10 176 et 40 704 cellules sont identiques octet
  par octet aux oracles pré-incidence et leurs six points aval sont testés ;
- qualité NACA mesurée : qualité quadrilatère minimale `0.542/0.535`,
  non-orthogonalité de paroi p95 `8.46°/10.22°`, expansion interne p95
  `1.202/1.094` et support aval au bord de fuite `0.00418/0.00209` corde ;
- diagnostic à `t=5e-3` sur l'ancien maillage et les deux niveaux multibloc :
  le support aval historique de `0.0771` corde est divisé par `18.4`, puis par
  deux au raffinement ; l'aire où `Cp>=0.3` près du sillage est divisée par
  `52.1` au niveau moyen. Le grand rectangle rouge est supprimé, tandis que le
  pic ponctuel restant se contracte sans être encore qualifié physiquement ;
- démonstrateur NACA à incidence `20/25/30°`, porté par un `.geo` distinct du
  maillage initial mais conservant huit surfaces et deux raffinements : une
  rotation rigide finale place le profil à `-alpha`, le courant et le sillage
  sont horizontaux de gauche à droite, avec 100 % de quadrilatères, qualité minimale `>=0.492`,
  expansion maximale `<2.94`, non-orthogonalité de paroi p95 `<19.9°` et
  alignement de sillage p95 `<5.2°` ; la non-orthogonalité interne p95 atteint
  `28.1°` à 30°. Le démarrage uniforme sans rampe est stable jusqu'à `t=1e-3`
  dans le smoke Release et ce cas reste volontairement qualitatif.
- chaînes r1→r2 explicites pour la géométrie de base et celle à forte
  incidence : `10 176/40 704` cellules fluide, `726/2 884` triangles structure,
  `122/244` arêtes conformes, rapports fin/grossier `4.000/3.972/2.000` pour
  cellules fluide/structure/arêtes et tailles médianes tangentielle/intérieure
  `0.499/0.522`. Le solide ne recopie pas la couche limite normale du fluide ;
  aucun raffinement de peau supplémentaire n'est justifié pour le matériau
  homogène et le support `Clamp` actuel. `PDE_COARSE_TIME` choisit le temps de
  passage physique, l'argument du cas choisit le temps final et
  `PDE_FRESH_START=1` force r1 lorsqu'un checkpoint r2 existe déjà ;

## Sous-projet acoustique 3D structuré

Le dossier `acoustics3d` contient un solveur autonome de l'équation d'onde
linéaire en pression sur grille cartésienne 3D. Son oracle CPU en double,
l'impédance résistive constante, la voxelisation de boîtes, les patches de
mur, la source de Ricker, les microphones et les sorties CSV/VTK sont présents.
Douze tests ont été exécutés avec succès via bitcode et JIT LLVM : ils couvrent
notamment CFL, dispersion, ordre modal supérieur à `1,8` sur trois
raffinements, conservation énergétique rigide à moins de `5e-12`, dissipation
passive et RT60 synthétique de `1,6 s`.

Le backend CUDA et sa sélection explicite sont écrits, mais `nvcc` et un GPU
NVIDIA sont absents de la machine actuelle : aucune compilation ni performance
CUDA n'est revendiquée. Après suppression de l'application Xcode, les builds
CMake Debug, Release et sanitizers passent avec les Command Line Tools Apple
autonomes. Les vérifications exécutées et les limites exactes sont consignées dans
[`acoustics3d/STATUS.md`](acoustics3d/STATUS.md).

Le cas exposé en ligne de commande reste une boîte vide à absorption uniforme.
Les impédances dépendant de la fréquence, l'analyse par tiers d'octave, les
pertes atmosphériques et la chambre meublée calibrée ne sont pas encore actifs.
Les pics initialement signalés vers `1,25` et `2 kHz` ne se reproduisent pas et
sont désormais traités comme des artefacts ; seule une réverbération longue à
certaines hautes fréquences reste à caractériser par des mesures répétées.

## Capacités présentes mais non qualifiées

- reconstruction MUSCL/Venkatakrishnan sur chocs forts ;
- flux visqueux compressibles, estimation du pas diffusif et paroi adiabatique
  non glissante ;
- programme quintique de démarrage du courant, qui réduit la discontinuité
  imposée mais injecte depuis le farfield un front pouvant dominer la vorticité
  transitoire ; il est donc désactivé par défaut dans le cas forte incidence ;
- modèle de Vreman en 2D, utile pour vérifier l'algèbre mais insuffisant pour
  qualifier physiquement une LES ;
- boucle NACA/NS à gradient par différences finies ou adjoint raccordée.
  La qualification de l'optimum et l'indépendance en maillage restent à faire ;
- convention automatique souple des conditions limites de `pde_solve` et
  contrat par mots entiers `Airfoil/Farfield/Outlet`, hors casse, de
  l'optimiseur ;
- visualisation temps réel diagnostique, sans colorbar ni courbe interactive
  des résidus/forces ;
- évolution du champ structurel choisi en direct seulement quasi-statique : aucune masse,
  inertie, fréquence propre ou intégration temporelle structurelle ;
- élasticité P2 vérifiée sur une solution manufacturée lisse, mais sans
  cantilever publié, géométrie courbe, traction de Neumann générique ni
  qualification des contraintes maximales NACA ; le verrouillage en
  déformations planes près de `nu=0.5` n'est pas traité ;
- couplage statique CFD → FEM démontré sur une interface conforme et un
  `Clamp` artificiel au nez, sans qualification physique de la structure ni
  influence de sa déformation sur l'écoulement.

## Limites connues

- aucun ordre global Euler ou Navier–Stokes n'est encore observé sur une
  solution d'EDP ;
- la condition lointaine caractéristique est locale et unidimensionnelle ; son
  caractère non réfléchissant reste à mesurer sur des ondes sortantes ;
- le champ de `Cp` au voisinage du bord de fuite fini n'est pas encore
  convergé : entre `0.02` et `0.05` corde en aval, la moyenne vaut `0.160`,
  puis `0.189`, et le maximum `0.220`, puis `0.266`. Il faut encore un calcul
  stationnaire, un niveau supplémentaire et des forces intégrées ;
- le maximum de non-orthogonalité interne du NACA (`56.9°`) est localisé loin
  de la paroi et du sillage, dans le bloc extérieur du nez ; ce bloc reste à
  améliorer avant une qualification aérodynamique finale ;
- les calculs NACA à `5 ms` ne représentent que `0.34` temps convectif de
  corde : ils diagnostiquent le transitoire, pas un régime aérodynamique
  établi ;
- aucune condition périodique, viscosité de Sutherland ou garantie de
  positivité haute résolution ;
- parallélisme limité à la mémoire partagée OpenMP : aucun partitionnement
  distribué ni MPI. Sur le cas NACA r2 de 40 704 cellules, une continuation
  Release de 511 pas mesure `13.52 s` à un thread, `4.19 s` à quatre,
  `3.35 s` aux six cœurs de performance (`x4.04`) et `3.32 s` aux huit cœurs
  performance+efficacité (`x4.07`) sur la mesure finale. Une continuation
  Vreman de 271 pas mesure `7.93 s` à un thread et `2.29 s` à six (`x3.46`).
  Les VTK 1/4/6/8 sont identiques octet par octet. Ces mesures locales sur un
  Apple à 6 cœurs de performance et 2 d'efficacité ne constituent pas encore
  une étude de scaling multi-machine ;
- aucune LES physique 3D, condition d'entrée turbulente, modèle de paroi,
  analyse spectrale ou comparaison DNS ;
- aucun modèle RANS ni chemin RANS vers LES ; `restart` et `warm-start`
  réutilisent un état résolu mais ne synthétisent aucune fluctuation turbulente ;
- adjoint limité à l'objectif stationnaire NACA/NS à viscosité constante.
  La qualification du gradient sur un profil et les mesures de coût par
  raffinement restent ouvertes ;
- le cœur plan historique n'a pas de partitionnement, MPI, GPU, AMR, 3D ou
  éléments courbes ; le sous-projet acoustique 3D/CUDA reste séparé et non
  qualifié sur GPU ;
- backend FEM limité aux triangles P2 droits, matériau homogène linéaire et
  statique ; aucun quadrilatère, arête courbe, matrice de masse, dynamique,
  grandes déformations, plasticité, contact ou matériau hétérogène ;
- le transfert grossier→fin conserve les moyennes globales, pas encore chaque
  sous-volume par intersections géométriques ; si les approximations
  polygonales r1/r2 ont des aires différentes, leurs intégrales diffèrent dans
  le même rapport ;
- aucun couplage bidirectionnel, ALE, transfert de déplacement, relaxation ou
  convergence d'interface ; le support de nez `Clamp` n'est pas une emplanture
  d'aile tridimensionnelle ;
- pas encore de backend DG, Poisson général ou source raide ;
- l'import binaire Gmsh et les éléments d'ordre élevé sont refusés
  explicitement.

## Barrière de sortie du jalon Euler 2D

Le jalon ne sera déclaré vérifié qu'après :

1. ordre spatial et temporel observé sur vortex isentropique périodique ;
2. cas de choc standard avec conservation mesurée ;
3. réflexion de la condition lointaine quantifiée ;
4. forces sur un profil, convergence stationnaire et comparaison publiée ;
5. poursuite de l'étude multibloc du bord de fuite jusqu'à convergence des
   pressions et forces ;
6. tests Debug, Release et sanitizers passants.
