# Architecture du solveur

## Principe

Le projet sépare les données communes des choix propres à une équation. Cette
séparation permet de réutiliser l'infrastructure sans prétendre qu'une méthode
numérique universelle existe.

```text
Import / génération de maillage
             ↓
       Mesh2d compact
       ↙             ↘
FV compressible     FEM P2 (P1 oracle)
       ↓             ↓
SSP-RK2/champs      CSR + Dirichlet + CG
       ↓             ↑
charges de paroi → transfert conforme
       ↘             ↙
 diagnostics, checkpoints et VTK spécialisés
```

## Couches actives

### `core`

Définit les identifiants 32 bits, petits vecteurs et champs SoA. Un
`Field<N>` stocke d'abord toutes les valeurs de la composante 0, puis celles de
la composante 1. Une boucle limitée à une composante lit ainsi une zone
contiguë et vectorisable.

`core/parallel.hpp` encapsule uniquement la disponibilité d'OpenMP et le choix
du nombre de threads. Il ne connaît ni maillage, ni schéma, ni option de ligne
de commande. Avec `PDE_ENABLE_OPENMP=OFF`, la même API devient un chemin
séquentiel et refuse explicitement une demande de plusieurs threads. Si aucun
nombre ni `OMP_NUM_THREADS` n'est fourni, le backend macOS interroge
`hw.perflevel0.logicalcpu` et sélectionne les cœurs de performance ; ailleurs,
le runtime OpenMP conserve son choix par défaut.

### `mesh`

`Mesh2d` contient uniquement des tableaux : nœuds, cellules, faces, géométrie,
moments centraux surfaciques et adjacences CSR. La normale d'une face pointe
toujours vers l'extérieur de sa cellule propriétaire ; la cellule voisine
emploie le signe opposé. Les `vector<vector<...>>` n'existent que pendant la
construction hors boucle chaude.

Le cœur accepte triangles et quadrilatères. Le cas Gmsh NACA multibloc produit
déjà des quadrilatères structurés qui sont importés dans ces mêmes tableaux ;
des chemins de calcul optimisés par blocs pourront être ajoutés ultérieurement
sans dupliquer la physique.

### `physics`

La couche compressible définit gaz parfait, conversion conservative/primitive,
flux physiques, solveur de Riemann et états fantômes. Elle ne connaît ni le
format Gmsh ni le stockage des fichiers.

### `numerics`

La géométrie du gradient quadratique k-exact est normalisée par une
transformation affine locale puis factorisée une fois à la construction. Ses
stencils topologiques et poids vivent en CSR/SoA. À chaque résidu, la
reconstruction déconvolue les valeurs conservatives centrales, calcule leurs
gradients, les transforme en primitives puis applique le limiteur MUSCL.
L'opérateur évalue ensuite chaque face une seule fois dans un tampon compact,
puis chaque cellule rassemble ses faces CSR dans l'ordre déterministe. Une
face intérieure conserve ainsi une valeur unique et deux signes opposés sans
écriture concurrente ni atomique. L'intégrateur SSP-RK2 ne connaît que le
résidu intégré et les volumes.

La fermeture Vreman est un module sans état évalué par cellule depuis les
gradients de vitesse et les moments du filtre. Ses valeurs sont ensuite
consommées par le même parcours de faces que la viscosité moléculaire ; aucun
objet virtuel ni choix par chaîne n'entre dans la boucle chaude. Le programme
temporel de l'état lointain est évalué par l'intégrateur aux instants de ses
étages, puis injecté explicitement dans l'opérateur.

L'intégrateur possède une horloge restaurable composée du temps physique et du
nombre de pas acceptés. Une reprise replace cette horloge avec le champ
conservatif ; les programmes de frontière continuent ainsi au temps absolu au
lieu de redémarrer implicitement à zéro.

Le même solveur expose un mode direct stationnaire sans dépendance vers
`optimization` : il calcule les charges par forwarding vers l'opérateur,
normalise le résidu intégré et surveille une fenêtre de résidus et de `CL/CD`.
Le résultat comprend un statut et un historique échantillonné ; la couche
d'optimisation peut ainsi refuser sans ambiguïté un calcul ayant seulement
épuisé son budget de pas.

### `fem`

Le backend structurel est indépendant du chemin volumes finis. Il enrichit
chaque arête unique d'une triangulation linéaire par un nœud de milieu partagé,
puis assemble l'élasticité linéaire isotrope P2 à six nœuds et douze degrés de
liberté dans une matrice CSR complète et déterministe. Le vecteur global est
SoA (`ux`, puis `uy`) ; l'ordre local élémentaire reste entrelacé et son scatter
est explicite. Le P1/CST reste un oracle de régression séparé.

La même couche contient l'élimination symétrique des contraintes de Dirichlet,
le contrôle des mouvements rigides par composante et le gradient conjugué
préconditionné Jacobi. Elle ne connaît ni checkpoint CFD, ni noms de groupes
Gmsh, ni VTK, ni logique de transfert.

### `coupling`

Le composant de couplage reçoit des charges de faces déjà calculées par
`numerics` et un maillage structurel. Son contrat actuel vérifie une bijection
géométrique arête par arête, puis construit les forces nodales P2 avec les
poids consistants extrémité/milieu `[1/6,2/3,1/6]`, en conservant résultante et
moment. Il ne résout ni le fluide ni la structure et ne dépend pas de leurs
états internes.

La conversion de force par unité d'envergure vers la force d'une tranche et le
choix de pression de référence restent dans l'orchestrateur `pde_fsi`, car ils
dépendent du modèle de cas. Aucun déplacement ne repart aujourd'hui vers le
maillage fluide.

### `io`

Le lecteur Gmsh transforme un format riche en `Mesh2d`, avec refus explicite
des variantes inconnues. L'écrivain VTK reste hors des boucles de calcul et
peut dériver `Cp` d'un état de référence explicitement fourni. Son chemin
structurel distinct écrit la topologie `VTK_QUADRATIC_TRIANGLE`, déplacement
et force aux six nœuds P2, puis déformations, contraintes et von Mises évalués
au centroïde de chaque cellule.

Le checkpoint binaire est un contrat différent du VTK. Il embarque la
représentation compacte minimale du maillage, les moyennes conservatives SoA,
le gaz, l'horloge et un manifest de configuration. SHA-256 protège le fichier
et identifie séparément maillage et configuration. La couche `io` vérifie le
format et l'état ; l'orchestrateur décide si une incompatibilité correspond à
un restart interdit ou à un warm start explicitement demandé.
`numerics/solution_transfer` réalise séparément le prolongement d'un état
compressible vers un autre `Mesh2d`. Il localise les donneurs, réutilise la
reconstruction k-exacte, impose les moyennes conservatives globales et protège
la positivité. `pde_transfer_checkpoint` raccorde ce calcul à `io` et préserve
l'horloge ainsi que le manifest ; ni le localisateur ni la correction ne sont
cachés dans le lecteur de checkpoint.

Les temporaires d'écriture sont uniques, créés exclusivement à côté de la
cible, synchronisés puis nettoyés par leur seul propriétaire avant un renommage
atomique. Le manifest v2 de l'application contient aussi la longueur de
référence des coefficients aérodynamiques ; sa version évolue indépendamment
de l'enveloppe binaire.

### `optimization`

Le composant cœur d'optimisation ne dépend pas du solveur compressible. Il
contient l'objectif moderne, les différences finies totales, l'optimiseur borné,
ses outils de contrôle de gradient, le solveur transposé CSR par GMRES/ILU(0) ou ILU(1)
et une paramétrisation NACA déterministe.
La couche `app` réalise le raccord : Gmsh, audit de qualité, solveur direct
stationnaire et forces deviennent un objectif scalaire. Le mode adjoint
linéarise ce même opérateur par coloration des stencils, puis évalue la
dérivée de forme à état figé sur les maillages perturbés. Cette séparation garde
les algorithmes testables sur des fonctions exactes ; aucune copie du maillage
ni différence finie face par face n'est masquée dans la boucle de flux.

### `app`

Les exécutables assemblent les composants sans y cacher de nouvel opérateur.
`pde_solve` orchestre le calcul compressible et `pde_optimize_naca` la boucle
de forme. `pde_fsi` restaure un checkpoint, reconstruit exactement sa
configuration de frontières, extrait les charges actives, choisit la pression
de référence, transfère vers le solide, impose le groupe exact `Clamp`, résout
le système FEM et demande la sortie structurelle.

Ce dernier chemin reste volontairement statique et à sens unique. Une future
FSI ajoutera des composants mesurés de transfert de déplacement, mouvement de
maillage et convergence d'interface ; elle ne doit pas grossir `main` en un
solveur monolithique.

`StaticFsiProblem` factorise l'orchestration structurelle commune à `pde_fsi`
et au diagnostic couplé de `pde_solve`. Il prépare l'appariement conforme, la
matrice de rigidité contrainte et le support `Clamp`, puis accepte une nouvelle
suite de charges sans reconstruire ces objets. Il ne déplace jamais le maillage
fluide.

### Visualisation optionnelle

Le solveur expose un observateur de pas générique. Le visualiseur SFML vit dans
`app/`, reçoit la solution en lecture seule et prépare sa triangulation une
seule fois. SFML n'est jamais une dépendance de `pde_core` et peut être retirée
avec `PDE_ENABLE_LIVE_VIEWER=OFF`.

Les flèches sont échantillonnées sur une grille écran, puis seules les ancres
contenues dans une cellule fluide sont gardées. `Cp` utilise une référence
physique et une échelle fixe ; les champs bruts conservent une échelle robuste
par image.

La variante couplée ajoute une seconde surface prétriangulée dans la même
fenêtre. Le fluide conserve le champ sélectionné et sa palette ; la structure
superpose au choix von Mises, une composante de contrainte/déformation ou le
déplacement. Les grandeurs non négatives ont une palette séquentielle
indépendante, les composantes signées une palette divergente. L'observateur
demande un nouvel équilibre statique uniquement aux pas réellement rendus.

Fermer la fenêtre désactive l'observateur graphique sans modifier la
simulation. Le rendu est un diagnostic qualitatif ; le VTK final et les
preuves numériques restent autoritatifs.

## Extension aux autres EDP

L'abstraction future sera construite à partir de cas concrets :

- advection-diffusion scalaire pour stabiliser le contrat d'un opérateur
  explicite ;
- Poisson pour qualifier un second opérateur elliptique sur le CSR et le CG
  déjà actifs ;
- élasticité P2 déjà active avec P1/CST oracle, puis éléments, quadratures, chargements et
  dynamiques supplémentaires seulement avec leurs propres oracles ;
- Euler/Navier–Stokes pour les systèmes hyperboliques/paraboliques ;
- réaction et cinétique pour les sources raides et intégrateurs implicites.

Les briques partagées seront les champs, topologies, partitions, algèbre
linéaire, intégrateurs et sorties. Volumes finis, DG et FEM resteront des
backends distincts derrière des contrats mesurés, jamais une hiérarchie
virtuelle appelée pour chaque face ou point de quadrature.

## Stratégie de performance

Ordre d'optimisation retenu :

1. exactitude et oracles séquentiels ;
2. profils Release et compteurs matériels ;
3. réduction des allocations et de la bande passante ;
4. réordonnancement cellules/faces pour la localité ;
5. parallélisme partagé déterministe ;
6. partition MPI ;
7. backend GPU seulement si le profil le justifie.

L'étape 5 est désormais active sur les noyaux déjà mesurés, sans prétendre que
les profils matériels ou le réordonnancement sont achevés. Reconstruction,
flux, rassemblement cellulaire, CFL, diagnostics et mises à jour SSP-RK2 sont
indépendants par face ou cellule. Les noyaux au coût irrégulier emploient des
paquets dynamiques de taille fixe ; chaque itération conserve néanmoins son
ordre local d'opérations. Les quatre composantes de gradient P2 sont fusionnées
dans une région et le chemin Vreman réutilise la préparation faite pour le CFL
au premier résidu. Le SpMV CSR FEM est parallèle pour les systèmes d'au moins
4 096 inconnues, mais les produits scalaires du CG restent séquentiels afin de
conserver exactement sa trajectoire et parce que leur parallélisation ralentit
le cas P2 r2 mesuré. Les tests ordinaires fixent un thread et un test spécialisé
compare bit à bit les trajectoires CFD à un, quatre, six et huit threads.

Des variantes AoS, SoA et AoSoA seront comparées par benchmark. Le SoA actuel
est le choix de référence pour les balayages par composante ; ce choix pourra
être spécialisé sans changer l'API publique des champs.

## Profil libre et suivi

La couche `app` construit le profil et exporte ses maillages. Le noyau expose
deux observateurs facultatifs sans dépendance graphique. Le solveur publie
les échantillons stationnaires aux intervalles déjà prévus. L'optimiseur
publie la solution initiale puis les points acceptés. Les scripts Python de
lancement et de consultation accèdent uniquement aux sorties du processus.

## Construction et entrées

Le fichier CMake racine configure la plateforme. Les modules dans `cmake/`
répartissent les dépendances, le cœur, les applications et les tests.
Les exécutables sont groupés par usage dans [app](../app/README.md).
Les dossiers `cases`, `meshes` et `verification` gardent leurs chemins pour
préserver les scripts, manifestes et références existants.
Le projet acoustique structuré reste autonome dans `acoustics3d`.

## Maillage volumique partagé

`pde::extrude_mesh` transforme la section validée en `Mesh3d`. Les numéros
des nœuds et des cellules suivent les plans et les couches. La base orientée
dans le sens trigonométrique précède le sommet dans la connectivité. Une face
est stockée une seule fois avec sa normale sortant du propriétaire. Les faces
latérales précèdent les faces des plans. Les étiquettes réservées `z_min_tag`
et `z_max_tag` identifient les deux extrémités. Le maillage conserve volumes,
aires, normales et adjacences CSR. `pde_volume` lie le cœur existant et réunit
ce maillage, la sortie VTK, la mécanique et les opérateurs de `src/volume/`.
`app/volume` contient les deux points d'entrée.

### Calcul stationnaire pour l'optimisation

Dans `app/optimization`, `volume_stationary.cpp` relie la marche CPU ou
CUDA au moniteur de convergence. Les intégrateurs acceptent un observateur
facultatif qui reçoit le temps et le champ après un pas SSP-RK2 complet.
Le moniteur demande l'arrêt dès que la fenêtre de résidus et d'efforts
est stable. Il conserve aussi la mesure initiale et celle du dernier pas
si le budget s'épuise entre deux mesures.

`VolumeSectionOperator` prépare l'extrusion unitaire et adapte les noyaux
volumiques aux quatre inconnues planes de l'adjoint. Le code vérifie que
la quantité de mouvement en z et son résidu restent nuls. L'opérateur
fournit les efforts, le résidu intégré et les dépendances nécessaires à
la coloration. Le calcul direct et sa linéarisation emploient ainsi les
mêmes flux. Le cœur d'optimisation reste indépendant de CUDA.

## Accélération optionnelle

`cmake/Cuda.cmake` déclare le choix de compilation `PDE_ENABLE_CUDA`.
Les objets C++17 de NVCC et les classes C++20 côté hôte échangent des vues
sans propriétaire. `src/volume/kernels.hpp` et `include/pde/volume/flux.hpp`
sont partagés par les deux boucles de calcul. La géométrie, les stencils CSR,
les états et les flux résident sur la carte pendant la marche en temps.
La carte mémorise le premier échec. L'hôte le vérifie au plus tous les
256 pas, avant chaque mesure et au dernier pas. La routine ne restitue
aucun champ en échec. La réduction de CFL à deux niveaux se fait sur GPU.
`pde_flow3d` calcule les efforts et écrit le VTK sur l'hôte à la fin.
Pour l'optimisation, le GPU copie le champ vers l'hôte à chaque mesure.
Le CPU recalcule alors le résidu et les efforts sur cet état.

Le cœur transpose la jacobienne et équilibre les lignes et le second membre.
Le mode direct fournit ces données à une fonction de résolution, puis
contrôle le résidu du système d'origine. Seul l'adaptateur
`app/optimization/cuda_adjoint.cpp` dépend de cuSOLVER et cuSPARSE.
Le transfert vers la carte et la copie de la solution font partie du
chronométrage de la résolution linéaire.

Le solveur de [mécanique](ELASTICITY3D.md) accélère le gradient conjugué
préconditionné. La préparation de la matrice, les conditions de Dirichlet,
le contrôle du résidu vrai et le calcul des contraintes restent sur CPU.
Le mode GPU ne bascule pas silencieusement sur le solveur CPU.

## Chemin CUDA résident

`app/optimization/pde_resident.cpp` prépare la section et les sorties
du cas NACA 0012. `src/volume/resident.cu` orchestre la boucle en mémoire
GPU avec les noyaux de `cuda_step.cuh` communs à la CFD seule. Les fichiers
`resident_geometry.cuh`, `resident_adjoint.cuh` et `resident_lbfgs.cuh`
gèrent respectivement la déformation et les barrières, la transposée
creuse et son contrôle, puis les candidats et l'historique de l'optimiseur.
Seul le préréglage CUDA ajoute ces unités à la compilation.
