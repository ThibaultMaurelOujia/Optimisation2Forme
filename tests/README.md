# Tests et vérification

`pde_tests.cpp` contient les tests unitaires actuels sans framework externe.
`gradient_convergence.cpp` mesure l'ordre du gradient k-exact sur un champ
cubique et des maillages triangulaires perturbés. Il impose séparément l'ordre
du domaine complet et celui des seules cellules touchant une frontière afin
qu'une régression du stencil unilatéral ne soit pas masquée par l'intérieur.
Un test unitaire avec obstacle rectangulaire vérifie en plus que le stencil ne
contourne pas une arête vive pour rejoindre l'autre branche de la paroi.
`tests/data/` contient uniquement des fixtures Gmsh minimales.

CMake fixe `OMP_NUM_THREADS=1` et `OMP_DYNAMIC=FALSE` pour toutes les suites
CTest : les oracles numériques restent donc séquentiels. Le test
`openmp_reproducibility_tests.cpp` déroge volontairement à ce réglage via l'API
du runtime : il exécute trois pas Navier–Stokes visqueux avec Vreman à un,
quatre, six puis huit threads. Il contrôle la taille de l'équipe dans une
région OpenMP et compare chaque `double` bit à bit. En compilation
`PDE_ENABLE_OPENMP=OFF`, il vérifie seulement le chemin séquentiel explicite.

Les oracles Python indépendants, avec SVD NumPy et Delaunay/Qhull, vivent sous
`verification/gradients/`. Ils comparent explicitement P1, P2 ponctuel, P2
naïf sur moyennes et P2 conservatif par moments.

Les tests SGS rapides vérifient les invariants analytiques de Vreman, le rejet
des métriques de filtre invalides, l'annulation sur un état uniforme et
l'identité exacte du chemin `None`. Un champ d'extension vérifie aussi qu'une
viscosité Vreman non nulle resserre le pas explicite. Ils ne constituent pas
une validation LES : les MMS couplés, les budgets spectraux et les benchmarks
DNS 3D restent à construire.

`live_viewer_sampling_tests.cpp` vérifie sans SFML la grille écran des vecteurs
de vitesse : déterminisme, unicité des cellules sources, densité adaptative,
rayon borné dans les zones vides, appartenance point-polygone et dimensions
maximales évitant les chevauchements excessifs. Il vérifie aussi la
normalisation physique de `Cp`, le rejet d'une pression dynamique de référence
nulle et l'échelle fixe `[-1, 1]`, indépendante de l'image courante. La palette
structurelle von Mises est aussi verrouillée par ses couleurs extrêmes, sa
saturation et trois niveaux distincts. Le contrat des huit champs structurels,
leurs unités, leur caractère signé et la palette divergente sont testés sans
ouvrir de fenêtre.

`naca_high_angle_case_contract.sh` charge le script du cas sans lancer Gmsh ni
le solveur. Il impose l'acceptation exacte des huit champs fluides et des huit
champs structurels annoncés, ainsi que le rejet des noms qui ne sont pas exposés. Il se lance avec :

```sh
./tests/naca_high_angle_case_contract.sh
```

`vtk_writer_tests.cpp` vérifie que la sortie finale exporte le même coefficient
de pression physique lorsque l'état de référence est disponible, ainsi que les
champs bruts de gradient de densité et de vorticité fournis par le calcul. Il
contrôle aussi la présence des vecteurs nodaux structurels et la restitution
exacte de von Mises par cellule. Il
place aussi un contenu antérieur dans la cible et impose sa préservation après
un diagnostic non fini ou un échec d'installation, sans temporaire résiduel.

Les tests P2 reproduisent aussi le module du gradient d'une densité
quadratique et la vorticité positive `2 Omega` d'une rotation solide
anti-horaire. Les tests purs du visualiseur imposent le maximum global du
Schlieren bleu, l'échelle robuste et le contraste monotone de la variante
monochrome, puis les cinq couleurs de référence de la palette historique et la
compression `asinh` signée de la vorticité. Ils vérifient ses percentiles sur
`|omega|`, le centre nul, l'antisymétrie, la monotonie, la saturation et
l'invariance par permutation ou inversion des signes.

`mesh_quality_tests.cpp` utilise un triangle équilatéral, un ruban de
rectangles parfaitement orthogonal et un raccord volontairement déformé. Il
vérifie séparément qualité native, angles, non-orthogonalité, skewness,
expansion et alignements paroi/sillage, sans dépendre de Gmsh ni d'un grand
maillage historique.

`aerodynamic_loads_tests.cpp` vérifie les charges extraites des flux actifs :
une pression uniforme s'annule sur un contour fermé, une paroi isolée fixe le
signe et la projection `CD/CL` à incidence non nulle, et un cisaillement de
Couette linéaire reproduit exactement la traction visqueuse `mu du/dy`. Il
vérifie aussi que le retrait d'une pression uniforme de référence annule la
charge de chaque face séparément sans toucher la viscosité, et refuse une
référence invalide.
Sur un maillage triangulaire avec quatre conditions limites et viscosité SGS
active, il perturbe aussi toutes les composantes conservatives cellule par
cellule. Chaque résidu ou force de paroi modifié doit contenir la cellule
perturbée dans son stencil déclaré. La fixture exerce une dépendance du
limiteur au-delà du stencil P2 du propriétaire de la face.

`stationary_convergence_tests.cpp` vérifie la norme L2 surfacique du résidu
volumique et ses invariances géométrique et thermodynamique. Il impose qu'un
état uniforme soit accepté, qu'un champ non stationnaire atteigne explicitement
`maximum_steps`, et que des oscillations alternées de résidu ou de `CL/CD` ne
soient jamais confondues avec une convergence.

`optimization_objective_tests.cpp` isole le coût des objectifs : les essais
Armijo rejetés n'appellent que `value()`, deux essais infaisables déclenchent
un backtracking sans gradient et l'adaptateur historique ne réévalue pas un
point mémorisé. Il impose aussi l'identité bit à bit de la valeur retournée par
les deux chemins au point accepté ; une divergence d'un seul ULP est une erreur
de contrat et ne déclenche pas un backtracking. Le cas raide instrumenté effectue `7` appels de valeur et
seulement `2` appels avec gradient, contre `8` évaluations monolithiques avec
l'ancienne recherche. Il vérifie également le cache déterministe, des pas relatifs
distincts et une paramétrisation normalisée. Sur `exp(x)` et les pas
`epsilon`, `epsilon/2`, `epsilon/4`, les ordres observés sont environ `2.000`
au centre, `2.022/2.011` à la borne inférieure et `1.978/1.989` à la borne
supérieure.
Des régressions supplémentaires couvrent une perturbation arrondie autour de
`x=1e16`, une boîte de largeur `0.01` décalée à `1e12`, le signe binaire de
zéro dans le cache, l'éviction FIFO bornée et une frontière de faisabilité
implicite.

`gmsh_naca_runner_tests.cpp` vérifie sans lancer de processus les bornes des
paramètres et le tableau d'arguments exact transmis à Gmsh, y compris pour des
chemins contenant espaces et métacaractères de shell. Si CMake trouve Gmsh,
`gmsh_naca_integration_tests.cpp` génère deux profils distincts à résolution
fixe et impose 100 % de quadrilatères, les mêmes nombres, connectivités et tags,
une géométrie effectivement différente, le rapport d'un code retour non nul et
le refus d'écraser une sortie existante. Il verrouille aussi les `10 176` et
`40 704` cellules des deux raffinements ainsi que six points sentinelles de la
sortie verticale et du sillage horizontal du maillage initial. Un test séparé
génère d'abord la construction brute forte incidence à `+25°` et impose que le
centre du sillage ainsi que les quatre extrémités de sortie montent vers le
haut. Il génère ensuite la variante finale à `-25°` et compare chaque nœud à la
rotation analytique autour du quart de corde ; une autre déformation ne peut
donc pas passer silencieusement.

`naca_optimization_tests.cpp` fixe les transformations affines des trois
variables, la formule de l'objectif et les contrats NS/dossier/qualité. Il
verrouille les noms `_norm` des trois gradients écrits dans `result.csv` et
impose qu'un `/usr/bin/false` soit propagé et journalisé comme erreur
fatale sans incrémenter les candidats infaisables, tandis qu'un processus
réussi produisant un fichier importé invalide reste une infaisabilité
récupérable. Quand Gmsh est disponible,
`naca_optimization_integration_tests.cpp` audite d'abord
les huit coins et les six extrémités d'axes des bornes m/p/t au niveau `0.5` ;
une forme qui viole les seuils est explicitement classée infaisable. Il exécute
ensuite sept solves froids d'un pas pour le gradient initial : remaillage,
contrôle de qualité, NS visqueux, suivi stationnaire, charges du flux actif et
différences centrées. Il réutilise ce gradient mis en cache, exige ensuite un
vrai pas Armijo accepté et une baisse stricte de l'objectif CFD, puis contrôle
les artefacts de chaque évaluation froide. Le run de référence observé emploie
14 solves au total. Les seuils stationnaires volontairement lâches en font
uniquement un test de câblage ; il ne valide ni la convergence physique ni un
optimum.

`checkpoint_tests.cpp` impose un aller-retour binaire bit-à-bit du champ
conservatif, les empreintes strictes de maillage/configuration, le remplacement
atomique, le rejet des états non physiques et des fichiers tronqués ou
corrompus. Il capture aussi un checkpoint après un pas naturel, poursuit le
calcul original, puis vérifie que la reprise avec programme de farfield
temporel rejoint exactement les mêmes temps, pas et bits de solution.
Le record additionnel est soumis à des écritures antérieure, postérieure et
concurrentes : seul le plus grand temps, puis le plus grand pas à temps égal,
peut rester. Une incompatibilité ou corruption doit préserver l'ancien fichier.

`fem_linear_elasticity_tests.cpp` vérifie le noyau FEM indépendant : lois
constitutives stress/strain plans, matrice exacte du P1 oracle, enrichissement
P2 avec milieux partagés, modes rigides, reproduction d'un déplacement
quadratique, assemblage CSR déterministe, Dirichlet non nul et système CG
analytique. Une solution manufacturée sur quatre raffinements mesure des ordres
L2 `2.873/2.962` pour le déplacement et `1.975/1.998` pour la déformation. Les
rejets couvrent matériau, élément, topologie, CSR, modes rigides et matrice non
SPD ; cette campagne ne qualifie pas le quasi-incompressible ni la singularité
du `Clamp`.

`fluid_structure_coupling_tests.cpp` exerce le contrat conforme indépendamment
du solveur : appariement bijectif, distribution P2 `[1/6,2/3,1/6]`, conservation
de la résultante et du moment, variation analytique du moment sous translation,
puis rejet d'une interface décalée ou partielle. Il construit également un
cache de bijection, le réutilise sur un second chargement et refuse un ordre de
faces différent. Les forces restent par unité d'envergure.

`static_fsi_tests.cpp` vérifie l'orchestrateur préparé employé par la vue
couplée : carré triangulé, deux nœuds `Clamp`, interface exacte, deux images de
charge et champs non triviaux. Le doublement du chargement doit doubler
déplacement nodal, déplacement cellulaire affichable et von Mises, tandis que le second CG réutilise le déplacement
précédent. Ce test ne transforme pas la suite quasi-statique en validation
dynamique.

`solution_transfer_tests.cpp` vérifie le prolongement CFD grossier→fin : état
uniforme bit à bit, rejet d'une source non physique, conservation des quatre
moyennes et ordre L2 `2.000/2.000` sur une densité quadratique manufacturée.
Le test distingue les replis géométriques des replis de positivité ; il ne
revendique pas une conservation locale par intersection de cellules.

Lorsque Gmsh est disponible, `pde_gmsh_naca_structure_integration` exécute la
campagne `verification/naca_structure/run_validation.sh`. Elle génère les
variantes base/forte incidence aux niveaux 1 et 2. Pour chacune, elle contrôle
d'abord les `.geo` indépendants dans une tolérance de `5e-11`, puis dérive le
solide du MSH fluide et exige avec une tolérance nulle la même bijection de
nœuds et la même connectivité d'arêtes. Elle vérifie aussi le caractère
manifold, les éléments non dégénérés et la qualité triangulaire. Les oracles
exacts sont `122/244` nœuds et arêtes, `726/2 884` triangles, un écart nul et,
après cinq passes de lissage intérieur, les seuils de qualité documentés dans
`meshes/README.md`.
Cette preuve géométrique ne remplace ni une étude d'ordre FEM, ni une
qualification mécanique.

`pde_fsi_static_integration`, défini sous `verification/fsi_static`, exerce
ensuite la chaîne complète sans fixture lourde : fluide forte incidence r1 et
solide exact générés sous `mktemp`, checkpoint CFD après un seul pas à
`t=1e-7`, puis `pde_fsi` par défaut avec les épaisseurs 1 et 2. Le validateur
VTK Python standard impose les champs nodaux/cellulaires finis et non triviaux,
la force nodale exactement doublée et l'invariance des déplacements,
déformations et contraintes. Le test porte les labels `integration;fsi;gmsh`
et reste un smoke de câblage, pas un benchmark physique.

À terme, les tests resteront séparés en trois niveaux :

1. contrats unitaires rapides ;
2. vérification numérique avec solutions exactes/manufacturées ;
3. benchmarks physiques externes, plus lourds et non versionnés.

## Forme libre

`free_form_profile_tests.cpp` vérifie les déplacements indépendants sur les
deux faces du profil, le caractère normal, les ancrages, l'épaisseur et les
rejets et repères pour 3, 10, 24, 25 et 100 contrôles par côté. `free_form_output_tests.cpp`
contrôle le retour MSH, les tags, l'ordre du contour et le refus d'écrasement.
Le test d'intégration NACA vérifie également un cas à 10 variables, les
21 évaluations centrées, un pas Armijo et les journaux. Son unique pas CFD
par évaluation sert à tester l'orchestration et ne qualifie pas les forces.

## Volumes

Le groupe CTest `volume` contient la géométrie, la CFD, la mécanique 3D et
les tests d'optimisation sur une couche. Voir [le guide](../docs/VOLUME.md).

`volume_sampling_tests.cpp` compare l'état et le temps de chaque mesure à
une marche sans observation sur le même matériel. Il vérifie l'arrêt
anticipé, la mesure finale unique même hors période, le refus d'une période
nulle et la propagation des erreurs de l'observateur. Il exerce aussi le GPU
dans la compilation CUDA.

`volume_section_tests.cpp` reconstruit un pas SSP-RK2 depuis les résidus de
la section, puis compare le champ et les forces au calcul volumique. Sur
sept rectangles, il vérifie les dépendances de la coloration, la sélection
des parois et une dérivée directionnelle de force à état imposé.

Avec Gmsh, `pde_volume_adjoint_integration` et `pde_cuda_adjoint_integration`
utilisent un canal laminaire de 72 cellules. Le second demande la compilation
CUDA. Chaque test compare les trois dérivées et une direction du gradient
adjoint à des calculs stationnaires indépendants sur CPU, avec un écart relatif
maximal admis de 0,5 %. Le test impose aussi une baisse de l'objectif après
un pas d'Armijo en deux calculs directs, en réutilisant chaque état convergé
pour son gradient. Cette vérification porte sur le canal.

Le test `pde_cuda_linear_adjoint_integration` répète le contrôle du
canal avec la CFD et la résolution de l'adjoint sur GPU. Le test
`pde_cuda_adjoint_tests` compare le QR CUDA, GMRES sur CPU et une solution
connue sur une matrice non symétrique. Il contrôle aussi le second membre
nul, les données invalides et le rejet d'un système singulier incompatible.

## Contrôles sur GPU

`pde_cuda_smoke` vérifie le chargement des noyaux sur quatre prismes, un
pas SSP-RK2 et un système CSR 2 × 2. `pde_cuda_flow_tests` et
`pde_cuda_cg_tests` comparent les résultats CPU et CUDA sur des cas plus
larges. Ces trois exécutables exigent le préréglage `cuda` et une carte
compatible pour leur exécution. Le script de mesure n'est pas une cible CTest.

Les tests CUDA `pde_resident_geometry_tests` et `pde_resident_lbfgs_tests`
comparent le déplacement des nœuds, les métriques et les refus géométriques,
puis les propositions, acceptations et critères d'arrêt au CPU.
`python3 -B tests/test_view_free_form.py` contrôle les repères du visualiseur.

Le test du profil libre compare la matrice de lissage à une somme indépendante
sur le contour déformé et vérifie les 50 dérivées par différences centrées.
Le test CUDA de L-BFGS vérifie aussi la valeur totale et le gradient avec
un terme croisé, sans modifier la valeur aérodynamique de référence.

Le test L-BFGS résident vérifie la factorisation de la métrique, la direction
sur deux coefficients couplés, le raccourcissement d'un pas par Armijo et
la mise à jour quasi-Newton suivante par une référence analytique.
