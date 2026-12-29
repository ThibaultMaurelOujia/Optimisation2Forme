# Méthodes numériques actives

## Équations

Le vecteur conservatif 2D est

```text
U = [rho, rho*u, rho*v, rho*E].
```

L'opérateur actif discrétise

```text
dU/dt + div(F_c) = div(F_v)
```

pour un gaz parfait calorifiquement parfait. La viscosité dynamique et le
nombre de Prandtl sont constants. Avec `mu = 0`, le système se réduit aux
équations d'Euler.

## Discrétisation spatiale

- volumes finis cell-centered sur polygones linéaires ;
- une normale unitaire orientée par face ;
- gradients par reconstruction conservative quadratique P2 k-exacte ;
- reconstruction MUSCL aux centres de faces ;
- limiteur différentiable de Venkatakrishnan ;
- flux convectif HLLC avec vitesses d'onde de Davis ;
- repli Rusanov si l'état étoile HLLC est singulier ou non fini ;
- flux visqueux centré avec correction de gradient dans la direction reliant
  les centres ;
- loi de Stokes et conduction de Fourier, avec
  `k = mu * cp / Pr`.

### Gradient quadratique k-exact

Les inconnues sont des moyennes conservatives de cellule. Elles ne sont jamais
assimilées à des valeurs ponctuelles aux centroïdes pour construire le
gradient. Chaque cellule stocke les moments centraux surfaciques moyens
`Mxx`, `Mxy`, `Myy`.

Dans le cas particulier d'une normalisation isotrope de longueur `s`, pour une
cellule cible `i` et une voisine `j`, une ligne de la matrice P2 vaut

```text
[ dx/s,
  dy/s,
  (dx² + Mxx_j - Mxx_i)/(2 s²),
  (dx dy + Mxy_j - Mxy_i)/s²,
  (dy² + Myy_j - Myy_i)/(2 s²) ].
```

Le code de production utilise la généralisation affine `z = T (x - xc)` : les
déplacements et les tenseurs de moments sont tous transformés, puis le gradient
physique est récupéré par `grad_x = transpose(T) grad_z`. Le second membre reste
`Ubar_j - Ubar_i`. Cette différence de moments est
indispensable pour reproduire les moyennes de tout polynôme quadratique. Un
fit P2 naïf de `Ubar` aux centroïdes n'a pas cette propriété et peut ne donner
qu'un gradient d'ordre un.

Le stencil est construit par anneaux d'adjacence de faces, vise 15 voisines et
peut croître jusqu'à 48. Les candidates sont triées d'abord par anneau, puis
par distance et identifiant. Le nuage local est normalisé par une
transformation affine issue de sa covariance : cette opération blanchit les
directions très étirées des couches proches paroi. Les colonnes sont ensuite
équilibrées et le système pondéré par la distance affine est factorisé par QR
de Householder avec pivotage de colonnes. Un rang insuffisant provoque un refus
explicite ; il n'existe pas de repli P1 silencieux pour un stencil géométrique
mal défini.

Sur un maillage fixe, les poids de déconvolution et de gradient sont
pré-calculés en CSR. Une évaluation temporelle est donc seulement une somme
pondérée contiguë par composante. L'opérateur retourne simultanément `U(xc)`
et `grad(U)(xc)`. Les primitives centrales sont calculées depuis `U(xc)` et
leurs gradients par la jacobienne analytique conservative-vers-primitive.

La campagne indépendante sous `verification/gradients/` observe un ordre L2
de `1.997` sur triangulations de Delaunay perturbées avec vraies moyennes de
cellule. Le test C++ sur champ cubique et triangles perturbés observe `2.000`
sur le domaine complet et `1.965` en ne conservant que les cellules touchant
une frontière. La reproduction de P2 est à l'arrondi près.

Cela qualifie le gradient non limité sur ces familles lisses. Cela ne prouve
pas encore l'ordre global du solveur compressible : le vortex isentropique,
les flux, les conditions limites et les termes visqueux complets restent à
qualifier ensemble. La reconstruction MUSCL de face reste linéaire et d'ordre
nominal deux ; un gradient P2 ne la transforme pas en schéma d'ordre trois.
Près d'un choc ou d'un extremum, le limiteur réduit localement l'ordre.

### Bords géométriques et parois

Une cellule de bord utilise un stencil P2 unilatéral. Les voisines sont
atteintes uniquement par adjacence de faces intérieures : un stencil situé sur
l'extrados ne peut donc pas traverser directement la paroi. Une seconde
contrainte rejette toute candidate située au-delà du demi-espace fluide de la
facette de bord cible. Elle empêche notamment le stencil de contourner un bord
de fuite vif pour atteindre l'autre branche du profil. Les anneaux sont
élargis jusqu'au rang requis et la normalisation affine traite l'anisotropie de
la couche proche paroi. On ne repasse pas systématiquement à l'ordre un au
bord.

Deux preuves couvrent ce mécanisme géométrique : le test C++ d'ordre inclut les
cellules du bord carré, et les monômes P2 sont reproduits sur les 147 cellules
de paroi Airfoil du maillage NACA avec une erreur maximale de `1.54e-13`.
L'audit des branches du profil ne trouve aucun croisement de stencil, y compris
au bord de fuite. Sur ce maillage, les 7 215 stencils utilisent tous 15
voisines et l'indicateur QR maximal vaut `3.145` après normalisation affine,
contre environ `9.2e9` avant correction. Le cas NACA de 443 pas à CFL `0.4`
s'exécute sans repli P2.

La condition physique est appliquée séparément au centre de face. Une paroi
emploie directement le flux inviscide exact `[0, p nx, p ny, 0]`; l'état
fantôme réfléchi ne sert plus qu'aux termes diffusifs. Pour une paroi visqueuse
adiabatique non glissante, cet état et la correction directionnelle sont
présents, mais leur ordre global sur profil courbe n'est pas encore qualifié
par Couette, couche limite et solution manufacturée. Une reconstruction
contrainte par la valeur de paroi pourra remplacer ce traitement si ces
vérifications l'exigent.

Si la déconvolution P2 d'un état pourtant moyen-physique donne un centre non
physique, cette cellule revient explicitement à sa moyenne et à un gradient
nul. Chaque occurrence est comptée dans `RunStatistics` et signalée par la
CLI. C'est un repli local de robustesse, donc une perte locale d'ordre, jamais
un plancher silencieux.

### Pourquoi le gradient reste P2 pour ce jalon

En deux dimensions, P2 laisse cinq coefficients à déterminer après imposition
de la moyenne centrale ; P3 en laisserait neuf. P3 exigerait donc des stencils
plus grands, davantage de mémoire et une qualification plus difficile aux
bords, sans élever l'ordre du solveur actuel : les traces MUSCL, la quadrature
de face et SSP-RK2 restent d'ordre nominal deux. P2 est donc le choix cohérent
pour le jalon Navier--Stokes d'ordre deux.

P3 ne deviendra pertinent qu'avec une montée en ordre de toute la chaîne :
reconstruction et quadrature des flux, traces de frontière contraintes,
intégration temporelle d'ordre au moins trois, limitation/positivité et
nouvelle campagne de convergence. Il pourra alors être ajouté comme opérateur
distinct, sans remplacer le P2 vérifié.

### Diagnostics différentiels

Le Schlieren synthétique actif part de la grandeur physique brute

```text
g_rho = sqrt((d rho/dx)^2 + (d rho/dy)^2).
```

La vorticité plane suit la convention

```text
omega_z = dv/dx - du/dy.
```

Les deux champs emploient les gradients primitifs P2 non limités et le même
repli central explicite que la reconstruction. Ils sont observateurs : ils ne
modifient ni le limiteur, ni le résidu, ni le pas de temps. Le VTK conserve les
valeurs brutes. Les palettes et contrastes ne sont que des choix d'affichage.

Pour la vue temps réel de la vorticité, les magnitudes triées définissent

```text
s = max(q90(|omega_z|), q99,5(|omega_z|) / 256),
L = q99,5(|omega_z|),
z = clamp(asinh(omega_z/s) / asinh(L/s), -1, 1).
```

La coordonnée de palette vaut `(z+1)/2` : le signe est conservé, zéro reste au
centre et l'échelle est indépendante du déséquilibre entre populations
positive et négative. Au plus `0,5 %` des magnitudes sont saturées hors
égalité au percentile. Un champ identiquement nul reste au centre. Cette
compression ne lisse pas les cellules et ne change jamais `omega_z` dans le
solveur ou le VTK. À faible Mach, `g_rho` peut être très petit même dans un
écoulement séparé ; la vorticité et le frottement pariétal seront alors des
diagnostics plus directs du décrochage.

### Projection initiale

La condition initiale primitive est convertie puis projetée en moyenne
conservative par une quadrature triangulaire de Dunavant à sept points, exacte
jusqu'au degré cinq. Les polygones sont intégrés par un éventail signé autour
du centroïde. L'état temporel conserve ainsi le même contrat de moyenne FV dès
`t = 0`.

### Fermeture sous-maille Vreman

La fermeture SGS est optionnelle et désactivée par défaut. Le mode `None`
conserve exactement le chemin Navier–Stokes laminaire. Le mode `Vreman` est une
première implémentation de vérification ; sa présence ne qualifie pas encore le
solveur pour une LES physique.

Les variables résolues sont interprétées comme des variables filtrées au sens de
Favre :

```text
U_LES = [rho_bar, rho_bar*u_tilde, rho_bar*v_tilde, rho_bar*E_res].
```

L'énergie SGS et la trace de la contrainte sous-maille sont négligées dans
cette première fermeture. L'équation d'état emploie donc
`E_res = cv*T_tilde + |u_tilde|²/2`. Cette approximation, ainsi que les termes
de pression-dilatation, diffusion visqueuse sous-maille et transport de
l'énergie SGS omis, limite le modèle aux écoulements sans choc de
compressibilité faible ou modérée.

Le filtre de grille implicite est la moyenne top-hat de chaque cellule. Son
tenseur de largeur au carré est identifié aux moments géométriques par

```text
G = 12 * [[Mxx, Mxy], [Mxy, Myy]].
```

Cette définition retrouve `diag(dx², dy²)` pour une cellule rectangulaire.
Avec `A_ij = d(u_tilde_i)/dx_j`, le modèle calcule

```text
beta = A * G * transpose(A)
B_beta = beta_11*beta_22 - beta_12²
nu_t = Cv * sqrt(B_beta / (A:A)).
```

`nu_t` vaut zéro si `A:A` est nul. Le coefficient par défaut est `Cv = 0.07`.
Une métrique non finie, non positive ou non définie positive est invalide ; un
petit invariant `B_beta` négatif uniquement par arrondi est ramené à zéro.
Aucun plafonnement de viscosité turbulente n'est appliqué.

La viscosité dynamique SGS est `mu_t = rho_bar * nu_t`. Les gradients de
vitesse utilisés par Vreman sont les gradients primitifs P2 non limités. La
contrainte et la conductivité effectives sont

```text
sigma_eff = 2 * (mu + mu_t) * dev(S_tilde)
k_eff = cp * (mu / Pr + mu_t / Pr_t),
```

avec la déviatorisation tridimensionnelle de Stokes, donc le facteur `1/3`
même pour un calcul plan. Le nombre de Prandtl turbulent par défaut vaut
`Pr_t = 0.7`. Le flux d'énergie diffusif est

```text
u_tilde . (sigma_eff . n) + k_eff * grad(T_tilde) . n.
```

Une face intérieure emploie la moyenne arithmétique des deux `mu_t`, ce qui
donne un flux SGS unique et conservatif. Une face `Extrapolation` conserve la
valeur de sa cellule propriétaire. Le flux SGS est nul aux parois glissantes ou
non glissantes et aux frontières imposées `Farfield`/`SupersonicInlet`. Aucun
inflow turbulent ni modèle de paroi n'est actuellement disponible.

Le pas explicite inclut la plus grande des diffusivités de quantité de
mouvement et d'énergie :

```text
chi = max((4/3) * (mu + mu_t) / rho,
          gamma * (mu / Pr + mu_t / Pr_t) / rho).
```

Cette valeur entre dans la pénalisation diffusive géométrique déjà utilisée
par l'estimation CFL. Sa constante reste à calibrer sur des problèmes de
diffusion et des cas visqueux exacts.

L'interface de simulation refuse d'activer Vreman avec une viscosité
moléculaire nulle : une LES résout les équations de Navier--Stokes filtrées,
pas un modèle turbulent ajouté à Euler. Le lancement expose `--sgs-model
vreman`, `--vreman-coefficient` et `--turbulent-prandtl`. Il rapporte le nombre
maximal de cellules actives, les maxima et moyenne surfacique de `nu_t`, le
maximum de `mu_t`, le rapport maximal `mu_t/mu` et la dissipation SGS intégrée.
Ces diagnostics ne sont jamais plafonnés silencieusement.

Les tests actifs couvrent gradient nul, cisaillement de rang un, extension
plane, rotation simultanée de `A` et `G`, homothétie du filtre, refus d'une
métrique singulière, état uniforme, identité bit à bit du mode `None`,
dissipation positive et resserrement effectif du pas diffusif.

Le modèle de Vreman est une fermeture dissipative construite pour la cascade
tridimensionnelle. Un calcul strictement 2D ne possède ni étirement
tourbillonnaire ni la même cascade d'énergie. Les tests 2D peuvent donc prouver
les invariants algébriques, la conservation et l'ordre de discrétisation, mais
jamais qualifier physiquement une LES. Une qualification exigera au minimum un
solveur 3D, des conditions périodiques, un flux convectif à dissipation
numérique quantifiée et des comparaisons DNS de turbulence homogène puis de
canal turbulent. Sur le schéma HLLC/limiteur actuel, la dissipation numérique
peut masquer ou doubler la dissipation SGS.

Références primaires :

- A. W. Vreman, *An Eddy-Viscosity Subgrid-Scale Model for Turbulent Shear
  Flow: Algebraic Theory and Applications*, Physics of Fluids 16, 2004, DOI
  `10.1063/1.1785131` ;
- P. Moin, K. Squires, W. Cabot et S. Lee, *A Dynamic Subgrid-Scale Model for
  Compressible Turbulence and Scalar Transport*, Physics of Fluids A 3, 1991,
  DOI `10.1063/1.858164` ;
- R. H. Kraichnan, *Eddy Viscosity in Two and Three Dimensions*, Journal of
  the Atmospheric Sciences 33, 1976, DOI
  `10.1175/1520-0469(1976)033<1521:EVITAT>2.0.CO;2` ;
- S. Ghosal, *An Analysis of Numerical Errors in Large-Eddy Simulations of
  Turbulence*, JCP 125, 1996, DOI `10.1006/jcph.1996.0088`.

### Références de formulation

- T. J. Barth et P. O. Frederickson, *Higher Order Solution of the Euler
  Equations on Unstructured Grids Using Quadratic Reconstruction*, AIAA
  90-0013, DOI `10.2514/6.1990-13` ;
- C. Ollivier-Gooch, A. Nejat et K. Michalak, *Obtaining and Verifying
  High-Order Unstructured Finite Volume Solutions to the Euler Equations*,
  AIAA Journal 47(9), 2009, DOI `10.2514/1.40585` ;
- H. Liu et X. Jiao, *WLS-ENO: Weighted-Least-Squares Based Essentially
  Non-Oscillatory Schemes for Finite Volume Methods on Unstructured Meshes*,
  JCP 314, 2016, DOI `10.1016/j.jcp.2016.03.039` ;
- A. Syrakos et al., *A critical analysis of some popular methods for the
  discretisation of the gradient operator in finite volume methods*, Physics
  of Fluids 29, 2017, DOI `10.1063/1.4997682`.

Ces références définissent le cadre k-exact, la conservation des moyennes,
les moments géométriques et l'emploi d'une factorisation QR/SVD. Les variantes
ENO/WENO dépendant de la solution ne sont pas encore actives.

## Élasticité linéaire FEM 2D

Le premier backend éléments finis actif résout l'équilibre statique d'un
matériau homogène, isotrope et linéaire en petites déformations. Le déplacement
nodal est `u = [u_x, u_y]` et la convention de Voigt emploie l'allongement de
cisaillement ingénieur :

```text
epsilon = [du_x/dx,
           du_y/dy,
           du_x/dy + du_y/dx].
```

Pour les contraintes planes, la matrice constitutive est

```text
D = E/(1-nu^2) * [[1,  nu, 0],
                  [nu, 1,  0],
                  [0,  0,  (1-nu)/2]].
```

Pour les déformations planes, elle vaut

```text
D = E/((1+nu)(1-2nu)) * [[1-nu, nu,   0],
                          [nu,   1-nu, 0],
                          [0,    0,    (1-2nu)/2]].
```

Le coefficient de cisaillement `D33` est donc le module `G`; aucun facteur
deux supplémentaire n'est appliqué à `gamma_xy`.

Le chemin structurel de production emploie un triangle de Lagrange P2 à six
nœuds. Le MSH d'entrée reste une triangulation géométrique linéaire : chaque
arête topologique unique reçoit exactement un nœud de milieu partagé, sans
déplacer les trois sommets. Cette géométrie P2 droite reproduit donc exactement
l'interface FV polygonale ; les arêtes courbes ne sont pas encore actives.

Avec les coordonnées barycentriques `L1,L2,L3`, les fonctions de forme sont

```text
N1=L1(2L1-1), N2=L2(2L2-1), N3=L3(2L3-1),
N4=4L1L2,      N5=4L2L3,      N6=4L3L1.
```

La géométrie étant affine, le jacobien est constant, `B` est linéaire dans
l'élément et une quadrature triangulaire à trois points de degré deux intègre
exactement la rigidité

```text
K_e = t integral_A B^T D B dA,
```

où `t` est l'épaisseur hors plan. L'ordre local entrelace les douze degrés de
liberté `[ux1,uy1,...,ux6,uy6]`, tandis que le vecteur global reste SoA : tous
les `ux`, puis tous les `uy`. Le scatter réalise explicitement cette
conversion. Le backend P1/CST reste disponible comme oracle de régression,
mais `StaticFsiProblem`, `pde_fsi` et la vue couplée assemblent le P2.

Un chargement volumique nodal cohérent est intégré par la règle de Dunavant à
sept points de degré cinq. Une force de face FV constante sur une arête est
distribuée selon les poids P2 exacts `[1/6, 2/3, 1/6]` aux deux extrémités et
au milieu ; cette règle conserve résultante et moment.

Le motif global complet est assemblé en CSR déterministe, avec colonnes
strictement croissantes. Les contraintes de Dirichlet sont appliquées en lot
par élimination symétrique ; la diagonale originale de chaque degré imposé est
conservée comme échelle. Avant cette élimination, le code vérifie que les
contraintes suppriment les trois mouvements rigides de chaque composante
connexe.

Le système symétrique défini positif contraint est résolu par gradient conjugué
préconditionné par la diagonale de Jacobi. Le produit matrice-vecteur CSR est
parallèle sur les grands systèmes, tandis que les réductions du CG restent
séquentielles dans un ordre fixe. Une diagonale non positive, une asymétrie,
une courbure non positive ou une valeur non finie est refusée. Le résidu vrai
est recalculé avant de déclarer la convergence et l'épuisement du nombre
maximal d'itérations possède un statut distinct. La
tolérance relative par défaut est `1e-9` : sur le NACA P2 r2 à forte incidence,
`1e-10` stagne au plancher numérique du système conditionné, tandis que `1e-9`
atteint un résidu vrai `8.99004e-7` en 1 685 itérations sans variation visible
du déplacement ou de von Mises par rapport à `1e-8`. Le résultat publie aussi
les normes initiale, finale et cible afin qu'un échec ne soit jamais masqué par
un arrondi décimal.

Le post-traitement évalue les déformations et contraintes P2 au centroïde de
chaque triangle pour les champs cellulaires VTK ; elles varient linéairement
dans l'élément et ne sont donc pas déclarées constantes. Le VTK écrit la
topologie quadratique native à six nœuds (`VTK_QUADRATIC_TRIANGLE=22`). Pour
von Mises, `sigma_z=0` en contraintes planes et
`sigma_z=nu(sigma_x+sigma_y)` en déformations planes.

Les preuves couvrent les deux matrices `D`, le P1 oracle, les modes rigides P2,
la reproduction exacte d'un déplacement quadratique et une solution
manufacturée d'élasticité sur quatre maillages. Les ordres L2 observés sont
`2.873/2.962` pour le déplacement et `1.975/1.998` pour la déformation : les
cibles P2 `O(h^3)` et `O(h^2)` sont donc atteintes sur ce cas lisse. Cette
preuve ne qualifie pas les singularités du `Clamp` NACA ni les contraintes
maximales d'une aile.

Le backend refuse les quadrilatères et ne fournit pas encore traction de
Neumann générique, masse, dynamique, matériau hétérogène, grandes déformations
ou plasticité. Le chargement volumique constant est présent dans l'API P2,
mais pas encore exposé par la CLI. Le verrouillage volumique de la formulation
en déplacement près de `nu=0.5` reste une limite explicite. Les arêtes courbes
exigeront une géométrie isoparamétrique, une quadrature adaptée et une nouvelle
campagne d'ordre sans relâcher la conformité avec le fluide.

Une coupe plane n'a que deux déplacements et ne porte aucune cinématique
d'envergure : elle ne peut donc pas calculer la torsion réelle d'une aile. Le
chemin retenu après ce P2 2D est un continuum 3D quadratique comme oracle local,
puis une coque de Reissner–Mindlin sans verrouillage pour l'efficacité sur une
aile mince. Une poutre de Timoshenko servira de modèle réduit pour les efforts
globaux, jamais d'oracle des contraintes locales.

## Transfert statique CFD → FEM

Le couplage actif part de `WallFaceLoad`, c'est-à-dire la force intégrée de
chaque face de paroi produite par le flux volumes finis réellement utilisé par
le résidu. Il n'existe pas de seconde reconstruction de pression ou de
contrainte réservée à la structure.

Dans `pde_fsi`, la pression uniforme de référence est retirée par défaut :

```text
F_face = ((p - p_ref) n - tau.n) * longueur_face,
p_ref = p_inf du checkpoint par défaut.
```

Cette convention représente une section déjà équilibrée à la pression
ambiante. `--pressure-reference <Pa>` fixe une autre référence et
`--absolute-pressure` impose `p_ref=0`; les deux options sont mutuellement
exclusives. La composante visqueuse n'est jamais modifiée par ce choix.

Le transfert exige une interface conforme et bijective arête par arête, à une
tolérance géométrique explicite. Une arête absente, dupliquée, décalée ou non
chargée provoque un refus. Pour une arête structurelle P2 appariée, la force
intégrée est répartie avec les poids consistants `[1/6,2/3,1/6]` sur ses deux
extrémités et son milieu. Cette règle conserve la résultante et le moment au
même point de référence à l'arrondi près. La bijection peut être construite une
fois puis réutilisée pour une suite de charges dont l'ordre déterministe des
faces reste identique.

Les efforts CFD 2D sont exprimés par unité d'envergure `[N/m]`. Le transfert
géométrique conserve cette unité ; l'orchestrateur multiplie ensuite toutes
les forces nodales par l'épaisseur `t` pour former le second membre de la
tranche FEM `[N]`. Comme la rigidité contient aussi `t`, une mise à l'échelle
cohérente de l'épaisseur laisse le déplacement et la contrainte inchangés dans
ce modèle bidimensionnel homogène. Un smoke avec `t=1` puis `t=2` vérifie que
les forces nodales doublent tandis que déplacement et von Mises restent
inchangés à la précision affichée.

Les tests imposent la conservation force/moment, le rejet d'interfaces
partielles ou décalées et la variation analytique du moment sous translation.
La campagne Gmsh base/forte incidence aux raffinements 1 et 2 vérifie en plus
la conformité géométrique du contour NACA. Le chemin reste statique, à sens
unique et évalué sur la géométrie fluide non déformée : aucun transfert de
déplacement, ALE, point fixe d'interface, relaxation, dynamique ou modèle non
linéaire n'est actif.

La vue couplée applique exactement ce même problème statique aux seuls pas
affichés. La matrice contrainte et l'interface restent fixes, et le CG emploie
le déplacement de l'image précédente comme estimation initiale. La suite du
champ structurel sélectionné est donc un diagnostic quasi-statique des charges CFD
instantanées ; elle n'introduit aucune dérivée temporelle, inertie ou rétroaction
structurelle. La tolérance et le plafond du CG de cette vue sont exposés par les
options `--live-solid-cg-*`.

## Exécution parallèle

OpenMP ne définit aucun nouveau schéma numérique. La reconstruction, le
limiteur, les diagnostics et les mises à jour SSP-RK2 sont distribués par
cellule. Les noyaux dont le coût varie selon la taille du stencil ou le type de
face emploient un ordonnancement dynamique par paquets fixes ; l'ordre des
opérations à l'intérieur d'une face ou d'une cellule reste inchangé. Le pas
stable calcule chaque contribution cellulaire dans l'ordre CSR d'origine, puis
effectue seulement une réduction globale `min`.

Le résidu évite toute accumulation atomique. Une première boucle évalue une
seule fois le flux intégré de chaque face et le range à son identifiant compact.
Une seconde boucle donne une cellule à un seul thread et somme ses faces dans
l'ordre croissant déjà défini par `cell_faces` : signe négatif pour le
propriétaire, positif pour la voisine. La conservation reste donc fondée sur
une même valeur de face avec deux signes opposés, et non sur deux évaluations
flottantes indépendantes. Une exception rencontrée pendant une boucle OpenMP
est mémorisée puis propagée après la région ; elle ne traverse jamais le
runtime parallèle.

Les gradients P2 des quatre variables conservatives sont évalués dans une seule
région parallèle. Avec MSVC, chaque thread traite les quatre composantes
d'une même cellule avant de passer à la suivante. Cet ordonnancement évite
la directive `collapse(2)` indisponible sur le compilateur testé et préserve
l'ordre des sommes sur les voisins. Avec Vreman, le calcul
du pas stable prépare déjà reconstruction et viscosité SGS ; le premier résidu
SSP-RK2 du même état consomme ces tableaux sans les recalculer. Cette
réutilisation est refusée si l'état transmis n'est pas exactement celui qui a
été préparé.

En FEM, le produit matrice-vecteur CSR est distribué par ligne lorsque la
dimension atteint 4 096. L'ordre de somme d'une ligne, les produits scalaires,
les normes et les mises à jour du gradient conjugué restent séquentiels. Ce
choix ne change pas la trajectoire du CG. Sur le NACA r2 à 12 026 inconnues,
paralléliser aussi les réductions et mises à jour a augmenté le temps mesuré de
`0.79 s` à `0.84 s` à six threads ; cette variante n'est donc pas active.

Le nombre de threads relève de l'exécution, pas de la configuration physique
d'un checkpoint. À maillage et configuration identiques, le test OpenMP actif
exige une solution bit à bit identique après trois pas Navier–Stokes/Vreman à
un, quatre, six et huit threads. Les autres suites CTest fixent un thread et restent
les oracles de validation numérique.

## Temps

SSP-RK2 explicite est utilisé. Le pas global vaut le minimum cellule par
cellule d'une estimation convective à laquelle s'ajoute une pénalisation
visqueuse. Cette estimation est conservatrice mais doit encore être calibrée
sur les cas visqueux de référence.

L'état de référence des frontières peut dépendre du temps. Une fonction de
référence est évaluée exactement à `t_n` puis `t_n + dt`, aux deux étages de
SSP-RK2, sans évaluation cachée supplémentaire. La CLI expose une rampe
quintique de vitesse avec `--startup-time`; l'état intermédiaire conserve
l'entropie et l'enthalpie totale de la cible. Cette rampe lisse l'imposition,
mais le domaine initial au repos doit encore être traversé par les ondes : un
calcul arrêté juste après la rampe n'est pas un état stationnaire.

Le solveur conserve le temps physique et le nombre de pas acceptés avec le
champ. Après `restore`, les deux évaluations d'un pas SSP-RK2 restent donc aux
temps absolus `t_n` et `t_n + dt`. Un checkpoint actif est pris seulement à la
fin d'un pas accepté : ni les tableaux d'étage, ni le résidu ne sont des états
persistants. Avec le même maillage, la même configuration, le même binaire et
le même choix de threads, une reprise capturée au milieu d'un calcul reproduit
bit à bit la continuation non interrompue. Le cas de reproductibilité OpenMP
couvre en plus l'identité bit à bit entre un, quatre, six et huit threads pour sa
trajectoire fixée.

Arrêter volontairement un premier segment à un temps arbitraire peut tronquer
son dernier pas CFL. Cette trajectoire segmentée demeure valide, mais elle
n'est pas tenue d'être identique à une exécution longue dont aucun pas naturel
ne tombait à cet instant.

### Prolongement grossier vers fin

`pde_transfer_checkpoint` construit une condition initiale fine depuis un
checkpoint grossier autonome. Pour chaque centroïde cible, un localisateur
déterministe cherche d'abord la cellule source qui le contient. Il évalue
ensuite la reconstruction linéaire issue du gradient conservatif quadratique
k-exact des moyennes de cellule. Un léger écart des deux approximations
polygonales du même profil peut employer la cellule source la plus proche ; ce
repli est compté et affiché.

Le prolongement préserve un état uniforme bit à bit. Pour un champ général, une
correction constante par composante impose sur le maillage cible les quatre
mêmes moyennes conservatives globales que sur le maillage source. Lorsque les
deux domaines ont la même aire, cela conserve aussi leurs intégrales ; lorsque
les polygones de bord diffèrent légèrement entre r1 et r2, le contrat porte
explicitement sur les moyennes, et l'aire des deux domaines est rapportée.
Il ne s'agit donc pas encore d'un remap conservatif local par intersections de
cellules.

Chaque état source non physique est refusé. Une reconstruction cible non
physique revient localement à la moyenne de sa cellule donneuse ; après la
correction globale, les fluctuations autour de la moyenne cible peuvent être
contractées par dichotomie jusqu'à retrouver densité et pression positives,
sans modifier les moyennes. Le nombre de replis, le facteur de contraction et
l'erreur conservative finale sont exposés ; aucun plancher silencieux n'est
appliqué.

Sur les familles triangulaires `8/16/32`, un champ de densité quadratique
manufacturé donne des ordres L2 `2.000/2.000`. Les smokes NACA base et forte
incidence transfèrent `10 176 -> 40 704` cellules sans repli géométrique ou
physique, avec un facteur de positivité `1` et une erreur relative maximale des
moyennes `1.11e-14/1.24e-14`. Le temps, le nombre de pas, le gaz et le manifest
sont conservés dans le checkpoint fin, puis le restart strict reprend sur r2.

## Conditions limites actives

- `Farfield` : invariants de Riemann normaux pour un farfield caractéristique ;
- `SupersonicInlet` : état imposé ;
- `Extrapolation` : état intérieur recopié ;
- `SlipWall` : flux inviscide exact `[0, p nx, p ny, 0]` ;
- `AdiabaticNoSlipWall` : réflexion des deux composantes de vitesse et
  température fantôme égale pour les termes diffusifs, avec le même flux
  inviscide exact.

Pour `Farfield`, une sortie supersonique reprend entièrement l'intérieur et une
entrée supersonique impose entièrement la référence. En régime subsonique,
`R+ = u_n + 2a/(gamma-1)` provient de l'intérieur et
`R- = u_n - 2a/(gamma-1)` de la référence. L'entropie et la vitesse
tangentielle proviennent du côté amont déterminé par la vitesse normale
reconstruite à la frontière. L'état obtenu est passé au flux HLLC.

Cette construction locale est caractéristique, mais son taux de réflexion
n'est pas encore mesuré sur un paquet d'ondes. Elle ne remplace pas une
condition non réfléchissante multidimensionnelle qualifiée. L'extrapolation
n'impose pas une pression de sortie.

À une paroi inviscide, l'ancien problème de Riemann avec état réfléchi a été
remplacé par le flux analytique de paroi. Cela garantit exactement l'absence de
flux de masse et d'énergie, sans dépendre de l'estimation des vitesses d'onde
HLLC. La pression de face reste issue de la reconstruction intérieure.

### Charges aérodynamiques de paroi

Les normales de bord sortent de la cellule fluide. L'opérateur factorise une
seule évaluation de face, consommée à la fois par le résidu et par l'intégrale
de charge. Pour une paroi, son flux de quantité de mouvement est

```text
f_mur = p n - tau . n.
```

Il s'agit de la force du fluide sur le solide, par unité d'envergure. La force
de pression intègre `p n` et la force visqueuse intègre `-tau.n`; leur somme
est donc exactement la quantité de mouvement du flux actif. La pression est
celle de l'état MUSCL intérieur, avec le même repli physique que le résidu, et
la contrainte est celle du même gradient corrigé et de la même viscosité. Il
n'existe pas de seconde reconstruction réservée aux forces.

Pour une vitesse amont `U_inf`, les directions sont

```text
d = U_inf / |U_inf|,
l = (-d_y, d_x),
CD = F.d / (q_inf c),
CL = F.l / (q_inf c),
q_inf = rho_inf |U_inf|^2 / 2.
```

La longueur `c` est explicite et strictement positive. Une vitesse de
référence nulle ou une sélection sans face de paroi est refusée. Les tags de
bord peuvent restreindre l'intégrale à un profil précis ; sans tag demandé,
toutes les conditions `SlipWall` et `AdiabaticNoSlipWall` sont intégrées.

Les oracles actifs prouvent l'annulation de la pression uniforme sur un
contour fermé, la convention de signe et la rotation du repère à incidence
non nulle, ainsi que la traction `mu du/dy` d'un Couette linéaire. Ils ne
constituent pas encore une convergence aérodynamique NACA : l'arrêt direct et
son histoire sont disponibles, mais doivent encore être exécutés sur plusieurs
maillages de profil jusqu'aux seuils publiés.

### Résidu et arrêt stationnaires

L'opérateur spatial retourne, pour la composante conservative `k` et la
cellule `i`, le résidu intégré `R_ik = d(U_ik A_i)/dt`. Le résidu volumique est

```text
r_ik = R_ik / A_i.
```

Sa norme L2 discrète conserve l'aire comme mesure :

```text
||r_k||_A = sqrt(sum_i A_i r_ik^2 / sum_i A_i).
```

Avec `a_inf=sqrt(gamma p_inf/rho_inf)`, le temps caractéristique retenu est
`t_ref=L_ref/a_inf`. Les quatre échelles conservatives sont

```text
U_ref = [rho_inf,
         rho_inf a_inf,
         rho_inf a_inf,
         rho_inf a_inf^2],
Rhat_k = t_ref ||r_k||_A / U_ref_k.
```

Cette définition est invariante sous homothétie cohérente de la géométrie et
sous multiplication commune de `rho_inf`, `p_inf` et du résidu. Elle est
évaluée sur le champ courant, sans réutiliser un résidu d'étage SSP-RK2.

Une mesure échantillonnée contient les quatre `Rhat_k`, `CL`, `CD`, le temps et
le nombre absolu de pas acceptés. La convergence n'est acquise qu'après une
fenêtre complète de `N>=2` mesures telle que :

```text
max_k Rhat_k <= epsilon_R               pour chaque mesure,
max(CL) - min(CL) <= epsilon_CL         sur la fenêtre,
max(CD) - min(CD) <= epsilon_CD         sur la fenêtre.
```

Un résidu ou une force oscillante ne peut donc pas être accepté sur un minimum
instantané. Les tests emploient aussi explicitement des signaux alternés. Le
pas d'échantillonnage doit rester assez court pour éviter l'aliasing d'une
oscillation physique. `run_until_stationary` retourne l'historique complet et
le statut `converged` ou `maximum_steps_reached`; le second n'est pas une
évaluation aérodynamique convergée et doit invalider un objectif
d'optimisation.

### Linéarisation pour l'adjoint stationnaire

L'adjoint utilise les mêmes moyennes conservatives que le solveur direct.
Son état est `u_k = U_k / U_ref_k` et son résidu intégré est
`r_ik = R_ik / (a_inf L_ref U_ref_k)`. Cette normalisation est indépendante
de la forme, puisque les références amont et la corde de référence sont
fixées. Elle s'applique aussi aux résidus sur les maillages perturbés.
Les colonnes de la jacobienne `A = ∂r/∂u` sont approchées par différences
finies centrées de l'opérateur complet sur le maillage de référence. Le pas
physique nominal vaut `h max(U_ref_k, |U_ik|)`, avec `h = 6e-6` pour le
solveur plan historique et `h = 1e-7` au premier essai en monocouche. Le calcul
réduit le pas si nécessaire pour conserver densité et pression positives
des deux côtés. L'option `--fd-step` règle séparément la perturbation de forme.

Le contrôle directionnel perturbe toutes les composantes adimensionnées
simultanément selon un vecteur déterministe `v`, indépendant de la coloration.
Il compare la prédiction de la matrice à deux calculs directs du résidu.

```text
delta = h / 4
D = [r(u + delta v) - r(u - delta v)] / (2 delta)
écart relatif = ||A v - D||₂ / max(||D||₂, 1e-150)
```

Cette mesure vérifie la cohérence locale de la jacobienne dans une direction.
En monocouche, si l'écart dépasse `1e-3` (0,1 %), le solveur reconstruit la
jacobienne et la dérivée de l'objectif avec un pas dix fois plus petit.
Il teste au besoin `1e-8`, `1e-9` et `1e-10`, puis échoue si le contrôle
reste insuffisant. Il s'arrête dès le premier pas acceptable pour limiter
l'effet des arrondis. Ce seuil est une protection numérique empirique.
La vérification ne garantit pas la différentiabilité dans chaque direction.
Le résidu du système adjoint et l'écart de gradient de forme par rapport à
des écoulements recalculés sont deux contrôles distincts.
Voir [SHAPE_OPTIMIZATION.md](SHAPE_OPTIMIZATION.md) pour le système transposé,
la dérivée de forme et les limites en présence de changements de branche.

## Protections

Les densités et pressions moyennes non positives provoquent une erreur avec
l'identité de la cellule. Une déconvolution centrale P2 non physique emploie
le repli compté décrit plus haut. Une valeur MUSCL non physique à une face
revient localement à la valeur centrale. Aucun plancher global silencieux
n'est appliqué.

## Vérifications requises avant qualification

- ordre L1/L2 sur vortex isentropique ;
- conservation globale sur domaine fermé/périodique ;
- positivité sur chocs forts ;
- Sod, Lax et double Mach reflection ;
- Couette, Poiseuille et conduction pure ;
- couche limite laminaire et NACA avec forces intégrées ;
- indépendance au sens des diagonales et à la non-orthogonalité du maillage.

## Variables libres sur la paroi

Les [contrôles de forme libre](SHAPE_OPTIMIZATION.md#déformation-libre)
paramètrent le déplacement normal de la paroi de référence avec des
B-splines cubiques locales. Les perturbations du lagrangien conservent
l'ordre des inconnues. Chaque géométrie reconstruit ses centres, normales,
aires et moments avant le calcul du résidu à état conservatif figé. La
valeur CFD évaluée pendant Armijo repart d'un champ uniforme. Les critères
stationnaires et l'objectif aérodynamique sont communs aux deux modes.

### Lissage du déplacement en mode résident

L'option `--smoothing-lambda` définit le poids non négatif λ du terme
`J = J_aéro + λ R`. On somme, sur l'extrados et l'intrados séparément,
l'intégrale du carré de la dérivée seconde du déplacement vertical.
Les abscisses sont celles du profil initial. Déplacements et abscisses
sont divisés par la corde de référence. Ni la courbure d'origine du NACA,
ni le segment de fermeture du bord de fuite ne sont pénalisés.

Pour chaque station intérieure, soient `h₋` et `h₊` les intervalles en abscisse,
`p₋` et `p₊` les pentes du déplacement sur ces deux intervalles, et
`w = (h₋ + h₊)/2`. La contribution à R vaut `(p₊ − p₋)² / w`.
La dérivée seconde utilise ainsi l'espacement non uniforme de la paroi.
Les deux extrémités fixes sont incluses dans les stencils voisins.

Le déplacement dépend linéairement de `d = u − 0,5` pour les coefficients
normalisés u. La préparation assemble une fois la matrice symétrique Q
telle que `R = dᵀ Q d`. Le GPU calcule la valeur pour la recherche d'Armijo
et ajoute `2 λ Q d` au gradient aérodynamique. Le terme ne dépendant pas
de l'état fluide, il ne change ni l'adjoint ni ses différences à état figé.

### Préconditionnement des directions de forme

L'option `--smooth-directions` de `pde_resident` utilise le même Q pour
coordonner le mouvement des coefficients dès la première proposition.
Le coût, le gradient publié, la projection aux bornes et le contrôle
d'Armijo restent identiques. Pour λ strictement positif, on factorise
une fois `2 λ (Q + ε I) = L Lᵀ` sur l'hôte. Le décalage ε vaut le maximum
diagonal de Q multiplié par le nombre de variables et l'epsilon machine.
Il sert uniquement à la factorisation.

Dans la double boucle L-BFGS, la carte applique `M = (L Lᵀ)⁻¹` par deux
résolutions triangulaires. La première direction intérieure est `−M g`.
Avec une paire de déplacements s et de différences de gradients y, la
matrice initiale de la récurrence est `M (sᵀy)/(yᵀMy)`. La direction est
réduite uniformément si sa norme infinie dépasse 0,5 avant projection
du candidat. Une direction sans descente entraîne le repli sur le
gradient projeté habituel. Aucun mode de cambrure n'est imposé.

## Branche de calcul en volume

[CFD 3D](VOLUME_FLUX.md) et [FEM 3D](ELASTICITY3D.md) détaillent le schéma
SSP-RK2 à cinq variables et la mécanique à trois déplacements. Une couche
CFD utilise deux symétries en z. Une couche FEM par défaut impose les
déformations planes. Les hypothèses, espaces, conditions au bord et pas
de temps peuvent différer du chemin plan historique.

### Optimisation sur une couche

Avec `volume-cpu` ou `cuda`, le calcul direct part d'une extrusion unitaire
et avance les cinq variables conservatives. Les faces de symétrie en z
contribuent au pas CFL. La quantité de mouvement en z et son résidu doivent
rester nuls. La section conserve donc quatre inconnues par cellule pour
la linéarisation, avec les mêmes échelles de résidu et de force par unité
d'envergure que le calcul plan.

La reconstruction convective emploie les gradients de Green–Gauss des
primitives. Pour favoriser un régime stationnaire, l'optimiseur fixe
`stationary_length` à la longueur de référence `L` et utilise le limiteur
de Venkatakrishnan. Pour chaque primitive, `d` est l'incrément linéaire
vers la face et `b` l'écart à l'extremum voisin de même signe. On retient
le minimum de 1 et des coefficients des faces où `d` est non nul.

```text
ell = sqrt(volume / profondeur)
epsilon² = (3 ell / L)³ q_ref²
phi = (b² + epsilon² + 2 b d) / (b² + epsilon² + b d + 2 d²)
```

Les échelles `q_ref` sont la densité amont, la vitesse du son amont pour
les trois vitesses et la pression amont. Les gradients visqueux restent
non limités. Avec `stationary_length = 0`, valeur par défaut de `pde_flow3d`,
la reconstruction conserve le limiteur strict fondé sur le rapport `b/d`.

L'adjoint différencie le résidu stationnaire et les efforts issus des mêmes
flux. La pente dépend des voisines immédiates. Une face intérieure utilise
deux pentes, ce qui étend le support du résidu à deux traversées de face.
Une face de paroi utilise seulement la pente de sa cellule propriétaire.

La résolution du système transposé utilise GMRES sur CPU avec ILU(0)
en 2D historique, ILU(1) en monocouche avec permutation RCM, ou
une factorisation QR creuse en double précision sur GPU. Sur le chemin
CUDA, la dissection emboîtée limite le remplissage et le seuil de
singularité vaut `1e-14` après équilibrage des lignes de la transposée.
Les deux chemins imposent le même résidu relatif euclidien de `1e-8`
sur le système original. Pour un second membre nul, la solution est nulle.

## Calculs CPU et CUDA

Les deux chemins de la CFD volumique utilisent les mêmes fonctions de
reconstruction, de flux, de stabilité et de mise à jour en double précision.
Les additions dans une cellule suivent le même ordre de faces. NVCC utilise
`--fmad=false`. Les fonctions mathématiques et les réductions du gradient
conjugué peuvent néanmoins produire des écarts. La comparaison est détaillée
dans [le protocole de mesure](BENCHMARK_VOLUME.md). Elle ne remplace ni une
étude de convergence spatiale ni la qualification de la réduction plane.
