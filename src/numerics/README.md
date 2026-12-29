# Composant numérique

Ce dossier contient le chemin chaud du solveur compressible :

- projection initiale en moyennes conservatives par quadrature ;
- déconvolution et gradients P2 k-exacts à partir des moyennes conservatives ;
- limiteur de Venkatakrishnan et reconstruction MUSCL ;
- parcours unique des faces, tampon de flux et rassemblement conservatif par
  cellule ;
- flux convectifs et visqueux ;
- intégration des charges de paroi depuis ces mêmes flux, dans le repère du
  courant de référence ;
- fermeture SGS Vreman optionnelle avec filtre implicite déduit des moments de
  cellule ;
- estimation CFL et intégration SSP-RK2.

Le gradient non limité est P2-exact et son ordre L2 observé vaut environ deux
sur les campagnes C++ et Python documentées sous `verification/gradients/`.
Cette preuve locale ne qualifie pas encore l'ordre du résidu Navier–Stokes
complet.

Vreman est désactivé par défaut. Son activation ajoute une viscosité et une
conductivité turbulentes aux flux diffusifs et à l'estimation du pas stable.
La CLI exige alors une viscosité moléculaire positive et publie les niveaux de
viscosité, leur rapport à la viscosité moléculaire, le nombre de cellules
actives et la dissipation SGS intégrée.
Les calculs 2D n'en vérifient que les contrats numériques : la qualification
LES physique attend une formulation 3D, des flux à dissipation numérique
maîtrisée et des comparaisons DNS.

OpenMP est activé par défaut à la compilation. Les boucles indépendantes de
reconstruction, faces, cellules et étages SSP-RK2 emploient des paquets
dynamiques de taille fixe sur les noyaux dont le coût varie avec le stencil ou
la face. Cela équilibre les cœurs hétérogènes sans changer les opérations d'une
itération. Le flux de chaque face est évalué une seule fois, puis les cellules
le rassemblent dans l'ordre CSR : aucune écriture concurrente ni atomique ne
change l'ordre local des sommes. Les quatre gradients conservatifs P2 partagent
une seule région parallèle. Pour Vreman, le premier résidu réutilise la
reconstruction et la viscosité SGS déjà calculées par le pas stable. La suite
CTest ordinaire reste à un thread et `openmp_reproducibility_tests.cpp` exige
l'identité bit à bit après trois pas à un, quatre, six et huit threads.

Aux bords, le stencil reste unilatéral et topologique. Une normalisation affine
locale préserve le conditionnement sur les couches très anisotropes ; aucun
voisin n'est choisi à travers une paroi mince. Un filtre de demi-espace fluide
empêche aussi de contourner un bord géométrique vif, notamment le bord de fuite
d'un profil.

L'intégrateur peut appeler un `StepObserver` après l'état initial puis après
chaque pas accepté. Cet observateur reçoit une vue constante et sert aux
diagnostics, sorties périodiques ou visualisations ; il n'appartient pas aux
boucles de faces et ne peut pas altérer la solution.

`CompressibleSolver` possède aussi une horloge explicite : temps physique et
nombre total de pas acceptés. `initialize` la remet à zéro et `restore`
accepte uniquement un champ de la bonne taille, thermodynamiquement valide,
accompagné d'une horloge finie. `run` interprète `final_time` comme un temps
absolu ; l'observateur et le programme de farfield reçoivent donc les temps et
pas absolus après une reprise. `RunStatistics::step_count` reste le nombre de
pas exécutés pendant le segment courant, tandis que `initial_step_count` et
`final_step_count` bornent le segment dans l'historique complet.

Pour les évaluations aérodynamiques, `run_until_stationary` avance jusqu'à un
critère combiné de résidu et de stabilité de `CL/CD`. Il retourne toujours un
statut explicite (`converged` ou `maximum_steps_reached`) et l'historique des
échantillons ; atteindre le budget de pas n'est jamais assimilé à une
convergence. Le résidu intégré de l'opérateur est d'abord divisé par l'aire,
puis sa norme L2 est pondérée par l'aire et adimensionnée avec
`t_ref=L_ref/a_inf` et les échelles conservatives
`[rho_inf, rho_inf*a_inf, rho_inf*a_inf, rho_inf*a_inf^2]`.

## Transfert de solution entre maillages

`transfer_conservative_solution` localise chaque centroïde cible dans le
maillage source et évalue la reconstruction linéaire issue des gradients
k-exacts. Il préserve un état uniforme bit à bit, puis corrige les quatre
composantes pour conserver leurs moyennes globales. Les deux domaines peuvent
avoir des aires légèrement différentes lorsque r1 et r2 approchent le même
profil par des polygones différents ; l'aire et l'erreur des moyennes sont donc
rapportées séparément.

Une source non physique est refusée. Les replis locaux de reconstruction et la
contraction globale de positivité sont comptés ; aucun plancher n'est appliqué.
Le test manufacturé mesure un ordre L2 `2.000/2.000` sur une densité
quadratique. Ce contrat n'est pas un remap conservatif local par intersections
de cellules.

## Charges aérodynamiques

`CompressibleFiniteVolumeOperator::compute_aerodynamic_loads` prépare la même
reconstruction que le résidu et appelle le même évaluateur de flux pour chaque
face. Sur une paroi, la quantité de mouvement du flux vaut `p n - tau n`, avec
`n` sortant du fluide : son intégrale est donc la force exercée par le fluide
sur le solide, par unité d'envergure. Les contributions de pression et de
viscosité sont conservées séparément.

Une liste optionnelle de tags permet d'isoler le profil lorsque le domaine
contient plusieurs parois. Une liste vide signifie « toutes les conditions de
type paroi », jamais « toutes les frontières ». `CD` est projeté dans la
direction de la vitesse amont et `CL` dans la direction obtenue par rotation
trigonométrique de 90 degrés. La normalisation 2D emploie
`q_inf * reference_length` et refuse une vitesse amont nulle.

Les tests analytiques couvrent l'annulation d'une pression uniforme sur un
contour fermé, le signe et la projection à incidence non nulle, ainsi que la
traction exacte d'un cisaillement de Couette linéaire. Ils vérifient le contrat
de l'intégration ; ils ne prouvent ni la convergence stationnaire d'un profil,
ni l'indépendance en maillage de `CL/CD`.

`compute_wall_face_loads` expose en plus une entrée `WallFaceLoad` par face de
paroi active : identifiant compact, tag, force de pression et force visqueuse
intégrées. L'ordre suit le parcours déterministe des faces. Ces charges sont en
N/m et proviennent de la même évaluation que le résidu ; le composant de
couplage peut donc les consommer sans connaître la reconstruction CFD.

Les méthodes `residual_state_stencil` et `aerodynamic_face_state_stencils`
exposent les dépendances des sorties aux moyennes conservatives à géométrie
fixe. Chaque flux dépend du stencil P2 de ses cellules adjacentes et des
stencils P2 de leurs voisins de face, dont les primitives déconvoluées fixent
les extrema du limiteur. Les corrections visqueuses, la viscosité SGS et les
états fantômes restent dans ce support. Chaque ligne du résidu réunit les
dépendances de ses faces, et les stencils de charges suivent la sélection et
l'ordre de `compute_wall_face_loads`. La construction est réservée à la
préparation de la linéarisation.

`subtract_uniform_reference_pressure` retire localement
`p_ref * n * longueur_face` de la composante pression. Une pression uniforme
égale à `p_ref` laisse ainsi chaque face sans charge de pression, pas seulement
une résultante globale nulle. La fonction refuse une référence négative ou non
finie et ne modifie jamais la contribution visqueuse. Ce choix est utilisé par
`pde_fsi` pour représenter une structure équilibrée à l'ambiante ; il ne change
ni le résidu fluide, ni les coefficients `CL/CD`.

La convergence exige une fenêtre complète : toutes ses normes résiduelles
doivent passer le seuil et les étendues crête-à-crête de `CL` et `CD` doivent
rester sous leurs seuils propres. Le minimum isolé d'un signal périodique ne
peut donc pas arrêter le calcul. L'intervalle d'échantillonnage doit cependant
résoudre les oscillations physiques recherchées ; un sous-échantillonnage
pathologique reste à la charge du cas de calcul.

`CompressibleFlowDiagnostics` calcule hors du résidu le Schlieren brut
`|grad(rho)|` et la vorticité `dv/dx - du/dy`. Il emploie exactement la
reconstruction primitive P2 non limitée, y compris son repli central compté,
et préalloue tous ses tableaux à la construction. Ces champs servent au
diagnostic et n'interviennent jamais dans l'évolution de la solution.
