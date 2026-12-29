# Suivi d'avancement

| Date | Jalon | État | Preuves |
|---|---|---|---|
| 2026-08-05 | Audit des références | Terminé | Lecture des consignes `Place`/`Tower_Project`, des structures CFD SoA/AoS, de HLLC, MUSCL, SSP-RK3, viscosité et des scripts FEM 1D. |
| 2026-08-05 | Fondation du dépôt | Terminé | C++20, CMake presets, avertissements en erreurs, format, documentation de reprise et séparation `core/mesh/physics/numerics/io` ; 10/10 tests en Debug, Release et ASan/UBSan. |
| 2026-08-05 | Maillage 2D compact | Terminé pour le périmètre linéaire | SoA géométrique, adjacences CSR, triangles/quadrilatères, normales orientées, contrôle non-manifold. |
| 2026-08-05 | Import Gmsh | Terminé pour ASCII 2.2/4.1 linéaire | Fixtures 2.2/4.1 et imports réels `grid_4.msh`/`naca_2D.msh`. |
| 2026-08-05 | Euler 2D ordre nominal 2 | Implémenté, qualification ouverte | MUSCL, gradient P2 k-exact, Venkatakrishnan, HLLC/Rusanov, SSP-RK2, conservation uniforme testée ; ordre global du vortex manquant. |
| 2026-08-05 | Navier–Stokes laminaire | Prototype actif | Flux visqueux, Fourier, paroi adiabatique non glissante et pas visqueux présents ; cas Couette/Poiseuille/couche limite manquants. |
| 2026-08-05 | Sortie et exécution | Terminé pour le socle | CLI sans interface graphique, génération/import de maillage et sortie VTK ; un pas Euler et un pas visqueux exécutés sur le NACA historique. |
| 2026-08-05 | Reprise sans contexte | Terminé pour le socle actif | `AGENTS.md` et `README_IA.md` renforcés par un protocole de reprise ; hiérarchie `docs/README.md` et consignes locales ajoutées pour API, maillage, physique, numérique, IO, CLI et tests. |
| 2026-08-05 | Visualisation temps réel optionnelle | Implémentée, diagnostic qualitatif | `StepObserver` constant, SFML 3.0.2 optionnelle, champs pression/densité/Mach/vitesse, échelle percentile, contour et flèches ; smoke fenêtre, NACA complet 7 215 cellules/443 pas et build sans SFML passants. |
| 2026-08-05 | Gradient P2 k-exact | Vérifié sur familles lisses et géométrie NACA | Moyennes et moments de cellule, QR Householder pivoté, 15 voisines, normalisation affine, filtre de demi-espace au bord et opérateur CSR ; ordre L2 C++ `2.000` sur le domaine et `1.965` sur les seules cellules de bord, Python Delaunay `1.997`, 147 cellules Airfoil P2-exactes à `1.54e-13`, aucun contournement du bord de fuite et run 443 pas sans repli. |
| 2026-08-06 | Fermeture LES Vreman | Implémentée, qualification physique ouverte | Filtre tensoriel `G=12M`, viscosité/conductivité SGS conservatives, CFL et diagnostics ; invariants analytiques, état uniforme, dissipation et identité du mode `None` testés. Smoke sur l'ancien cas triangulaire : 3 991 cellules, 702 pas à `2e-4`, diagnostics SGS finis. Le backend 2D ne constitue explicitement pas une LES physique qualifiée. |
| 2026-08-06 | Optimisation de forme moderne | Socle vérifié, couplage CFD ouvert | L-BFGS projeté/Armijo, ensemble actif, contrôles de gradient d'ordre deux et directionnel, profil NACA normal à la cambrure ; quadratiques bornées et cas limites vérifiés. Forces, adjoint, morphing et solveur stationnaire restent absents. |
| 2026-08-06 | Conditions aérodynamiques | Implémentées, benchmark ouvert | Farfield caractéristique sub/supersonique, flux exact de paroi et référence temporelle aux deux étages SSP-RK2 ; 37/37 tests unitaires. Le taux de réflexion reste à mesurer. |
| 2026-08-06 | Visualisation `Cp` et vecteurs | Corrigée | `Cp` physique à échelle fixe `[-1,1]`, export VTK, flèches sur grille écran uniquement dans les cellules fluides, 8 tests purs et smoke SFML. |
| 2026-08-06 | Maillage multibloc et bord de fuite | Artefact étendu supprimé, référence restaurée | Topologie historique reprise et corrigée : 8 blocs transfinis, 10 176/40 704 quadrilatères, bord de fuite fini et sillage central horizontal. Les deux niveaux restaurés sont identiques octet par octet aux oracles pré-incidence ; comptes et six points aval sont testés. La forte incidence vit dans un `.geo` distinct. Le support aval passe de `0.0771c` à `0.00418c/0.00209c`; l'aire `Cp>=0.3` près du sillage est réduite d'un facteur `52.1` au niveau moyen. Le `Cp` aval reste à qualifier. |
| 2026-08-08 | Checkpoint et reprise | Terminé pour la trajectoire contrôlée | Enveloppe binaire v1 avec SHA-256, maillage/état/horloge autonomes et manifest applicatif v2 incluant `Lref` ; temporaires exclusifs synchronisés, renommage atomique, restart strict bit à bit et warm-start explicite ; corruption, incompatibilités, deux écrivains concurrents, `.partial` hostile et continuation par morceaux testés. |
| 2026-08-08 | Diagnostics et charges | Implémenté, qualification physique ouverte | Schlieren `|grad(rho)|` et vorticité P2 en direct/VTK brut ; vues Schlieren historique/sombre et vorticité `asinh` signée testées sans altérer les champs ; forces pression-visqueux cohérentes avec le flux, `CL/CD` dans le repère du courant et suivi stationnaire résidus+charges. Cas analytiques et contrats d'arrêt testés. |
| 2026-08-08 | Optimisation NACA/Navier–Stokes | Chaîne opérationnelle, optimum non qualifié | Remaillage Gmsh sûr, topologie fixe, barrière qualité `0.2/75°/2/3`, solves froids stationnaires, objectif `CD+w(CL-CLcible)^2`, différences finies totales P2 et L-BFGS/Armijo. Smoke réel : sept solves pour le gradient initial, puis vrai pas Armijo accepté avec `J: 0.05316 -> 0.04905` et 14 solves au total sur le run de référence ; étude aérodynamique convergée sur plusieurs maillages et adjoint restent à faire. |
| 2026-08-08 | Démonstrateur forte incidence | Maillage séparé audité, physique qualitative | Source `.geo` distincte du maillage initial ; construction montante conservée puis rotation rigide finale `-alpha` autour du quart de corde. Le profil apparaît à `-20/-25/-30°`, le courant/sillage est horizontal gauche→droite et l'incidence relative reste positive. Les 8 blocs, 100 % de quads, deux niveaux et métriques antérieures sont invariants ; le test nodal borne l'écart de rotation Gmsh à `8.06e-9 m`. Le défaut sans rampe avait été stable à `t=1e-3` ; aucune revendication DNS/LES ou décrochage quantitatif. |
| 2026-08-09 | Backend FEM d'élasticité 2D | P2 vérifié sur solution manufacturée | Espace Lagrange P2 à six nœuds par enrichissement déterministe des arêtes, géométrie affine, quadrature degré 2, chargement volumique Dunavant degré 5, CSR/Dirichlet/CG conservés et P1 oracle. Reproduction quadratique exacte ; ordres L2 déplacement `2.873/2.962` et déformation `1.975/1.998` sur quatre maillages. Géométrie courbe, quasi-incompressible, dynamique et 3D restent ouverts. |
| 2026-08-08 | Maillage structurel NACA | Géométrie conforme et qualité améliorée | Solide dérivé arête par arête du MSH fluide, y compris après rotation ; cinq passes Gmsh ne déplacent que l'intérieur. r1/r2 gardent 726/2 884 triangles, 122/244 nœuds/arêtes de contour et un écart nul ; qualité min `0.493/0.425`, p01 `0.744/0.872`, non-orthogonalité p95 `10.32°/7.78°`. Le `Clamp` de nez reste un support artificiel. |
| 2026-08-09 | Transfert et couplage statique CFD → FEM | Chaîne P2 à sens unique opérationnelle, physique non qualifiée | Charges par face issues du flux actif, appariement conforme bijectif, poids P2 `[1/6,2/3,1/6]` conservant force et moment, référence de pression ambiante et conversion N/m→N par l'épaisseur, puis `pde_fsi` et VTK quadratic triangle. Smoke r2 : 244 arêtes, 2 884 triangles/6 013 nœuds P2, 97 nœuds bloqués, CG 1 851, résidu `2.25429e-8`, `max|u|=5.56843e-5 m`, von Mises `2.2463e6 Pa`; aucun ALE, retour de déplacement, dynamique ou non-linéarité. |
| 2026-08-09 | Vérification FSI statique bout en bout | P2 automatisé dans CTest | `verification/fsi_static` régénère sous `mktemp` le fluide forte incidence r1, dérive le solide exact, avance la CFD d'un pas à `1e-7 s` et exécute `pde_fsi` pour `t=1/2`. Oracle Python : 122 arêtes à écart nul, 425 sommets géométriques enrichis en 1 575 nœuds/726 triangles P2, type VTK 22, champs finis/non triviaux, forces nodales exactement doublées et déplacements/déformations/contraintes invariants. Passage Debug/Release/ASan `4.69/2.20/11.88 s`; aucune qualification physique revendiquée. |
| 2026-08-09 | Visualisation fluide–structure simultanée | Implémentée, diagnostic quasi-statique | Même fenêtre SFML : huit champs fluides, huit champs structurels et flèches optionnelles, activées par défaut. Von Mises/déplacement ont une palette séquentielle ; contraintes/déformations signées une palette divergente. Bijection conforme, matrice contrainte, `Clamp` et surfaces graphiques préparés une fois ; reprise CG entre images. Tests purs de sélection, palettes, cache et linéarité ; aucune dynamique structurelle, ALE ou rétroaction. |
| 2026-08-09 | Prolongement CFD grossier → fin | Vérifié d'ordre deux, intégré aux NACA | Localisation cellule donneuse, reconstruction k-exacte, correction des quatre moyennes globales, replis/positivité comptés et checkpoint autonome préservant manifest/horloge. État uniforme bit à bit, densité quadratique d'ordre L2 `2.000/2.000`. Smokes base/forte incidence `10 176→40 704` cellules sans repli, facteur de positivité 1 et erreur de moyenne `1.10e-14/1.23e-14`. |
| 2026-08-09 | Maillages NACA r1/r2 fluide–structure | Deux géométries auditées | Base intacte et forte incidence distincte : 10 176/40 704 quads, 726/2 884 triangles, 122/244 arêtes exactes. Rapports r2/r1 cellules fluide/structure/arêtes `4.000/3.972/2.000`, tailles tangentielle/intérieure `0.499/0.522`. Pas de couche de peau structurelle : l'altitude adjacente vaut ~7 fois le pas fluide, choix adapté à l'élasticité homogène et au `Clamp` singulier. |
| 2026-08-09 | Robustesse CG P2 et pilotage multiniveau | Corrigés et exposés | Le cas forte incidence r2 (12 026 ddl) révélait une stagnation à la tolérance par défaut `1e-10`; le résidu vrai converge à `8.99004e-7` en 1 685 itérations avec `1e-9`. Cette tolérance devient le défaut, les trois paramètres CG sont accessibles à la vue couplée et les erreurs publient résidus initial/final/cible en scientifique. Le script documente explicitement `PDE_COARSE_TIME`, temps final, `PDE_FRESH_START` et le plafond adaptatif. |
| 2026-08-09 | Parallélisme OpenMP par défaut | Implémenté, profilé et reproductible | Fusion des quatre gradients P2, parallélisation des conversions/validations, mises à jour RK fusionnées, paquets dynamiques fixes pour les coûts irréguliers et réemploi de la préparation CFL/Vreman au premier résidu. Les 23 suites passent en Debug/Release/ASan et sans OpenMP ; le test dédié impose l'identité bit à bit 1/4/6 threads. NACA r2, 511 pas : `13.52 s` à 1 thread, `4.19 s` à 4, `3.35 s` sur les 6 cœurs de performance (`x4.04`) et `3.32 s` sur 8 (`x4.07`) sur la mesure finale, VTK identiques. Vreman, 271 pas : `7.93 s → 2.29 s` à 1/6 (`x3.46`), VTK identiques. Sur macOS sans réglage explicite, les 6 cœurs de performance sont choisis automatiquement pour éviter la variance des cœurs d'efficacité ; `OMP_NUM_THREADS` et `--threads` restent prioritaires. Les réductions CG testées en parallèle sur 12 026 ddl étaient plus lentes et restent séquentielles. |
| 2026-08-09 | Checkpoint record monotone | Implémenté et sauvegarde réelle sécurisée | Tout `--checkpoint` maintient automatiquement un second fichier `-furthest`, surchargeable par `--checkpoint-record`. Sous verrou interprocessus, temps puis pas sont comparés après validation complète ; un état antérieur, un record incompatible ou corrompu ne remplace jamais la cible. Tests séquentiels et écrivains concurrents, smoke CLI antérieur/postérieur. Le script multiniveau archive r1/r2 sous `saved_checkpoints/`. Une archive immuable du run Vreman grossier a été relue au pas 153 000, `t=0.0563502`, puis le record persistant a été avancé au pas 156 501, `t=0.0576522`. |
| 2026-09-28 | Acoustique 3D structurée | Socle CPU vérifié, CUDA écrit non qualifié | Sous-projet autonome FDTD pression seule, grille cartésienne, bords résistifs passifs, obstacles voxelisés, CLI CSV/VTK et backend CUDA optionnel. Les 12 tests C++ passent en Debug, Release et ASan/UBSan avec les Command Line Tools autonomes ; ils couvrent topologie sûre, ordre modal `>1,8`, énergie rigide `<5e-12`, RT60 synthétique `1,6 s` et contrat du stub CUDA. Le préprocesseur chambre passe 11 tests et représente désormais le linteau, la porte ouverte contre le mur et une embrasure de couloir explicitement non qualifiée. Les anciens pics à 1,25/2 kHz sont consignés comme artefacts non reproductibles ; la réverbération haute fréquence reste à caractériser. `nvcc` est absent ; aucune performance GPU ni chambre calibrée n'est revendiquée. |
| 2026-12-27 | Adjoint discret stationnaire | Option CLI vérifiée sur canal laminaire | Un solve direct au point central, Jacobienne CSR colorée, GMRES/ILU(0), puis résidus de forme à état figé. Sur 72 quads, écart relatif maximal du gradient `1,05e-4` face à six solves directs stationnaires, neuf itérations GMRES pour un résidu `4,83e-10`. Un pas Armijo réduit `J` de `3,12219481` à `3,11996234` en deux solves directs. |
| 2026-12-27 | CMake commun et Windows x64 | Cinq exécutables en Debug et Release | Visual Studio 2022, OpenMP LLVM, SFML 3.0.2, Gmsh 4.13.1. 24 tests réussis sur 24 exécutés dans chaque configuration. Seul le test d’optimisation sur profil a été écarté. Identité bit à bit à 1, 4, 6 et 8 threads. Vue couplée du NACA 0012 fixe à 0°, 122 arêtes conformes. macOS à vérifier sur Mac. |
| 2026-12-27 | Forme libre sur multibloc NACA | Implémentation et vérifications | 6 à 48 variables, B-splines cubiques normales et prolongement quintique. 27/27 tests Debug et Release sous Windows et quatre contrôles ASan. Premier gradient adjoint sur le 0012 à 20 variables, 40 géométries perturbées et 33 itérations GMRES. Essai arrêté avant le premier pas retenu. |

## Prochaine priorité

Construire la campagne de vérification Euler : conditions périodiques, vortex
isentropique et réflexion du farfield. Le profil exige encore une convergence
stationnaire sur plusieurs niveaux avant de juger le pic ponctuel du bord de
fuite ou un optimum. En parallèle, les termes visqueux doivent être qualifiés
sur Couette/Poiseuille avant toute LES 3D. La qualification de l'adjoint sur
le NACA demande encore un gradient total direct et des forces de référence
convergés. Pour
la structure, la prochaine preuve est un cantilever publié avec erreur
d'énergie et étude de la singularité du support, puis une géométrie P2 courbe
séparée ; le couplage bidirectionnel attend ensuite un transfert de déplacement
et un mouvement de maillage vérifiés.

## Organisation des cibles et applications

Séparation des modules CMake et des points d’entrée par usage. Le premier
instantané conserve le portage Windows, OpenMP, SFML et le mode de forme libre
présents localement. Les 27 tests Debug ont réussi **avant** le déplacement
des fichiers. La suite numérique attend un lancement explicite.

## CFD et élasticité en volume

Ajout du maillage partagé, des flux à cinq variables, de la marche SSP-RK2,
des éléments prisme et hexaèdre, des applications et des tests associés.
Compilations Windows x64 Debug et Release réussies. Les tests de calcul
et les campagnes de comparaison sont différés à la demande utilisateur.

## Ajout du backend CUDA volumique

Compilation avec NVCC 11.7.64 et MSVC sur Windows. Construction CUDA
Release, puis reconstruction CPU Release et Debug avec OpenMP et SFML.
Le contrôle minimal `pde_cuda_smoke` passe sur RTX 2070. Les contrôles
d'équivalence, les suites de calcul, les campagnes NACA et les mesures de
performances restent en attente. Aucun gain de vitesse n'est revendiqué.

## Optimisation monocouche et adjoint CPU

Le lanceur commun accepte les moteurs `cpu`, `volume-cpu` et `cuda`.
Les deux derniers partagent la reconstruction avec limiteur régularisé,
la marche SSP-RK2, les mesures stationnaires et le résidu différencié.
Le solveur historique reste sélectionné par défaut. Les essais Windows
passent en Debug et Release CPU (34/34) et en Release CUDA (38/38).

Sur le NACA 0012 à Mach 0,3 et 0°, la renumérotation des cellules par
Cuthill–McKee inversé permet à GMRES avec ILU(0) de résoudre l'adjoint
initial en 116 itérations, pour un résidu relatif de `8,02e-10`. Le pas de
différentiation de l'état est réduit à `1e-7` en monocouche. Deux déformations
atteignaient 160 000 pas avec la régularisation initiale du limiteur (0,3).
Avec le coefficient 3 pour toutes les formes, le champ initial converge
en 52 100 pas et le premier essai en 57 500. Un pas accepté fait passer
`J` de 0,417581 à 0,101727. La portance atteint 0,286742 pour une cible de
0,2 et la traînée augmente de 0,017581 à 0,026486. Ce test s'arrête après
une itération. Il ne démontre ni l'optimalité ni l'indépendance en maillage.

## Résolution de l'adjoint sur carte NVIDIA

La version CUDA ajoute l'option `--adjoint-backend cuda`, le suivi du moteur
et la durée de la résolution dans `adjoint.csv`. Les contrôles portent sur
un système non symétrique exact, le rejet des données invalides et le gradient
du canal vérifié par des simulations indépendantes. Les 40 tests passent
sous Windows avec la RTX 2070. Sur le système de 10 176 inconnues du NACA
initial, le QR donne un résidu de `3,94e-14` et un écart relatif de `6,36e-10`
avec l'adjoint CPU. Sur cette taille, GMRES sur CPU est plus rapide pour
l'étape linéaire. Les [temps détaillés](docs/SHAPE_OPTIMIZATION.md) excluent
la marche en temps. Le calcul de forme et L-BFGS restent sur CPU.

## Contrôle de la linéarisation sur les formes déformées

À la troisième évaluation du NACA libre, le résidu du système linéaire
était inférieur à `1e-12` malgré un écart directionnel de `8,375`.
En réutilisant le même état convergé à 54 000 pas, le pas de perturbation
réduit de `1e-7` à `1e-8` ramène cet écart à `1,49e-7`. Les deux chemins
effectuent 356 évaluations du résidu pour la linéarisation, puis atteignent
un résidu relatif de `9,59e-10` sur CPU et `5,50e-14` sur GPU.
Le contrôle automatique vérifie les nouvelles matrices avant résolution.
Une fonction avec discontinuité proche et un échec persistant exercent
respectivement la réduction du pas et le refus d'une dérivée incohérente.

## Optimisation de forme libre sur GPU à 50 paramètres

Le mode CUDA résident réunit la CFD monocouche, les mesures de convergence,
la géométrie, le gradient adjoint et les calculs de L-BFGS sur la carte.
Les 42 tests CUDA passent, y compris les comparaisons de géométrie et
d'optimisation avec le CPU. Les marqueurs du contour représentent les
25 paramètres de chaque face du NACA 0012 à 0° et Mach 0,3.

Sur le même état initial convergé de 10 176 cellules, l'écart relatif L2
entre les 50 composantes des gradients CPU et CUDA est de 3,17e-10. Le
GMRES volumique plafonnait à 400 itérations avec redémarrage à 120. Avec
redémarrage à 400 et limite de 700, il converge en 445 itérations sur
cet état. Le seuil de résidu reste inchangé.

Sur RTX 2070, une première déformation, profil initial et deux gradients
compris, prend 239 s en mode résident et 234 s en CFD CUDA avec adjoint CPU.
Les deux modes effectuent 222 500 pas et ramènent l'objectif de 0,40646 à
0,03026. La portance atteint 0,16734 et la traînée augmente de 0,00646 à
0,01959. À 2 544 cellules les deux durées sont de 46,3 s et 45,4 s.
Ces passages uniques avec d'autres tâches en cours ne suffisent pas à
départager les deux variantes. Le QR est plus coûteux que GMRES sur ces
cas. L'indépendance en maillage et l'optimalité restent à établir.

## Lissage du déplacement de la paroi sur GPU

Le paramètre `--smoothing-lambda` du mode résident pondère la somme des
intégrales discrètes du carré de la dérivée seconde du déplacement vertical.
Le terme et son gradient sont calculés sur la carte. Un poids nul conserve
le comportement antérieur. Des différences centrées sur la géométrie
vérifient les 50 composantes du gradient du terme de lissage. Les 34 tests
Debug, 34 Release, 42 CUDA et 6 tests ciblés sous AddressSanitizer passent
sur Windows avec MSVC et la RTX 2070.

Le cas à 10 426 nœuds, 10 176 cellules et 50 variables reprend les paramètres
du NACA 0012 à 0° et Mach 0,3. L'ancienne optimisation s'est arrêtée à la
demande de l'utilisateur après deux déformations acceptées. Pour le nouvel
essai, λ vaut 0,01. Le maillage de référence, le gradient initial après
99 700 pas et le premier contour proposé sont identiques aux données sans
lissage. La première déformation historique a une valeur R de 179,36,
soit une pénalité de 1,79 avec ce poids. La pente moyenne sur les derniers
3 % de la corde est mesurée par la sécante de la ligne moyenne du profil.
Le poids est expérimental et ne garantit ni une limite angulaire ni une
amélioration de la traînée à portance égale.

## Direction de recherche lissée pour la forme libre

Le commutateur optionnel `--smooth-directions` réutilise la matrice de la
pénalité pour préconditionner L-BFGS. La préparation factorise la matrice une
fois et le calcul des directions reste sur la carte. La CFD, le calcul du
gradient et le critère d'acceptation restent inchangés.

Le cas de comparaison part du même NACA 0012 à 0° et Mach 0,3, avec 25
coefficients par côté, une borne de 2 % de corde, 10 176 cellules, une
cible de portance de 0,2 et λ = 0,01. Le champ initial converge en 99 700
pas. Les 50 composantes du gradient initial sont identiques dans les deux
journaux. L'écart maximal entre le premier contour proposé par la carte et
une résolution dense indépendante est inférieur à 3e-15 corde. Les deux
tests ciblés Debug, les 42 tests CUDA Release et le contrôle mémoire de
L-BFGS avec Compute Sanitizer passent sur la RTX 2070.

Sur le premier essai préconditionné, la CFD converge après 104 900 pas
et la première déformation est acceptée. À portance proche, la septième
déformation classique donne Cl = 0,16639 et Cd = 0,008053, contre
Cl = 0,16615 et Cd = 0,007524 pour la première déformation préconditionnée.
La cambrure à mi-corde passe de 0,090 % à 1,956 % et la pente moyenne
arrière, mesurée sur les derniers 3 % de corde, de −9,71° à −1,39°.
La traînée calculée est inférieure de 6,56 % pour ces deux points. Le test
préconditionné est limité à une itération, avec une cible de portance
encore non atteinte. Aucune conclusion sur l'optimalité, l'indépendance
en maillage ou les durées des calculs simultanés sur une carte partagée.
