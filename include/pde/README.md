# API publique C++

Ce dossier contient les en-têtes consommables par l'exécutable, les tests et
les futurs clients de la bibliothèque `pde::core`.

- `core/` : types compacts, champs SoA et contrôle minimal du runtime OpenMP ;
- `mesh/` : représentation publique du maillage ;
- `physics/` : états et lois du gaz compressible ;
- `numerics/` : opérateur volumes finis et intégrateur ;
- `fem/` : matrice CSR, contraintes, CG, P1 oracle et élasticité linéaire P2 ;
- `coupling/` : transfert conforme des charges de faces FV vers les nœuds FEM ;
- `optimization/` : contrat valeur/gradient, différences finies totales,
  optimisation bornée, contrôles de gradient et géométries ;
- `io/` : contrats d'import et d'export.

L'API n'est pas encore gelée. Sa stabilité viendra après les cas de
vérification Euler/Navier–Stokes et au moins un second type d'EDP.

`core/parallel.hpp` expose la disponibilité OpenMP, le nombre maximal de
threads actif et sa configuration. La valeur nulle conserve le choix du
runtime ; une compilation sans OpenMP refuse explicitement toute demande
supérieure à un thread. Cette API ne contient aucune politique de découpage :
les opérateurs gardent la responsabilité de leurs invariants numériques.

`QuadraticCellAverageGradient` est l'opérateur public de reconstruction P2
k-exacte. Il accepte des moyennes scalaires, retourne valeur déconvoluée et
gradient au centroïde, et expose les diagnostics géométriques ainsi qu'une vue
constante de ses stencils pour les audits de maillage.

`CompressibleFlowDiagnostics` construit une reconstruction P2 une seule fois
et expose des vues constantes sur `|grad(rho)|` et
`omega_z = dv/dx - du/dy`. Ses buffers sont réutilisés à chaque mise à jour ;
les palettes et normalisations restent hors de l'API numérique.

`mesh/mesh_quality.hpp` expose un rapport sans dépendance externe sur la
qualité des cellules et des raccords volumes finis. Les distributions gardent
leur effectif afin de distinguer une métrique absente d'une valeur nulle.

`optimization/objective.hpp` sépare les évaluations de valeur et de gradient,
et représente explicitement une évaluation infaisable. L'ancien callback
monolithique reste disponible par adaptateur. Le module
`finite_difference_objective.hpp` construit un gradient total d'ordre deux
avec pas et échelle propres à chaque variable, bornes et cache déterministe.

`fem/csr_matrix.hpp` expose une matrice carrée CSR déterministe, l'élimination
symétrique de Dirichlet et un gradient conjugué préconditionné Jacobi à statuts
explicites. `fem/linear_elasticity.hpp` ajoute les lois constitutives en
contraintes/déformations planes, le triangle P1/CST oracle, l'espace P2 à six
nœuds, leurs assemblages globaux et le post-traitement élémentaire. Le vecteur
global place tous les `ux` avant tous les `uy`.

`coupling/fluid_structure.hpp` reçoit les `WallFaceLoad` produites par
l'opérateur compressible et construit des forces nodales P2 par unité
d'envergure. L'interface doit être conforme et bijective ; force et moment sont
rapportés des deux côtés afin que l'appelant puisse vérifier la conservation.
Le choix de pression de référence, la multiplication par l'épaisseur et la
résolution structurelle appartiennent à l'application, pas à cette API.

`io/vtk_writer.hpp` possède deux chemins distincts : champs compressibles par
cellule et résultats structurels nodaux/cellulaires. Le VTK ne participe jamais
à l'assemblage ou au couplage.
