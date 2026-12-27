# Consignes IA — exécutable

- Garder `main` mince : parsing, orchestration, messages et codes de sortie.
- Ne pas cacher de formule numérique ou correction de champ dans la CLI.
- Toute option reçoit `--help`, une validation et une valeur par défaut
  documentée dans le README racine.
- Le manifest autonome de `pde_solve` est construit et lu uniquement par
  `compressible_run_configuration.*`. Toute grandeur qui modifie la trajectoire
  ou l'interprétation de `CL/CD`, notamment la longueur de référence, doit y
  être sérialisée, restaurée et couverte par un round-trip exact.
- Un restart strict refuse toutes les options de configuration. Une ancienne
  version de manifest incomplète est rejetée explicitement ; ne jamais inventer
  une valeur absente. Le warm-start reste la conversion volontaire.
- Les conventions automatiques basées sur les noms Gmsh sont provisoires et
  doivent rester visibles ; ne jamais substituer silencieusement une condition
  inconnue dans un cas de production.
- Un cas de validation scientifique doit vivre dans l'infrastructure de tests
  ou de benchmarks, pas uniquement dans `main`.
- `--threads` ne fait que configurer le runtime OpenMP par
  `core/parallel.hpp`. Ce choix d'exécution ne doit jamais entrer dans le
  manifest physique, modifier un checkpoint ou créer une formule parallèle
  dans la CLI. Le choix automatique des cœurs de performance sur macOS reste
  lui aussi dans `core/parallel.cpp`; une variable `OMP_NUM_THREADS` explicite
  ou une valeur CLI positive doit toujours être prioritaire.
- `LiveViewer` reste dans `app/` et observe un champ `const` ; il ne modifie
  jamais la solution, le pas de temps ou les conditions limites.
- L'absence de SFML doit laisser `pde_core`, `pde_solve` sans `--live` et tous
  les tests compilables.
- Le rendu ne doit pas allouer ni retraiter la topologie à chaque image : la
  triangulation d'affichage est préparée une fois, seuls scalaires/couleurs et
  vecteurs sont actualisés.
- En vue couplée, préparer aussi une seule fois la surface structurelle, la
  bijection conforme, la matrice contrainte et le groupe `Clamp`. Une image ne
  peut recalculer que les charges, le CG et les champs de contrainte.
- La palette structurelle reste distincte de celle du fluide et la grandeur
  affichée par défaut est von Mises, non négative. Ne jamais normaliser ou
  mélanger pression et contrainte sur une échelle commune.
- Les diagnostics Schlieren et vorticité utilisent les gradients primitifs P2
  non limités via `CompressibleFlowDiagnostics`. Leurs buffers restent
  préalloués et leur calcul n'est lancé qu'aux images effectivement affichées.
- Le VTK conserve `density_gradient_magnitude` et `vorticity` sous forme brute.
  La normalisation par maximum de `schlieren`, la normalisation robuste de
  `schlieren-dark`, leurs contrastes et la compression signée de la vorticité
  appartiennent uniquement au visualiseur. Pour `vorticity`, trier les
  magnitudes dans le buffer préalloué, conserver `s=max(q90, q99,5/256)` et
  `L=q99,5`, puis appliquer `asinh(omega/s)/asinh(L/s)` ; ne pas lisser les
  valeurs entre cellules sans un contrat de reconstruction distinct.
- Le placement des vecteurs dépend des coordonnées écran, jamais de l'ordre des
  cellules dans le fichier. Une ancre doit appartenir à la cellule fluide qui
  l'alimente ; les obstacles et l'extérieur du domaine restent vides. Une seule
  cellule alimente une ancre et le résultat reste déterministe.
- `live_viewer_sampling.hpp` reste indépendant de SFML afin que densité,
  espacement, zones vides et dimensions des flèches soient testables sans
  ouvrir de fenêtre.
- Fermer la fenêtre ne doit pas annuler silencieusement le calcul.
- `pde_mesh_quality` reste un orchestrateur mince autour de
  `analyze_mesh_quality`. Les formules géométriques vivent dans `pde_core` et
  leurs cas exacts sont testés sans lancer la CLI.
- Toute comparaison de sillage documente corde et direction du courant. Ne pas
  comparer un coût ou une taille absolue entre deux domaines d'étendue
  différente sans le signaler.
- Toute génération NACA paramétrée passe par `GmshNacaMeshRequest` : ne jamais
  reconstruire une commande avec `system`, un shell ou une chaîne concaténée.
- Le runner Gmsh refuse d'écraser une sortie. Une évaluation d'optimisation lui
  fournit un chemin de travail unique et conserve séparément les artefacts
  utiles au diagnostic.
- À résolution fixée, une variation de forme doit conserver nombres,
  connectivité et tags. Toute rupture de cette topologie invalide les
  différences et doit arrêter l'évaluation au lieu d'être masquée.
- Une sortie Gmsh n'est utilisable qu'après code retour nul, import par
  `GmshReader`, validation `Mesh2d` et contrôle entièrement quadrangulaire.
- Conserver la frontière typée du runner : `GmshExecutionError` est fatale,
  tandis que seule `NacaMeshValidationError` peut devenir une infaisabilité de
  forme. Ne jamais capturer leur base commune `std::runtime_error` pour décider
  du backtracking.
- `pde_optimize_naca` travaille dans `[0,1]^3` ; la conversion physique m/p/t
  reste centralisée dans `naca_optimization.cpp`. Ne pas différencier un mélange
  implicite de coordonnées physiques et normalisées.
- Les colonnes de gradient de `result.csv` portent le suffixe `_norm` tant que
  les dérivées sont calculées dans `[0,1]^3`. Une colonne sans ce suffixe doit
  contenir une dérivée réellement convertie dans les coordonnées physiques.
- Chaque évaluation CFD d'optimisation reste froide afin de garder un objectif
  déterministe. Le prolongement grossier→fin existe dans
  `transfer_conservative_solution`, mais ne doit être raccordé à l'optimiseur
  qu'avec une politique de convergence et de cache testée. Ne jamais ajouter
  un warm-start par simple copie d'indices.
- Appliquer `analyze_mesh_quality` avant la construction du solveur et écrire
  les quatre extrema dans `evaluations.csv`. Une violation de seuil est une
  infaisabilité de candidat ; une exception interne du solveur reste fatale et
  tracée, elle ne doit pas être transformée en backtracking silencieux.
- Le budget de solves CFD est dur. Ne pas le contourner en relançant une valeur
  hors du cache de `FiniteDifferenceObjective`.
- `pde_transfer_checkpoint` reste un orchestrateur mince : lecture/écriture
  dans `io`, prolongement dans `numerics`. Préserver manifest, horloge et gaz,
  refuser l'écrasement de la source et afficher tous les compteurs de repli,
  positivité, aires et erreur des moyennes.
- `pde_fsi` reste un orchestrateur. Les formules CST/CSR/CG vivent dans `fem`,
  l'appariement et la conservation dans `coupling`, et les charges par face
  dans `numerics` ; ne pas les recopier dans `main`.
- Restaurer le manifest du checkpoint avant de reconstruire les conditions
  limites. Les charges structurelles proviennent de `compute_wall_face_loads`
  et du flux actif, jamais d'une seconde pression calculée dans l'application.
- Par défaut, retirer face par face la pression `p_inf` de la référence cible du
  checkpoint. `--pressure-reference` peut la remplacer et
  `--absolute-pressure` désactive le retrait ; les deux options explicites sont
  mutuellement exclusives. Le choix doit rester visible dans la sortie texte.
- Les charges transférées restent en N/m jusqu'à l'orchestrateur. Multiplier
  exactement une fois par l'épaisseur pour le second membre et le VTK nodal ;
  la rigidité FEM contient séparément la même épaisseur.
- Exiger des triangles géométriques linéaires, les enrichir par l'espace P2
  partagé, puis exiger une interface conforme complète et le groupe exact
  `Clamp`. Ne pas approximer une interface incompatible, ignorer un quad,
  inventer un support ou accepter `MaximumIterations` du CG.
- Le couplage actuel est statique et à sens unique. Ne pas annoncer une FSI
  bidirectionnelle avant transfert de déplacement, ALE, relaxation et critère
  de convergence d'interface vérifiés ; ne pas annoncer de dynamique sans
  matrice de masse et intégrateur structurel qualifiés.
- La vue couplée est une suite d'équilibres quasi-statiques synchronisés aux
  images. Elle ne doit jamais être décrite comme une évolution mécanique
  temporelle, même si ses couleurs changent pendant la CFD.

Après modification, vérifier `pde_solve --help`, un maillage généré, une erreur
d'option, un build `PDE_ENABLE_LIVE_VIEWER=OFF`, un smoke SFML avec
`--live-no-hold` et, si pertinent, un maillage Gmsh historique. Pour `pde_fsi`,
vérifier aussi `--help`, pression incrémentale et absolue, interface décalée,
quad structurel, absence de `Clamp`, non-convergence CG et sortie VTK réelle.
