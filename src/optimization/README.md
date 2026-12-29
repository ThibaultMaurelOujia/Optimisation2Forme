# Optimisation de forme

Ce composant contient le socle indépendant du solveur direct : optimisation
bornée projetée L-BFGS avec ensemble actif, recherche linéaire d'Armijo et
repli vers le gradient projeté, audits composante et directionnel des gradients,
objectif total par différences finies et géométrie NACA 4 chiffres correcte
dans la normale à la ligne de cambrure.

## Contrat d'objectif

`OptimizationObjective` sépare deux opérations :

- `value()` calcule seulement la valeur scalaire requise par les essais
  d'Armijo ;
- `value_and_gradient()` calcule la valeur et son gradient uniquement au point
  initial et aux points candidats qui satisfont déjà Armijo.

Au point candidat accepté par le test scalaire, les deux chemins doivent
retourner une valeur identique bit à bit. Cette exigence est volontaire : le
cache des différences finies et l'adaptateur historique la garantissent, et
elle empêche qu'un objectif non déterministe ou formulé différemment dans les
deux callbacks soit accepté grâce à la seule marge d'Armijo. Une divergence
est une erreur de contrat immédiate, jamais un motif de backtracking.

Les compteurs de `OptimizationResult` distinguent ces appels. Une évaluation
géométriquement ou physiquement impossible retourne explicitement le statut
`Infeasible`. La recherche linéaire réduit alors son pas ; une valeur faisable
non finie reste une erreur de contrat et n'est jamais assimilée à une simple
infaisabilité. L'ancien `DifferentiableObjective` reste accepté par un
adaptateur mémorisé. Cet adaptateur évite les doubles appels au même point,
mais ne peut évidemment pas éviter le gradient déjà calculé par l'ancien
callback pendant un essai rejeté.

## Différences finies totales

`FiniteDifferenceObjective` transforme un `ScalarObjective` en
`OptimizationObjective`. Pour la variable `i`, il emploie

```text
h_i = relative_step_i * max(abs(x_i), reference_scale_i).
```

Le stencil est centré à deux points dans l'intérieur et unilatéral à trois
points près d'une borne. Les variables fixées par deux bornes égales portent
un gradient projeté nul. Si une perturbation est implicitement infaisable, le
calcul essaie déterministement l'autre stencil puis réduit le pas ; si aucun
stencil d'ordre deux n'existe, toute l'évaluation avec gradient est marquée
infaisable afin que l'optimiseur puisse poursuivre son backtracking.
Les coefficients quadratiques utilisent les abscisses effectivement
représentées en virgule flottante, et non le pas nominal : un arrondi à l'ULP
ne fausse donc pas silencieusement le dénominateur.

`reference_scale_i=1` est le choix naturel pour une variable adimensionnée ou
normalisée. Pour une variable physique, cette échelle doit être exprimée dans
la même unité que `x_i`. Le gradient retourné est toujours celui des
coordonnées reçues par le callback : une normalisation affine respecte donc
directement la règle de chaîne.

Les valeurs scalaires, faisables comme infaisables, sont mémorisées dans une
table ordonnée indexée par les bits IEEE du vecteur de variables. Le point central est
ainsi partagé par `value()` et `value_and_gradient()`, et deux calculs répétés
produisent le même ordre d'appels et les mêmes résultats. Les statistiques du
cache sont exposées pour les tests et futurs compteurs CFD. Sa capacité est
bornée à `maximum_cache_entries` (`4096` par défaut) avec une éviction FIFO
déterministe ; l'adaptateur historique ne conserve que son dernier point.

Les profils NACA tournent autour d'un pivot de corde configurable, au quart de
corde par défaut. Les différences finies restent d'ordre deux à une borne et
ignorent explicitement les variables fixées par des bornes égales.

Il remplace la descente au seul signe du gradient et les perturbations absolues
fixes du prototype historique. Le noyau numérique extrait des forces de
pression et visqueuses cohérentes avec ses flux, puis les projette en `CL/CD`
dans le repère du courant. `FiniteDifferenceObjective` fournit la
différentiation externe utilisée par le raccord direct décrit ci-dessous ; ni
ce noyau ni son smoke ne suffisent à qualifier un optimum aérodynamique.

Le support d'application régénère de façon sûre la famille
`naca2412_multiblock.geo`, impose qualité et topologie fixes, lance la
convergence stationnaire NS, extrait les charges du flux actif et fournit
`J=CD+w(CL-CLcible)^2` à `FiniteDifferenceObjective`. La commande
`pde_optimize_naca` relie ainsi le gradient total au L-BFGS borné. Chaque
évaluation repart volontairement à froid ; aucune stratégie de reprise entre
formes n'est encore qualifiée. Le smoke d'intégration prouve le câblage, pas la
convergence physique, l'indépendance en maillage ni la qualité d'un optimum.
Le gradient final est dérivé dans les variables normalisées et apparaît donc
sous les noms `gradient_m_norm`, `gradient_p_norm` et `gradient_t_norm` dans
`result.csv`.

## Adjoint discret stationnaire

`solve_discrete_adjoint` résout le système transposé d'une Jacobienne CSR avec
GMRES redémarré et préconditionnement ILU(0) ou ILU(1) en monocouche. La variante `solve_direct_adjoint` fournit
le système transposé équilibré à une fonction de résolution externe, par
exemple l'adaptateur CUDA. Les deux vérifient le résidu relatif du
système original. Dans le chemin CFD, la linéarisation et le calcul des
dérivées de forme restent dans la couche d'application. L'option
`--gradient-method adjoint` sélectionne ce chemin et réemploie le L-BFGS
borné. Les différences finies totales restent disponibles pour contrôler
les sensibilités. Voir [la méthode et ses tests](../../docs/SHAPE_OPTIMIZATION.md).

## Suivi des points retenus

`AcceptedDesignObserver` reçoit le numéro d'itération, les coordonnées
normalisées et l'objectif du point initial faisable, puis de chaque point
accepté avec gradient disponible. Les essais intermédiaires, maillages
perturbés et points rejetés n'appellent jamais cet observateur.
