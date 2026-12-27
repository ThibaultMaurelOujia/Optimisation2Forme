# Consignes IA — optimisation de forme

- Vérifier tout gradient adjoint par différences finies directionnelles sur le
  même résidu discret et la même géométrie.
- Conserver le contrôle composante par composante pour localiser une erreur,
  puis employer `check_objective_gradient_direction` pour le test de produit
  scalaire adjoint. La direction y est normalisée automatiquement. Une variable
  fixe porte `checked=false` et `checked_count` doit être examiné.
- Employer des perturbations relatives aux échelles des variables ; ne jamais
  partager un `eps` absolu entre cambrure, position et état conservatif.
- Fournir l'objectif moderne sous forme `OptimizationObjective`. `value()` ne
  doit ni construire un adjoint ni calculer un gradient ; la recherche Armijo
  l'appelle sur tous les essais, y compris ceux qui seront rejetés.
- Garantir que `value()` et `value_and_gradient()` retournent exactement les
  mêmes bits pour la valeur faisable d'un même point candidat. Armijo traite
  toute divergence comme une erreur de contrat, pas comme un pas à réduire.
- Retourner `Infeasible` uniquement pour une géométrie, un maillage ou un état
  attendu mais inadmissible. Une valeur non finie, une mauvaise dimension ou
  un échec de programmation reste une erreur et ne doit pas être caché derrière
  le backtracking.
- Pour `FiniteDifferenceObjective`, donner une option par variable et exprimer
  `reference_scale` dans les coordonnées réellement optimisées. Une variable
  normalisée utilise normalement l'échelle `1`. Ne pas vider le cache entre
  `value()` et `value_and_gradient()` au même point.
- Dimensionner `maximum_cache_entries` selon le nombre de paramètres et les
  essais de la recherche linéaire ; ne pas remplacer l'éviction FIFO par un
  ordre dépendant du hachage ou de l'exécution.
- Conserver le stencil centré dans l'intérieur et le stencil unilatéral à trois
  points aux bornes. Si l'infaisabilité force un repli, ne jamais fabriquer un
  gradient avec deux pas asymétriques présenté comme ordre deux.
- Refuser une géométrie ou un maillage inversé avant d'appeler le solveur.
- Conserver séparés objectif, paramétrisation, déformation du maillage,
  solveur direct, adjoint et algorithme d'optimisation.
- Une itération n'est acceptée qu'après une recherche linéaire et le contrôle
  des bornes ; le signe du gradient seul n'est pas un algorithme suffisant.
- Purger l'historique L-BFGS lorsque l'ensemble actif change. Ne jamais
  réinterpréter `StagnatedStep` comme une convergence KKT.
- Le point d'un gradient-check doit déjà respecter ses bornes ; seul
  l'optimiseur projette son point initial.
- Ne pas qualifier un optimum obtenu avec un état direct non convergé.
- Construire tout objectif de forces depuis
  `CompressibleFiniteVolumeOperator::compute_aerodynamic_loads`. Ne pas
  réintégrer la pression des cellules propriétaires dans le composant
  d'optimisation : cela ne serait pas le flux discret effectivement résolu.
- Fixer explicitement la direction amont, la longueur de référence et les tags
  du profil. Une variation d'incidence ne doit pas conserver des axes `x/y`
  interprétés implicitement comme traînée/portance.
- Les tests analytiques du noyau d'optimisation ne valident pas un gradient
  aérodynamique.
