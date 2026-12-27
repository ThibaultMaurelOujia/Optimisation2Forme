# Consignes IA — tests

## Règles

- Un test doit échouer pour une raison mathématique ou contractuelle précise.
- Comparer avec une solution exacte, un invariant ou une référence indépendante,
  pas avec une image jugée visuellement.
- Employer des tolérances justifiées et relatives à l'échelle de la grandeur.
- Ne pas assouplir une tolérance sans expliquer la variation numérique.
- Tester les rejets des formats et états invalides autant que les cas heureux.
- Les fixtures restent petites ; les maillages et sorties lourds vivent hors
  dépôt.
- Une correction de bug commence idéalement par un test qui reproduit l'échec.
- La logique géométrique du visualiseur doit être testée sans fenêtre ni
  comparaison d'image ; le smoke SFML vérifie séparément l'intégration réelle.
- Les suites CTest ordinaires restent forcées à un thread. Un test de
  parallélisme doit configurer explicitement ses threads, comparer à l'oracle
  séquentiel et restaurer un état de runtime sûr avant de terminer.

## Portes de validation

- changement local pur : Debug et test ciblé ;
- parsing/topologie/mémoire : Debug + ASan/UBSan ;
- schéma numérique : Debug + Release + sanitizers + cas de vérification ;
- parallélisme : mêmes portes, test bit à bit 1/n threads, smoke Release à n
  threads et compilation séparée avec `PDE_ENABLE_OPENMP=OFF` ;
- optimisation : mêmes résultats dans la tolérance, benchmark Release avant et
  après, machine et configuration consignées.
- FEM : matrice constitutive et élémentaires exactes, modes rigides, patch test,
  énergie, convergence du solveur et rejets ; conserver l'étude manufacturée
  P2 sur au moins trois raffinements avant d'annoncer un ordre.
- couplage : conservation séparée de la force et du moment, bijection complète,
  unité par envergure et rejets géométriques ; vérifier ensuite l'intégration
  réelle avec une interface Gmsh r1/r2 sans confondre qualité de maillage et
  validation mécanique.
- vue couplée : tester sans fenêtre la palette structurelle, le cache
  d'interface, la linéarité de deux instantanés et les collisions de chemins ;
  réserver l'ouverture SFML à un smoke manuel `--live-no-hold`.
- FSI statique bout en bout : dossier temporaire unique, CFD strictement
  courte et sans `--live`, checkpoint réel, pression incrémentale par défaut et
  comparaison VTK `t=1/2`. Conserver l'oracle dimensionnel force ×2 et champs
  mécaniques invariants dans les trois configurations de compilation.

Un test passant prouve uniquement son contrat. Il ne suffit pas à qualifier
une famille complète d'EDP.
