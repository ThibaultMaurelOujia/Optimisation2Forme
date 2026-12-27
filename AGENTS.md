# AGENTS.md

## Mission

Construire un solveur d'EDP généraliste, fiable et performant, en commençant
par les équations de Navier–Stokes compressibles 2D sur maillages non
structurés. Le projet actif doit rester plus simple, plus testable et plus
explicite que les prototypes historiques sous `Projet_CFD` et `Projet_FEM`.

Une EDP n'est jamais déclarée « prise en charge » avant l'existence d'un cas
de vérification quantitatif. Une simulation qui produit une image n'est pas
une validation numérique.

## Sources de vérité

1. `docs/NUMERICS.md` définit les schémas effectivement implémentés.
2. `docs/ARCHITECTURE.md` définit les responsabilités des couches actives.
3. `STATUS.md` décrit ce qui fonctionne réellement et les limites connues.
4. `docs/ROADMAP.md` décrit le futur ; il ne prouve aucune fonctionnalité.
5. Les anciens projets CFD/FEM sont des références, jamais du code à recopier
   en bloc.

La documentation la plus locale prime pour les invariants d'un composant,
tant qu'elle ne contredit pas `docs/NUMERICS.md` ou `STATUS.md`. Avant de
modifier un dossier, lire son `README.md` et son `README_IA.md` lorsqu'ils
existent.

## Reprise sans contexte

Si la conversation antérieure ou le contexte de travail est absent :

1. ne déduire aucune capacité depuis le seul nom du projet ;
2. suivre intégralement la section « Protocole de reprise » de `README_IA.md` ;
3. exécuter la validation de référence avant toute modification ;
4. choisir un seul composant dans la carte de `docs/README.md` ;
5. lire ses consignes locales et vérifier ses limites dans `STATUS.md` ;
6. conserver les modifications utilisateur déjà présentes ;
7. ne reprendre la roadmap qu'après avoir rétabli un état local passant.

## Workflow obligatoire

1. Lire `README.md`, `README_IA.md`, `STATUS.md`, `SUIVI_AVANCEMENT.md` et la
   documentation du composant concerné.
2. Inspecter `git status --short --branch` si le dossier est un dépôt Git.
3. Nommer un composant et un objectif de vérification bornés.
4. Lire uniquement les anciens fichiers utiles à ce composant.
5. Ajouter ou adapter les tests avec le code de production.
6. Compiler en Debug et Release ; lancer les tests concernés.
7. Lancer ASan/UBSan pour tout changement de parsing, mémoire, topologie ou
   parallélisme.
8. Exécuter un cas manufacturé, une solution exacte ou un benchmark de
   référence quand le schéma numérique change.
9. Mettre à jour `STATUS.md` et `SUIVI_AVANCEMENT.md` si les capacités, les
   limites ou les résultats changent.
10. Pour un maillage aérodynamique, comparer au moins deux raffinements avec
    `pde_mesh_quality` et le même observable physique avant de conclure.

Commandes de référence :

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug --output-on-failure
./tools/clang_format.sh --check
```

Avant de conclure une évolution numérique ou sensible à la mémoire :

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release --output-on-failure
cmake --preset sanitizers
cmake --build --preset sanitizers
ctest --preset sanitizers --output-on-failure
```

## Contraintes d'ingénierie

- C++20, CMake et Ninja. Les avertissements du projet sont des erreurs.
- Commentaires et documentation en français ; identifiants de code en anglais.
- Types en `PascalCase`, fonctions et variables en `snake_case`, membres privés
  suffixés par `_`.
- Identifiants compacts 32 bits et stockage contigu SoA/CSR dans les boucles
  chaudes. Les structures riches sont réservées à l'import et à la préparation.
- Aucun polymorphisme virtuel, allocation ou recherche par chaîne dans une
  boucle de faces/cellules sans mesure qui le justifie.
- Résultats déterministes à maillage, configuration et nombre de threads fixés.
- Ne pas masquer une densité/pression négative par un plancher silencieux :
  refuser l'état ou activer un mécanisme de positivité documenté et testé.
- Ne pas ignorer silencieusement un type d'élément, une condition limite ou un
  terme physique non pris en charge.
- Ne pas ajouter de dépendance de production sans expliquer pourquoi la
  bibliothèque standard est insuffisante, figer sa version et documenter sa
  licence.
- Ne pas versionner les maillages lourds, résultats, builds ou benchmarks. Les
  cas volumineux vivent hors dépôt ou sous `/private/tmp/pde-*`.
- Ne pas paralléliser avant d'avoir un oracle séquentiel vérifié et une mesure
  de performance reproductible.
- Pour un profil, préserver une topologie multibloc quadrangulaire alignée à
  la paroi et au sillage tant qu'une autre topologie n'a pas démontré une
  qualité et une convergence au moins équivalentes. Un remplissage triangulé
  générique ne remplace pas silencieusement un maillage construit et validé.
- Ne pas juger la qualité d'un maillage depuis son seul rendu. Contrôler au
  minimum jacobien/qualité native, non-orthogonalité, skewness, expansion,
  pas de paroi et support du bord de fuite, puis localiser les extrema.

## Définition de terminé

Un composant n'est terminé que lorsque son contrat, son implémentation, ses
tests, sa documentation, ses limites et ses mesures racontent la même histoire.
Pour un solveur, cela inclut au minimum conservation, ordre observé,
robustesse, reproductibilité et comparaison à une référence reconnue.
