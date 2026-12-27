# AGENTS.md — acoustique 3D structurée

## Mission

Développer un simulateur spécialisé d'acoustique linéaire 3D sur grille
cartésienne structurée, destiné en premier lieu à une chambre meublée. Ce
sous-projet privilégie la localité mémoire, un oracle CPU reproductible et un
backend CUDA qualifiable séparément. Il reste autonome par rapport au solveur
CFD/FEM non structuré situé à la racine.

Une animation plausible, un pic spectral ou un temps de réverbération proche
d'une mesure ne constitue pas une validation. Toute capacité acoustique doit
être associée à un test quantitatif et à une étude de raffinement adaptée.

## Sources de vérité locales

1. `docs/NUMERICS.md` décrit exactement le modèle et les schémas actifs.
2. `docs/ARCHITECTURE.md` fixe les responsabilités et les données chaudes.
3. `STATUS.md` borne ce qui est réellement implémenté et qualifié.
4. `docs/VALIDATION.md` définit les preuves attendues.
5. `docs/ROADMAP.md` décrit le futur ; elle ne prouve aucune fonctionnalité.
6. `README_IA.md` contient le protocole de reprise sans contexte.

Les consignes du `AGENTS.md` racine continuent de s'appliquer. En cas de
contradiction, la règle la plus restrictive prévaut.

## Invariants d'ingénierie

- C++20, CMake et Ninja ; avertissements stricts traités comme des erreurs.
- Documentation et commentaires en français ; identifiants en anglais.
- Indices 32 bits et tableaux contigus dans les boucles chaudes.
- L'indice `x` varie le plus vite : `cell = (k * ny + j) * nx + i`.
- Pas de CSR pour le stencil volumique régulier. Des listes compactes sont
  admises uniquement pour les cellules de bord ou les objets clairsemés.
- Aucun polymorphisme virtuel, parsing, allocation ou recherche par chaîne
  dans une boucle temporelle.
- Le CPU en double est l'oracle numérique. Une optimisation CUDA doit être
  comparée à cet oracle avant d'être déclarée valide.
- Une exécution demandant explicitement CUDA doit échouer clairement si le
  backend ou le périphérique n'est pas disponible ; aucun repli silencieux.
- La condition CFL est vérifiée et refusée si elle est invalide ; ne jamais
  masquer une instabilité par un écrêtage silencieux.
- Une impédance doit être passive et documentée. Ne pas inventer un matériau
  depuis son nom ni confondre absorption à incidence normale, champ diffus et
  impédance complexe dépendante de la fréquence.
- Le tapis, le matelas et un rideau plaqué sont des conditions de surface dans
  le modèle actif. Un rideau avec lame d'air ne doit pas être assimilé à un
  simple patch sans étude spécifique.
- Les dimensions, positions de source/microphone et propriétés de matériaux
  d'une chambre réelle ne sont jamais devinées.
- Ne pas annoncer une précision à 2 kHz depuis le seul nombre de points par
  longueur d'onde : mesurer la dispersion et comparer plusieurs pas de grille.

## Workflow obligatoire

1. Lire `README.md`, `README_IA.md`, `STATUS.md`, puis les trois documents
   `docs/ARCHITECTURE.md`, `docs/NUMERICS.md` et `docs/VALIDATION.md`.
2. Inspecter l'état Git à la racine sans écraser les changements existants.
3. Rétablir la baseline CPU autonome avant toute modification.
4. Nommer un objectif borné et son oracle avant d'écrire le code.
5. Ajouter ou adapter le test avec l'implémentation.
6. Compiler et tester au minimum en Debug et Release, CPU séquentiel.
7. Exécuter ASan/UBSan pour toute modification de topologie, mémoire, parsing
   ou parallélisme.
8. Pour CUDA, conserver le test CPU, ajouter une comparaison CPU/GPU et lancer
   Compute Sanitizer sur une machine NVIDIA.
9. Pour un changement numérique, exécuter une solution exacte, un mode propre
   ou une étude de raffinement ; l'ordre nominal ne suffit pas.
10. Synchroniser `STATUS.md`, `docs/NUMERICS.md` et `docs/VALIDATION.md` avec les
    preuves réellement exécutées.

Commandes CPU de référence depuis ce dossier :

```sh
cmake --preset debug -DACOUSTICS_CUDA=OFF
cmake --build --preset debug
ctest --preset debug --output-on-failure

cmake --preset release -DACOUSTICS_CUDA=OFF
cmake --build --preset release
ctest --preset release --output-on-failure
```

## Définition de terminé

Une évolution n'est terminée que si le contrat, les unités, l'implémentation,
les rejets, les tests et la documentation concordent. Une simulation de
chambre exige en plus une convergence de grille, une analyse de réponse
impulsionnelle reproductible et une comparaison à des mesures non utilisées
pour ajuster les mêmes paramètres.
