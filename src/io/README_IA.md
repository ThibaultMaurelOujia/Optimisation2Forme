# Consignes IA — entrées/sorties

## Fichiers

- import : `include/pde/io/gmsh_reader.hpp`, `src/io/gmsh_reader.cpp` ;
- export : `include/pde/io/vtk_writer.hpp`, `src/io/vtk_writer.cpp` ;
- checkpoint : `include/pde/io/checkpoint.hpp`, `src/io/checkpoint.cpp` ;
- fixtures : `tests/data/`.

## Invariants à préserver

- Refuser explicitement binaire, version ou élément non supporté.
- Vérifier compteurs de blocs, références de nœuds et duplications de tags.
- Ne jamais propager les tags Gmsh dispersés comme indices internes.
- Les fixtures versionnées restent minuscules et lisibles.
- Aucun calcul physique ou choix automatique de schéma dans cette couche.
- Les diagnostics additionnels sont fournis sous forme de vues constantes,
  contrôlées contre le nombre de cellules et refusées s'ils contiennent une
  valeur non finie. Ne jamais reconstruire un gradient dans l'écrivain.
- Pour le VTK structurel, garder déplacements et forces aux nœuds P2, puis
  déformations/contraintes évaluées aux cellules. Valider ensemble les
  sept champs cellulaires, leur finitude et la topologie triangulaire avant de
  créer le fichier ; ne jamais recalculer von Mises dans `io`.
- Une écriture partielle ou impossible produit une erreur descriptive.
- Pour le VTK, prévalider toutes les grandeurs écrites avant de créer le
  temporaire unique du dossier cible. Fermer complètement ce temporaire avant
  le renommage atomique et le supprimer sur toute exception ; ne jamais ouvrir
  directement le fichier cible en troncature.
- Un checkpoint ne remplace le fichier cible qu'après validation, écriture et
  synchronisation complètes d'un temporaire unique créé exclusivement dans le
  même dossier. Un appel ne supprime jamais un temporaire qu'il n'a pas créé.
- Un checkpoint record compare d'abord le temps physique, puis le nombre de pas
  en cas d'égalité. Garder le verrou interprocessus pendant lecture, contrôle de
  compatibilité et installation ; ne jamais écraser silencieusement un record
  corrompu, incompatible ou plus avancé.
- Le format checkpoint reste autonome, versionné et à tailles bornées. Refuser
  magic/version inconnus, sections incohérentes, troncature, octets superflus,
  empreinte invalide et état non physique avant de modifier un solveur.
- L'empreinte du maillage porte sur coordonnées, ordre compact, connectivité,
  tags et noms de frontière. Une simple égalité du nombre de cellules ne
  suffit jamais.
- Le manifest de configuration est opaque pour `io`, mais non vide et inclus
  avec le gaz dans son empreinte. Sa forme canonique relève de l'orchestrateur.
- Ne jamais utiliser une sortie VTK comme checkpoint : elle ne conserve ni
  l'énergie conservative exacte, ni l'horloge, ni les contrats de compatibilité.
- Ne pas utiliser le VTK structurel comme reprise FEM : il ne contient ni le
  système assemblé, ni les contraintes, ni le modèle de chargement.

## Validation attendue

Toute évolution du parser exige une fixture positive, une entrée malformée de
rejet et ASan/UBSan. Pour le checkpoint, vérifier en plus un round-trip
bit-à-bit, une corruption, une troncature et une reprise continue depuis un pas
accepté. Vérifier aussi deux écrivains concurrents, la préservation d'un
`.partial` hostile et le nettoyage après un renommage impossible. Tester
également un maillage réel hors dépôt sans le copier dans le projet. Les sorties
volumineuses vont sous `/private/tmp/pde-*`; les records explicitement demandés
comme persistants peuvent vivre sous `saved_checkpoints/`, qui reste ignoré.
