# Composant entrées/sorties

Le lecteur actif accepte Gmsh MSH 2.2 et 4.1 ASCII avec lignes, triangles et
quadrilatères linéaires. Il convertit les tags de nœuds externes en identifiants
compacts et conserve les noms physiques de frontières.

L'écrivain produit un VTK legacy ASCII contenant densité, pression, Mach et
vitesse par cellule. Quand l'état aérodynamique de référence lui est fourni,
il ajoute le coefficient de pression `pressure_coefficient`, calculé avec la
pression dynamique physique. Il peut aussi recevoir les champs P2 précalculés
`density_gradient_magnitude` et `vorticity`. L'écrivain ne les recalcule ni ne
les normalise : les formats de fichiers restent isolés du solveur. Maillage,
solution, champs dérivés et état de référence sont entièrement validés avant
toute création de sortie. Le contenu est ensuite écrit dans un temporaire
unique du même dossier, fermé et renommé atomiquement ; une donnée non finie,
une écriture incomplète ou un échec d'installation conserve le fichier cible
préexistant et supprime le temporaire.

Le chemin structurel `write_legacy_structural_vtk` suit la même transaction
atomique. Il écrit aux nœuds les vecteurs `displacement` et
`transferred_force`, puis aux cellules les scalaires `strain_xx`,
`strain_yy`, `engineering_shear_xy`, `stress_xx`, `stress_yy`, `stress_xy` et
`von_mises`. Le chemin actif écrit six nœuds par cellule avec le type VTK 22
`QUADRATIC_TRIANGLE`; les champs cellulaires P2 sont évalués au centroïde par
l'orchestrateur. Ces champs sont fournis par l'orchestrateur/FEM : l'écrivain ne
recalcule ni déformation, ni contrainte, ni norme. Toutes les cellules doivent
être triangulaires et chaque vue doit avoir exactement l'effectif attendu,
avec des valeurs finies, avant la création du temporaire.

Le format binaire checkpoint compressible v1 est distinct du VTK. Il embarque le maillage
compact minimal, le champ conservatif SoA exact, le gaz, le temps physique, le
nombre de pas acceptés et un manifest de configuration fourni par
l'orchestrateur. Le format binaire est versionné, little-endian et protégé par
SHA-256. Les empreintes séparées du maillage et de la configuration permettent
de refuser un restart strict incompatible. Le manifest courant de `pde_solve`
est en v2 et comprend notamment la longueur de référence de `CL/CD`; sa version
est indépendante de celle de l'enveloppe binaire.

L'écriture crée exclusivement un temporaire unique `.partial.XXXXXX` dans le
même dossier, synchronise et ferme son contenu, puis le renomme atomiquement
sur la cible. Deux écrivains ne partagent donc jamais le même temporaire et un
ancien fichier `.partial` préexistant n'est ni ouvert, ni supprimé. En cas
d'échec, seul le temporaire créé par l'appel courant est nettoyé.

Sous Windows, `windows_temporary_file.hpp` réserve un nom dans le répertoire
cible avec `CREATE_NEW`, synchronise le contenu avec `FlushFileBuffers` et
installe le fichier avec `MoveFileExW`. Le verrou du record emploie
`LockFileEx`. Le format binaire reste identique.

Le checkpoint record réemploie exactement cette enveloppe. Un verrou adjacent
`.record.lock` sérialise les écrivains, y compris entre processus. Sous ce
verrou, le record existant est relu et entièrement validé ; il est remplacé
seulement par un temps physique supérieur, ou à temps égal par un nombre de pas
supérieur. Un fichier incompatible ou corrompu provoque une erreur et reste
intact pour diagnostic.

Le VTK reste un format de visualisation : ses champs primitifs dérivés ne
constituent jamais une source de redémarrage. Le VTK structurel ne conserve pas
non plus la matrice, les contraintes de Dirichlet ou l'état nécessaire à une
reprise FEM.
