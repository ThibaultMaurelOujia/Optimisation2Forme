# Feuille de route acoustique 3D

Cette feuille de route fixe l'ordre des travaux. Une ligne future ne prouve
aucune fonctionnalité ; seul `STATUS.md` décrit l'état réel.

## Jalon A0 — socle structuré CPU — actif

- grille cartésienne, indexation contiguë et protections de taille ;
- scène voxelisée par boîtes et patches muraux ;
- FDTD pression seule d'ordre nominal deux ;
- CFL explicite, source de Ricker et microphones ;
- paroi rigide/résistive constante ;
- CSV, VTK et analyse de Schroeder large bande ;
- tests locaux de contrats, mode axial, passivité et RT synthétique.

Sortie du jalon : Debug, Release et sanitizers documentés, sans CUDA.

## Jalon A1 — vérification numérique CPU

1. étendre aux modes obliques la convergence axiale déjà testée sur trois
   raffinements ;
2. compléter l'ordre observé de fréquence par la phase et le champ ;
3. tube d'impédance et coefficient de réflexion complexe ;
4. sensibilité à la position sub-voxel des obstacles ;
5. benchmark CPU séquentiel/OpenMP reproductible.

Ce jalon précède toute affirmation de précision à 2 kHz.

## Jalon A2 — backend CUDA qualifié

1. compilation optionnelle sans polluer l'API CPU ;
2. erreur claire si CUDA est imposé mais indisponible ;
3. champs denses, noyau intérieur et traitement compact des bords ;
4. échantillonnage des microphones sur GPU ;
5. parité CPU/GPU sur la matrice de validation ;
6. Compute Sanitizer ;
7. benchmark incluant puis excluant transferts et sorties.

Une version CUDA écrite sur le Mac actuel reste non validée jusqu'à ce jalon.

## Jalon A3 — scène de chambre reproductible

- fichier de configuration versionné avec unités explicites ;
- dimensions réelles et convention de coordonnées ;
- source et plusieurs microphones ;
- lit, matelas et tête de lit voxelisés ;
- tapis, fenêtre et rideau plaqué sous forme de patches ;
- audit des objets disparus ou déformés par le pas de grille ;
- sorties et manifeste de simulation reproductibles.

Le cas public `cases/bedroom` fournit des données fictives pour éprouver le
format. Un cas réel utilisera ses propres dimensions et mesures.

## Jalon A4 — matériaux dépendants de la fréquence

- loi d'impédance complexe passive avec état de bord compact ;
- fit de données mesurées ou publiées, avec plage de validité ;
- tests de réflexion amplitude/phase et stabilité longue durée ;
- matériaux distincts pour murs, fenêtre, matelas, tapis et rideau ;
- modèle explicite de lame d'air du rideau si son effet est significatif.

La formulation suivra une référence publiée et préservera la passivité ; un
coefficient d'absorption par bande ne sera pas injecté directement comme une
constante instantanée.

## Jalon A5 — analyse acoustique par bande

- filtres octave et tiers d'octave vérifiés ;
- EDT, T20, T30, plage dynamique et `R²` ;
- spectres, modes et cartes spatiales ;
- protocole compatible ISO 3382-2 ou écarts documentés ;
- export d'un rapport comparant mesure et simulation.

## Jalon A6 — calibration et validation de la chambre

1. importer les réponses impulsionnelles brutes ;
2. estimer l'incertitude et la répétabilité ;
3. séparer positions de calibration et de validation ;
4. comparer `2 cm`, `1 cm` et un contrôle fin ciblé ;
5. caractériser les bandes de haute fréquence où la réverbération longue est
   reproductible ;
6. proposer des modifications de tapis/rideaux/panneaux seulement après la
   validation du modèle.

## Jalon A7 — confort d'usage

- checkpoints/restart pour les calculs longs ;
- visualisation temps réel optionnelle avec coût plafonné ;
- coupes 2D et isosurfaces ;
- campagnes paramétriques et cache des géométries ;
- comparaison automatique de plusieurs traitements acoustiques.

Ces fonctions n'ont pas priorité sur la vérification physique.

## Hors périmètre jusqu'à preuve du besoin

- maillage curviligne ou AMR ;
- acoustique non linéaire ;
- interaction vibratoire complète avec murs et mobilier ;
- lancer de rayons hybride aux hautes fréquences ;
- multi-GPU ou MPI.

Ils pourront être réévalués après profilage et après deux cas qui exigent la
même abstraction.
