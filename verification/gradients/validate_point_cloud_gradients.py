#!/usr/bin/env python3
"""Validation indépendante de gradients LS sur nuages 2D périodiques.

Le domaine est le tore [0, 1)^2. Les points sont obtenus par perturbation
aléatoire bornée d'une grille cartésienne : le nuage reste quasi-uniforme,
mais les symétries responsables de fausses superconvergences disparaissent.

La reconstruction est centrée sur chaque point et mise à l'échelle par le
rayon du stencil. Deux bases sont comparées :

  P1 : [xi, eta]
  P2 : [xi, eta, xi^2/2, xi*eta, eta^2/2]

Les systèmes pondérés sont résolus par SVD (pas par équations normales).
"""

from __future__ import annotations

import argparse

import numpy as np

from gradient_validation_common import (
    ErrorAccumulator,
    parse_csv_floats,
    parse_csv_ints,
    print_results,
    smooth_periodic_field,
)


def make_jittered_cloud(n: int, jitter: float, seed: int) -> np.ndarray:
    """Crée n*n points quasi-uniformes périodiques avec jitter relatif à h."""
    logical_i, logical_j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    points = np.stack(
        ((logical_i + 0.5) / n, (logical_j + 0.5) / n), axis=-1
    )
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        points += (jitter / n) * rng.uniform(-1.0, 1.0, size=points.shape)
    return np.mod(points, 1.0).reshape((-1, 2))


def periodic_knn(
    points: np.ndarray, n: int, k: int, logical_radius: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule les k voisins périodiques dans une fenêtre logique sûre.

    Pour le jitter par défaut (<= 0.30 h), un rayon logique de 4 contient
    nécessairement les 15 plus proches voisins. Un contrôle exhaustif est
    effectué par ailleurs sur la plus petite grille perturbée.
    """
    if k >= (2 * logical_radius + 1) ** 2:
        raise ValueError("k trop grand pour la fenêtre logique")
    logical = np.arange(n * n, dtype=np.int64).reshape((n, n))
    candidates = []
    for di in range(-logical_radius, logical_radius + 1):
        for dj in range(-logical_radius, logical_radius + 1):
            if di == 0 and dj == 0:
                continue
            candidates.append(
                logical[(np.arange(n)[:, None] + di) % n,
                        (np.arange(n)[None, :] + dj) % n].reshape(-1)
            )
    candidate_ids = np.stack(candidates, axis=1)
    displacements = points[candidate_ids] - points[:, None, :]
    displacements -= np.rint(displacements)
    distance_2 = np.einsum("nki,nki->nk", displacements, displacements)
    local_ids = np.argpartition(distance_2, kth=k - 1, axis=1)[:, :k]

    # Le tri n'est pas nécessaire au LS, mais rend les diagnostics bit à bit
    # reproductibles pour un NumPy donné.
    selected_distance_2 = np.take_along_axis(distance_2, local_ids, axis=1)
    order = np.argsort(selected_distance_2, axis=1, kind="stable")
    local_ids = np.take_along_axis(local_ids, order, axis=1)
    neighbor_ids = np.take_along_axis(candidate_ids, local_ids, axis=1)
    selected_displacements = np.take_along_axis(
        displacements, local_ids[:, :, None], axis=1
    )
    return neighbor_ids, selected_displacements


def verify_knn_exhaustively(points: np.ndarray, neighbors: np.ndarray, k: int) -> None:
    """Vérifie la recherche locale face à une recherche O(N^2)."""
    deltas = points[None, :, :] - points[:, None, :]
    deltas -= np.rint(deltas)
    d2 = np.einsum("nmi,nmi->nm", deltas, deltas)
    np.fill_diagonal(d2, np.inf)
    exact = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
    for row in range(points.shape[0]):
        if set(neighbors[row].tolist()) != set(exact[row].tolist()):
            raise RuntimeError(f"la fenêtre logique manque un voisin à la ligne {row}")


def design_matrix(z: np.ndarray, degree: int) -> np.ndarray:
    if degree == 1:
        return z
    if degree == 2:
        xi = z[:, :, 0]
        eta = z[:, :, 1]
        return np.stack(
            (xi, eta, 0.5 * xi * xi, xi * eta, 0.5 * eta * eta), axis=2
        )
    raise ValueError("seuls les degrés 1 et 2 sont implémentés")


def reconstruct_gradient(
    values: np.ndarray,
    neighbor_ids: np.ndarray,
    displacements: np.ndarray,
    degree: int,
    weight_power: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruit le gradient et retourne aussi cond(A_pondéré)."""
    radii = np.linalg.norm(displacements, axis=2)
    scale = np.max(radii, axis=1)
    z = displacements / scale[:, None, None]
    matrix = design_matrix(z, degree)

    relative_radius = radii / scale[:, None]
    weights = relative_radius ** (-weight_power)
    # Une normalisation par ligne ne change pas le minimiseur et limite les
    # écarts de magnitude lorsque l'on explore plusieurs exposants.
    weights /= np.max(weights, axis=1, keepdims=True)
    sqrt_weights = np.sqrt(weights)
    weighted_matrix = matrix * sqrt_weights[:, :, None]
    rhs = (values[neighbor_ids] - values[:, None]) * sqrt_weights

    # SVD batched : solution robuste et conditionnement de la matrice de
    # conception elle-même (pas celui, au carré, des équations normales).
    u, singular_values, vh = np.linalg.svd(weighted_matrix, full_matrices=False)
    projected_rhs = np.einsum("nki,nk->ni", u, rhs)
    scaled_rhs = projected_rhs / singular_values
    coefficients = np.einsum("nji,nj->ni", vh, scaled_rhs)
    gradients = coefficients[:, :2] / scale[:, None]
    condition = singular_values[:, 0] / singular_values[:, -1]
    return gradients, condition


def polynomial_reproduction_test() -> float:
    """Teste que P2 reproduit un Taylor quadratique à l'arrondi près."""
    points = make_jittered_cloud(12, 0.28, 99173)
    neighbors, displacements = periodic_knn(points, 12, 15)
    gx = 1.7
    gy = -0.8
    hxx = 2.3
    hxy = -1.2
    hyy = 0.4
    local_difference = (
        gx * displacements[:, :, 0]
        + gy * displacements[:, :, 1]
        + 0.5 * hxx * displacements[:, :, 0] ** 2
        + hxy * displacements[:, :, 0] * displacements[:, :, 1]
        + 0.5 * hyy * displacements[:, :, 1] ** 2
    )

    # Le reconstructeur public prend un champ global. Ici les Taylor locaux
    # sont différents d'un champ global ; on résout donc directement les mêmes
    # systèmes pour ce test algébrique ciblé.
    radii = np.linalg.norm(displacements, axis=2)
    scale = np.max(radii, axis=1)
    matrix = design_matrix(displacements / scale[:, None, None], 2)
    u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
    projected_rhs = np.einsum("nki,nk->ni", u, local_difference)
    coefficients = np.einsum(
        "nji,nj->ni", vh, projected_rhs / singular_values
    )
    gradients = coefficients[:, :2] / scale[:, None]
    return float(np.max(np.abs(gradients - np.array([gx, gy]))))


def run_convergence(
    sizes: list[int],
    seeds: int,
    jitter: float,
    k: int,
    weight_powers: list[float],
) -> dict[tuple[int, float], list[dict[str, float]]]:
    configurations = [(degree, power) for degree in (1, 2) for power in weight_powers]
    output = {configuration: [] for configuration in configurations}

    for n in sizes:
        accumulators = {configuration: ErrorAccumulator() for configuration in configurations}
        for seed_index in range(seeds):
            seed = 104729 * (seed_index + 1) + 1000003 * n
            points = make_jittered_cloud(n, jitter, seed)
            values, exact_gradient = smooth_periodic_field(points)
            neighbors, displacements = periodic_knn(points, n, k)
            if n == sizes[0] and seed_index == 0 and jitter > 0.0:
                verify_knn_exhaustively(points, neighbors, k)

            for configuration in configurations:
                degree, weight_power = configuration
                approximation, condition = reconstruct_gradient(
                    values,
                    neighbors,
                    displacements,
                    degree,
                    weight_power,
                )
                pointwise_error = np.linalg.norm(approximation - exact_gradient, axis=1)
                accumulators[configuration].add(pointwise_error, condition)

        for configuration in configurations:
            row = accumulators[configuration].finish()
            row["n"] = float(n)
            row["h"] = 1.0 / n
            output[configuration].append(row)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="12,16,24,32,48,64,96")
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--jitter", type=float, default=0.28)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--weights", default="0,1,2")
    parser.add_argument(
        "--skip-false-order-demo",
        action="store_true",
        help="ne pas lancer le témoin P1 sur grille parfaitement symétrique",
    )
    args = parser.parse_args()

    sizes = parse_csv_ints(args.sizes)
    weight_powers = parse_csv_floats(args.weights)
    if args.jitter < 0.0 or args.jitter > 0.30:
        raise ValueError("ce banc impose 0 <= jitter <= 0.30")
    if min(sizes) < 12:
        raise ValueError("n doit être >= 12 pour la fenêtre périodique")

    reproduction_error = polynomial_reproduction_test()
    print(f"Erreur max de reproduction quadratique: {reproduction_error:.3e}")
    if reproduction_error > 2.0e-12:
        raise RuntimeError("échec de la reproduction polynomiale P2")

    results = run_convergence(
        sizes=sizes,
        seeds=args.seeds,
        jitter=args.jitter,
        k=args.k,
        weight_powers=weight_powers,
    )
    named_results = {
        f"P{degree}, poids r^(-{power:g})": rows
        for (degree, power), rows in results.items()
    }
    print_results(
        named_results,
        title=(
            f"Nuages perturbés périodiques, k={args.k}, "
            f"jitter={args.jitter:g} h, {args.seeds} réalisations"
        ),
    )

    if not args.skip_false_order_demo:
        # Les 24 voisins de la couronne logique [-2,2]^2 forment un stencil
        # exactement symétrique. P1 y paraît d'ordre 2 par annulation des
        # termes pairs : ce témoin met en évidence une fausse généralisation.
        symmetric = run_convergence(
            sizes=sizes,
            seeds=1,
            jitter=0.0,
            k=24,
            weight_powers=[0.0],
        )
        named_symmetric = {
            f"P{degree}, poids r^(-{power:g})": rows
            for (degree, power), rows in symmetric.items()
        }
        print_results(
            named_symmetric,
            title="Témoin de fausse superconvergence: grille symétrique, k=24",
        )


if __name__ == "__main__":
    main()
