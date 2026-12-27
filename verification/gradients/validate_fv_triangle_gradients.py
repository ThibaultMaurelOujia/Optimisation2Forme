#!/usr/bin/env python3
"""Validation P2 de gradients de volumes finis sur triangles de Delaunay.

Trois reconstructions sont volontairement distinguées :

1. P2 sur valeurs ponctuelles aux centroïdes (oracle de nuage de points) ;
2. P2 naïf, qui remplace ces valeurs par les moyennes de cellule sans changer
   la matrice géométrique ;
3. P2 k-exact sur moyennes, dont la matrice contient les moments quadratiques
   exacts de chaque triangle.

Le script ne dépend pas de SciPy. Il appelle ``qdelaunay`` (Qhull) pour la
triangulation, puis emploie NumPy/SVD pour toutes les reconstructions.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess

import numpy as np

from gradient_validation_common import (
    ErrorAccumulator,
    parse_csv_ints,
    print_results,
    smooth_periodic_field as smooth_field,
)


def make_points(n: int, jitter: float, seed: int) -> np.ndarray:
    """Points quasi-uniformes ; le bord carré reste géométriquement exact."""
    ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    points = np.stack((ii / n, jj / n), axis=-1).astype(float)
    rng = np.random.default_rng(seed)
    perturbation = (jitter / n) * rng.uniform(-1.0, 1.0, size=points.shape)
    boundary = (ii == 0) | (ii == n) | (jj == 0) | (jj == n)
    perturbation[boundary] = 0.0
    points += perturbation
    return points.reshape((-1, 2))


def delaunay(points: np.ndarray) -> np.ndarray:
    executable = shutil.which("qdelaunay")
    if executable is None:
        raise RuntimeError("qdelaunay (Qhull) est requis pour ce protocole")
    payload = ["2", str(points.shape[0])]
    payload.extend(f"{x:.17g} {y:.17g}" for x, y in points)
    completed = subprocess.run(
        [executable, "Qz", "Qt", "i"],
        input="\n".join(payload) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    expected = int(lines[0])
    triangles = np.asarray([[int(item) for item in line.split()] for line in lines[1:]])
    if triangles.shape != (expected, 3):
        raise RuntimeError(f"sortie qdelaunay inattendue: {triangles.shape}")
    return triangles


def triangle_geometry(
    points: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices = points[triangles]
    centroids = np.mean(vertices, axis=1)
    centered = vertices - centroids[:, None, :]
    # Covariance exacte d'une loi uniforme sur un triangle.
    covariance = np.einsum("tai,taj->tij", centered, centered) / 12.0
    edge_1 = vertices[:, 1] - vertices[:, 0]
    edge_2 = vertices[:, 2] - vertices[:, 0]
    signed_double_area = edge_1[:, 0] * edge_2[:, 1] - edge_1[:, 1] * edge_2[:, 0]
    if np.any(np.abs(signed_double_area) < 1.0e-14):
        raise RuntimeError("triangle dégénéré")
    return vertices, centroids, covariance


# Règle de Dunavant à 7 points, degré algébrique 5. Les poids sont normalisés
# pour calculer directement une moyenne et non une intégrale.
QUAD_BARYCENTRIC = np.asarray(
    [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.101286507323456, 0.797426985353087],
    ]
)
QUAD_WEIGHTS = np.asarray(
    [
        0.225000000000000,
        0.132394152788506,
        0.132394152788506,
        0.132394152788506,
        0.125939180544827,
        0.125939180544827,
        0.125939180544827,
    ]
)


def cell_averages(vertices: np.ndarray) -> np.ndarray:
    quadrature_points = np.einsum("qa,tad->tqd", QUAD_BARYCENTRIC, vertices)
    values, _ = smooth_field(quadrature_points.reshape((-1, 2)))
    return values.reshape((vertices.shape[0], -1)) @ QUAD_WEIGHTS


def choose_targets(centroids: np.ndarray) -> np.ndarray:
    """Sous-domaine fixe : aucun stencil tronqué par le bord."""
    inside = np.all((centroids >= 0.20) & (centroids <= 0.80), axis=1)
    return np.flatnonzero(inside)


def cell_knn(
    centroids: np.ndarray,
    targets: np.ndarray,
    n: int,
    k: int,
    bin_radius: int = 4,
) -> np.ndarray:
    """k voisins par hachage spatial ; fenêtre validée exhaustivement."""
    bins: dict[tuple[int, int], list[int]] = {}
    bin_indices = np.clip((centroids * n).astype(int), 0, n - 1)
    for cell, key_array in enumerate(bin_indices):
        key = (int(key_array[0]), int(key_array[1]))
        bins.setdefault(key, []).append(cell)

    output = np.empty((targets.size, k), dtype=np.int64)
    for row, target in enumerate(targets):
        bx, by = bin_indices[target]
        candidates: list[int] = []
        for di in range(-bin_radius, bin_radius + 1):
            for dj in range(-bin_radius, bin_radius + 1):
                candidates.extend(bins.get((int(bx + di), int(by + dj)), []))
        candidate_ids = np.asarray(candidates, dtype=np.int64)
        candidate_ids = candidate_ids[candidate_ids != target]
        if candidate_ids.size < k:
            raise RuntimeError("fenêtre de recherche trop petite")
        delta = centroids[candidate_ids] - centroids[target]
        d2 = np.einsum("ni,ni->n", delta, delta)
        selected = np.argpartition(d2, kth=k - 1)[:k]
        selected = selected[np.argsort(d2[selected], kind="stable")]
        output[row] = candidate_ids[selected]
    return output


def verify_knn(
    centroids: np.ndarray, targets: np.ndarray, neighbors: np.ndarray, k: int
) -> None:
    for row, target in enumerate(targets):
        delta = centroids - centroids[target]
        d2 = np.einsum("ni,ni->n", delta, delta)
        d2[target] = np.inf
        exact = np.argpartition(d2, kth=k - 1)[:k]
        if set(exact.tolist()) != set(neighbors[row].tolist()):
            raise RuntimeError(f"voisinage inexact pour la cellule {target}")


def matrices(
    centroids: np.ndarray,
    covariance: np.ndarray,
    targets: np.ndarray,
    neighbors: np.ndarray,
    moment_exact: bool,
) -> tuple[np.ndarray, np.ndarray]:
    delta = centroids[neighbors] - centroids[targets, None, :]
    scale = np.max(np.linalg.norm(delta, axis=2), axis=1)
    x = delta[:, :, 0] / scale[:, None]
    y = delta[:, :, 1] / scale[:, None]

    if moment_exact:
        target_covariance = covariance[targets]
        neighbor_covariance = covariance[neighbors]
        moment_xx = (
            delta[:, :, 0] ** 2
            + neighbor_covariance[:, :, 0, 0]
            - target_covariance[:, None, 0, 0]
        ) / scale[:, None] ** 2
        moment_xy = (
            delta[:, :, 0] * delta[:, :, 1]
            + neighbor_covariance[:, :, 0, 1]
            - target_covariance[:, None, 0, 1]
        ) / scale[:, None] ** 2
        moment_yy = (
            delta[:, :, 1] ** 2
            + neighbor_covariance[:, :, 1, 1]
            - target_covariance[:, None, 1, 1]
        ) / scale[:, None] ** 2
    else:
        moment_xx = x * x
        moment_xy = x * y
        moment_yy = y * y

    matrix = np.stack(
        (x, y, 0.5 * moment_xx, moment_xy, 0.5 * moment_yy), axis=2
    )
    return matrix, scale


def reconstruct(
    data: np.ndarray,
    centroids: np.ndarray,
    covariance: np.ndarray,
    targets: np.ndarray,
    neighbors: np.ndarray,
    moment_exact: bool,
    weight_power: float,
) -> tuple[np.ndarray, np.ndarray]:
    matrix, scale = matrices(
        centroids, covariance, targets, neighbors, moment_exact=moment_exact
    )
    radii = np.linalg.norm(
        centroids[neighbors] - centroids[targets, None, :], axis=2
    )
    weights = (radii / scale[:, None]) ** (-weight_power)
    weights /= np.max(weights, axis=1, keepdims=True)
    sqrt_weights = np.sqrt(weights)
    weighted_matrix = matrix * sqrt_weights[:, :, None]
    rhs = (data[neighbors] - data[targets, None]) * sqrt_weights
    u, singular_values, vh = np.linalg.svd(weighted_matrix, full_matrices=False)
    projected = np.einsum("nki,nk->ni", u, rhs)
    coefficients = np.einsum("nji,nj->ni", vh, projected / singular_values)
    gradient = coefficients[:, :2] / scale[:, None]
    condition = singular_values[:, 0] / singular_values[:, -1]
    return gradient, condition


def quadratic_cell_average(
    centroids: np.ndarray, covariance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne exacte de 1 + 1.7x - .8y + forme quadratique."""
    x = centroids[:, 0]
    y = centroids[:, 1]
    hxx, hxy, hyy = 2.3, -1.2, 0.4
    averages = (
        1.0
        + 1.7 * x
        - 0.8 * y
        + 0.5 * hxx * (x * x + covariance[:, 0, 0])
        + hxy * (x * y + covariance[:, 0, 1])
        + 0.5 * hyy * (y * y + covariance[:, 1, 1])
    )
    gradient = np.column_stack((1.7 + hxx * x + hxy * y,
                                -0.8 + hxy * x + hyy * y))
    return averages, gradient


METHODS = {
    "P2-point-centroid": ("point", False),
    "P2-naif-moyenne": ("average", False),
    "P2-kexact-moments": ("average", True),
}


def run(
    sizes: list[int], seeds: int, jitter: float, k: int, weight_power: float
) -> tuple[
    dict[str, list[dict[str, float]]],
    dict[str, list[dict[str, float]]],
]:
    results = {name: [] for name in METHODS}
    quadratic_results = {
        "Quadratique-naif-moyenne": [],
        "Quadratique-kexact-moments": [],
    }
    reproduction_reported = False
    for n in sizes:
        accumulators = {name: ErrorAccumulator() for name in METHODS}
        quadratic_accumulators = {
            name: ErrorAccumulator() for name in quadratic_results
        }
        for seed_index in range(seeds):
            seed = 13007 * (seed_index + 1) + 104729 * n
            points = make_points(n, jitter, seed)
            triangles = delaunay(points)
            vertices, centroids, covariance = triangle_geometry(points, triangles)
            targets = choose_targets(centroids)
            neighbors = cell_knn(centroids, targets, n, k)
            if n == sizes[0] and seed_index == 0:
                verify_knn(centroids, targets, neighbors, k)

            averages = cell_averages(vertices)
            point_values, exact_gradient = smooth_field(centroids)

            quadratic_average, quadratic_gradient = quadratic_cell_average(
                centroids, covariance
            )
            correct, correct_condition = reconstruct(
                quadratic_average,
                centroids,
                covariance,
                targets,
                neighbors,
                moment_exact=True,
                weight_power=weight_power,
            )
            naive, naive_condition = reconstruct(
                quadratic_average,
                centroids,
                covariance,
                targets,
                neighbors,
                moment_exact=False,
                weight_power=weight_power,
            )
            correct_vector_error = np.linalg.norm(
                correct - quadratic_gradient[targets], axis=1
            )
            naive_vector_error = np.linalg.norm(
                naive - quadratic_gradient[targets], axis=1
            )
            quadratic_accumulators["Quadratique-kexact-moments"].add(
                correct_vector_error, correct_condition
            )
            quadratic_accumulators["Quadratique-naif-moyenne"].add(
                naive_vector_error, naive_condition
            )

            if not reproduction_reported:
                correct_error = np.max(
                    np.abs(correct - quadratic_gradient[targets])
                )
                naive_error = np.max(np.abs(naive - quadratic_gradient[targets]))
                print(
                    "Reproduction quadratique sur moyennes: "
                    f"k-exact={correct_error:.3e}, naïf={naive_error:.3e}"
                )
                if correct_error > 5.0e-11:
                    raise RuntimeError("échec de la k-exactitude quadratique")
                reproduction_reported = True

            for name, (data_kind, moment_exact) in METHODS.items():
                data = point_values if data_kind == "point" else averages
                approximation, condition = reconstruct(
                    data,
                    centroids,
                    covariance,
                    targets,
                    neighbors,
                    moment_exact=moment_exact,
                    weight_power=weight_power,
                )
                error = np.linalg.norm(
                    approximation - exact_gradient[targets], axis=1
                )
                accumulators[name].add(error, condition)

        for name in METHODS:
            row = accumulators[name].finish()
            row["n"] = float(n)
            row["h"] = 1.0 / n
            results[name].append(row)
        for name in quadratic_results:
            row = quadratic_accumulators[name].finish()
            row["n"] = float(n)
            row["h"] = 1.0 / n
            quadratic_results[name].append(row)
    return results, quadratic_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="16,24,32,48,64,96")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jitter", type=float, default=0.28)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--weight-power", type=float, default=2.0)
    args = parser.parse_args()

    sizes = parse_csv_ints(args.sizes)
    if min(sizes) < 12:
        raise ValueError("n doit être >= 12")
    if not 0.0 < args.jitter <= 0.30:
        raise ValueError("le jitter doit appartenir à ]0, 0.30]")

    results, quadratic_results = run(
        sizes=sizes,
        seeds=args.seeds,
        jitter=args.jitter,
        k=args.k,
        weight_power=args.weight_power,
    )
    print("\n=== Fonction lisse non polynomiale ===")
    print_results(results)
    print("\n=== Test discriminant : polynôme quadratique exact ===")
    print_results(quadratic_results)


if __name__ == "__main__":
    main()
