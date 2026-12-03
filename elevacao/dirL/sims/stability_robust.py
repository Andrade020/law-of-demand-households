"""Reproduce the local economy and classify stability with analytic certificates."""

import numpy as np
from scipy.linalg import eigvalsh, null_space


def draw(rng, k, length):
    tastes = rng.standard_normal((k, length))
    slopes = 0.6 * rng.standard_normal((k, length))
    log_income = 0.5 * rng.standard_normal(k)
    logits = tastes + slopes * log_income[:, None]
    shares = np.exp(logits - logits.max(axis=1, keepdims=True))
    shares /= shares.sum(axis=1, keepdims=True)
    demand = np.exp(log_income[:, None]) * shares
    derivative = shares * (1 + slopes - (shares * slopes).sum(axis=1, keepdims=True))
    return derivative.T @ demand / k


def sym(matrix):
    return (matrix + matrix.T) / 2


def certificate(matrix, tol=1e-11):
    if eigvalsh(sym(matrix))[0] > tol:
        return "PD"
    alpha = matrix[0, 0]
    b, c = matrix[0, 1:], matrix[1:, 0]
    d = sym(matrix[1:, 1:])
    if np.linalg.eigvals(matrix).real.min() < -tol:
        return "unstable at K=0"
    if eigvalsh(d - sym(np.outer(c, b)) / alpha)[0] < -tol:
        return "negative compression determinant"
    if eigvalsh(d)[0] > tol:
        db, dc = np.linalg.solve(d, np.column_stack([b, c])).T
        scale = np.sqrt((c @ dc) / (b @ db)) if b @ db > 0 and c @ dc > 0 else 1
        cross = scale * b + c
        if 4 * scale * alpha - cross @ np.linalg.solve(d, cross) > tol:
            return "robust via Lyapunov"
    # Between adjacent grid values use the resolvent derivative bound.
    if np.linalg.eigvals(matrix).real.min() > tol:
        limit = np.linalg.norm((matrix - matrix.T) / 2, 2)
        cb = np.outer(c, b)
        lipschitz = np.linalg.norm(c) * np.linalg.norm(b) / alpha**2
        for steps in (16, 128, 1024):
            freqs = np.linspace(0, limit, steps + 1)
            gap = lipschitz * limit / (2 * steps)
            values = []
            for omega in freqs:
                shift = cb / (alpha - 1j * omega)
                values.append(eigvalsh(d - (shift + shift.conj().T) / 2, subset_by_index=[0, 0])[0])
            if min(values) < -tol:
                break
            if min(values) > gap + tol:
                return "robust via frequency bound"
    return "unclassified"


def legacy_search(matrix, radial, rng):
    values, vectors = np.linalg.eigh(sym(matrix))
    if values[0] > 0:
        return "PD"
    identity = np.eye(len(radial))
    for vector in vectors[:, values < 0].T:
        vector = vector - radial * (radial @ vector)
        norm = np.linalg.norm(vector)
        if norm < 1e-9:
            continue
        plane = np.column_stack([radial, vector / norm])
        complement = identity - plane @ plane.T
        for scale in (1e1, 1e2, 1e3, 1e4):
            if np.linalg.eigvals(-(matrix + scale * complement)).real.max() > 1e-12:
                return "found"
    tangent = identity - np.outer(radial, radial)
    for _ in range(300):
        factor = rng.standard_normal(matrix.shape)
        shift = tangent @ factor @ factor.T @ tangent * 10**rng.uniform(-3, 3)
        if np.linalg.eigvals(-(matrix + shift)).real.max() > 1e-12:
            return "found"
    return "not found"


def main():
    length = 30
    radial = np.ones(length) / np.sqrt(length)
    basis = np.column_stack([radial, null_space(radial[None, :])])
    for seeds, trials in [((21, 20261202), 300), ((202, 838), 3000)]:
        count = {}
        cross = {}
        rng_count, rng_draw = (np.random.default_rng(seed) for seed in seeds)
        for i in range(trials):
            k = int(rng_count.uniform(1, 2.8) * length)
            matrix = draw(rng_draw, k, length)
            block = basis.T @ matrix @ basis
            label = certificate(block)
            count[label] = count.get(label, 0) + 1
            if trials == 300:
                key = (legacy_search(matrix, radial, rng_count), label)
                cross[key] = cross.get(key, 0) + 1
        print(seeds, trials, count, flush=True)
        if cross:
            print("legacy cross-tab", cross, flush=True)


if __name__ == "__main__":
    main()
