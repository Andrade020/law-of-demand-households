"""Evaluate the rare-buyer formula and simulate the corresponding full matrices."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import binom, ncx2, norm, poisson


MU, SIGMA = 1.0, 1.2


def local_score(mark, gamma):
    return mark - gamma * (1 + mark)**2 / 4


def local_probability(counts, gamma, active=False):
    counts = np.asarray(counts)
    trials = np.maximum(counts, 1)
    if gamma == 0:
        probability = norm.cdf(MU * np.sqrt(trials) / SIGMA)
    else:
        center = 2 / gamma - 1
        radius_squared = 4 * (1 - gamma) / gamma**2
        probability = ncx2.cdf(trials * radius_squared / SIGMA**2, trials,
                               trials * ((MU - center) / SIGMA)**2)
    return np.where(counts == 0, float(active), probability)


def trial(bulk_dimension, participation, gamma, rng):
    k, num_rare = participation.shape
    marks = rng.normal(MU, SIGMA, (k, num_rare)) * participation
    epsilon = 1 / k
    rare_s = epsilon * participation
    rare_h = epsilon * marks
    bulk_s = 1 - rare_s.sum(1)
    bulk_h = 1 - rare_h.sum(1)
    if min(bulk_s.min(), bulk_h.min()) <= 0:
        raise RuntimeError("Buyer draw would exhaust the common-good share")

    # Common features are the affine inverse of dense simplex shares. Coupled
    # exceptions to simplex positivity are negligible at the simulated sizes.
    z = np.column_stack((np.ones(k), rng.standard_normal((k, bulk_dimension - 1))))
    common = z.T @ ((bulk_s * bulk_h)[:, None] * z)
    present = participation.any(0)
    s = participation[:, present].astype(float)
    h = marks[:, present]
    cross = z.T @ (bulk_s[:, None] * h + bulk_h[:, None] * s) / 2
    rare = (s.T @ h + h.T @ s) / 2
    joint = rare - cross.T @ np.linalg.solve(common, cross)
    active_ok = len(joint) == 0 or np.linalg.eigvalsh(joint)[0] > 0
    full_ok = active_ok and present.all()
    score = (participation * local_score(marks, gamma)).sum(0)
    limit_active = np.all((score > 0) | ~present)
    limit_full = np.all(score > 0)
    return active_ok, full_ok, limit_active, limit_full


def main():
    rng = np.random.default_rng(33528)
    counts = np.array([1, 2, 3, 4, 5, 9, 10])
    print("Gaussian marks: mu=1, sigma=1.2")
    print("counts         ", *counts)
    for gamma in (0, 0.1, 0.2, 0.35, 0.5):
        print(f"gamma={gamma:<4}", np.round(local_probability(counts, gamma), 4))
    print("gamma=.20 random-share U=0.75 or 1.25 equiprobably")
    for b in counts:
        u = rng.choice([0.75, 1.25], size=(120_000, b))
        r = rng.normal(MU, SIGMA, size=u.shape)
        print(f"B={b:2}  f={np.mean((u**2 * local_score(r, .2)).sum(1) > 0):.4f}")

    gamma = 0.2
    for dimension, reps in ((60, 1400), (180, 900)):
        k = 5 * dimension
        print(f"One good, k={k}, d={dimension}, reps/cell={reps}")
        for b in (1, 2, 5, 10):
            participation = (np.arange(k) < b)[:, None]
            draws = np.array([trial(dimension, participation, gamma, rng) for _ in range(reps)])
            print(f"B={b:2} finite={draws[:, 1].mean():.4f} analytic={local_probability(b, gamma):.4f} "
                  f"paired diff={np.mean(draws[:, 1] != draws[:, 3]):.4f}")

    print("Poisson expected counts, one good")
    grid = np.arange(81)
    for mean in (2, 3, 5, 8, 10, 12):
        mass = poisson.pmf(grid, mean)
        full = mass @ local_probability(grid, gamma)
        print(f"mean={mean:2}: cover={1-mass[0]:.4f}, full={full:.4f}, active={full+mass[0]:.4f}")

    dimension, reps = 100, 12000
    k = 5 * dimension
    means = np.array([3.0, 5.0, 8.0])
    q = means / k
    draws = np.array([trial(dimension, rng.random((k, len(q))) < q, gamma, rng)
                      for _ in range(reps)])
    print(f"Three goods, means={means}, k={k}, d={dimension}, trials={reps}")
    for outcome, active in enumerate((True, False)):
        f = local_probability(grid, gamma, active=active)
        predicted = np.prod(f @ binom.pmf(grid[:, None], k, q))
        print(f"active={active}: finite={draws[:, outcome].mean():.4f}, product={predicted:.4f}, "
              f"paired score={draws[:, outcome + 2].mean():.4f}, "
              f"paired diff={np.mean(draws[:, outcome] != draws[:, outcome + 2]):.4f}")


if __name__ == "__main__":
    main()
