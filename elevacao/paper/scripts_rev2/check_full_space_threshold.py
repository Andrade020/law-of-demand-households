"""Compare tangent and full-space Gaussian certificates at rho = 0.8."""

import os
from math import sqrt

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def predicted_threshold(rho, kappa):
    q = sqrt(1 - rho**2)
    a = (1 + rho) / 2
    b = (1 - rho) / 2
    b_eff = (kappa + 1 / kappa - 2 * rho) / 4
    t = min(2 * rho / (q * (1 + q)), 1 / b_eff)
    gamma = t * (a / (1 + a * t) - b / (1 - b * t))
    return 1 / gamma


def positive_definite(matrix):
    try:
        cholesky(matrix, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return False
    return True


def pass_counts(rng, rho, goods, households, kappas, draws):
    d = goods - 1
    radial = 1 / sqrt(goods)
    q = sqrt(1 - rho**2)
    tangent_passes = 0
    full_passes = np.zeros(len(kappas), dtype=int)
    scale = np.sqrt(kappas)

    # Use the same draws for every kappa. Scaling y leaves the normalized
    # uncentered tangent block unchanged but changes the radial cross term.
    for draw in range(draws):
        x = rng.standard_normal((d, households))
        y = rho * x + q * rng.standard_normal((d, households))
        mixed = y @ x.T
        tangent = (mixed + mixed.T) / (2 * households)
        means = np.column_stack((x.mean(axis=1), y.mean(axis=1)))
        try:
            factor = cholesky(tangent, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            passed = np.zeros(len(kappas), dtype=bool)
        else:
            tangent_passes += 1
            whitened_means = solve_triangular(
                factor, means, lower=True, check_finite=False
            )
            cross = (whitened_means[:, :1] / scale
                     + whitened_means[:, 1:] * scale) / 2
            passed = np.sum(cross**2, axis=0) < 1
            full_passes += passed

        if draw == 0:
            # Check the Schur test against the full adding-up matrix in
            # the orthonormal basis with the unit price direction first.
            full = np.empty((goods, goods))
            full[0, 0] = radial**2
            for kappa, schur_pass in zip(kappas, passed):
                full[0, 1:] = radial * (means[:, 0] + kappa * means[:, 1]) / 2
                full[1:, 0] = full[0, 1:]
                full[1:, 1:] = kappa * tangent
                assert positive_definite(full) == schur_pass

    return tangent_passes, full_passes


def main():
    rho = 0.8
    rng = np.random.default_rng(20261202)
    draws = 120
    kappas = np.array([1.0, 3.0, 2 + sqrt(3), 6.0, 1 / 6, 8.0])
    ratios = (2.35, 2.65, 2.75, 3.05, 3.25, 3.65)
    print(f"rho={rho}, draws per row={draws}, seed=20261202")
    print("kappa:          " + " ".join(f"{k:7.4f}" for k in kappas))
    print("predicted k/L:  " + " ".join(
        f"{predicted_threshold(rho, k):7.4f}" for k in kappas
    ))
    print(" goods   k/L   tangent   full-space pass fractions by kappa")
    for goods in (120, 360):
        for ratio in ratios:
            households = round(goods * ratio)
            tangent, full = pass_counts(rng, rho, goods, households, kappas, draws)
            fractions = " ".join(f"{count / draws:7.3f}" for count in full)
            print(f"{goods:6d} {households / goods:5.2f}   "
                  f"{tangent / draws:7.3f}  {fractions}")


if __name__ == "__main__":
    main()
