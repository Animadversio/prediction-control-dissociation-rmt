import numpy as np

from scripts.validate_vanhateren_top500_empirical_cv import (
    ridge_holdout_select,
)


def test_ridge_holdout_selection_matches_direct_fits_for_each_target():
    rng = np.random.default_rng(14)
    x_train = rng.standard_normal((18, 6))
    x_validation = rng.standard_normal((11, 6))
    y_train = rng.standard_normal((18, 3))
    y_validation = rng.standard_normal((11, 3))
    alphas = np.asarray([0.03, 0.4, 2.0, 17.0])

    weights, selected_indices, selected_mse = ridge_holdout_select(
        x_train, y_train, x_validation, y_validation, alphas)

    gram = x_train.T @ x_train
    rhs = x_train.T @ y_train
    direct_weights = []
    direct_mse = []
    for alpha in alphas:
        fitted = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), rhs)
        direct_weights.append(fitted)
        direct_mse.append(np.mean(
            (x_validation @ fitted - y_validation) ** 2, axis=0))
    direct_weights = np.asarray(direct_weights)
    direct_mse = np.asarray(direct_mse)
    expected_indices = np.argmin(direct_mse, axis=0)

    np.testing.assert_array_equal(selected_indices, expected_indices)
    np.testing.assert_allclose(
        selected_mse,
        direct_mse[expected_indices, np.arange(y_train.shape[1])])
    np.testing.assert_allclose(
        weights,
        np.column_stack([
            direct_weights[expected_indices[target], :, target]
            for target in range(y_train.shape[1])
        ]))
