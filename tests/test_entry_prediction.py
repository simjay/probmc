"""Regression tests for the public per-entry prediction mode."""

import numpy as np
import pytest

from probmc import ProbabilisticMatrixCompletion


@pytest.mark.parametrize(
    "solver,params,normalize,closed_form,ips,calibration,cv",
    [
        ("iterative_svd", {}, True, True, False, "conformal", False),
        ("iterative_svd", {}, False, False, True, "gaussian", False),
        pytest.param(
            "sgd",
            {"biased": False},
            False,
            True,
            False,
            "gaussian",
            False,
            marks=pytest.mark.research,
        ),
        pytest.param(
            "sgd",
            {"biased": True},
            True,
            False,
            True,
            "conformal",
            True,
            marks=pytest.mark.research,
        ),
    ],
)
def test_paired_outputs(
    synthetic_data_small,
    tmp_path,
    monkeypatch,
    solver,
    params,
    normalize,
    closed_form,
    ips,
    calibration,
    cv,
):
    x, mask = synthetic_data_small
    mask[0, :] = 0
    mask[:, 0] = 0
    model = ProbabilisticMatrixCompletion(
        residual_method=solver,
        residual_params={solver: dict(params, rank=3, max_iter=3)},
        structured_params={"linear": {"closed_form": closed_form}},
        ips_weighted=ips,
        normalize=normalize,
        calibration=calibration,
        random_state=5,
    ).fit(x, mask, estimate_variance=True, cv=cv)
    path = tmp_path / "fitted.pkl"
    model.save(path)
    model = ProbabilisticMatrixCompletion.load(path)

    # Include cold, repeated and unordered coordinates; cross a batch boundary.
    rows = np.resize([3, 0, 2, 3, 7], 65537)
    cols = np.resize([2, 5, 0, 2, 4], rows.size)
    entries = (rows, cols)
    reference = (
        model.predict(),
        model.get_variance(),
        *model.get_confidence_interval(0.9),
    )
    expected = [a[entries] for a in reference]

    def forbid_dense(*args, **kwargs):
        pytest.fail("A coordinate request invoked full-matrix prediction")

    for learner in (
        model.structure_learner_ex,
        model.structure_learner_ex2,
        model.residual_learner_ex,
        model.residual_learner_ex2,
    ):
        monkeypatch.setattr(learner, "predict", forbid_dense)

    values = (
        model.predict(entries=entries),
        model.get_variance(entries=entries),
        *model.get_confidence_interval(0.9, entries=entries),
    )
    for actual, target in zip(values, expected, strict=True):
        assert actual.shape == rows.shape
        np.testing.assert_allclose(actual, target, rtol=2e-6, atol=1e-5)
    assert model.predict(entries=([], [])).shape == (0,)


def test_mean_only_and_invalid_entries(synthetic_data_small):
    x, mask = synthetic_data_small
    model = ProbabilisticMatrixCompletion(
        residual_params={"iterative_svd": {"rank": 3}},
        random_state=5,
    )
    with pytest.raises(ValueError, match="fitted"):
        model.predict(entries=([0], [0]))
    model.fit(x, mask)
    ix = ([0], [1])
    np.testing.assert_allclose(model.predict(entries=ix), model.predict()[ix])
    for query in (model.get_confidence_interval, model.get_variance):
        with pytest.raises(ValueError, match="Uncertainty"):
            query(entries=ix)
    for invalid in (
        ([1], []),
        (1, 2),
        ([[1]], [[2]]),
        ([0.5], [1]),
        ([False], [0]),
        ([1],),
    ):
        with pytest.raises(ValueError):
            model.predict(entries=invalid)
    for invalid in (
        ([-1], [0]),
        ([x.shape[0]], [0]),
        ([0], [x.shape[1]]),
        (np.array([2**64 - 1], dtype=np.uint64), [1]),
    ):
        with pytest.raises(IndexError):
            model.predict(entries=invalid)


def test_nonfinite_entry_score_is_reported(synthetic_data_small):
    x, mask = synthetic_data_small
    model = ProbabilisticMatrixCompletion(random_state=5).fit(x, mask)
    model.residual_learner_ex.X_completed[0, 1] = np.inf
    with pytest.raises(FloatingPointError):
        model.predict(entries=([0], [1]))
