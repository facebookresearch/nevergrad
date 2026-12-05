# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import numpy as np
import pytest
import nevergrad as ng
import nevergrad.common.typing as tp
from . import metamodel, utils


@pytest.fixture(autouse=True)
def restore_global_random_state() -> tp.Generator[None, None, None]:
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _cma_trace(optimizer_name: str, bounded: bool, seed: int) -> np.ndarray:
    parameter = ng.p.Array(shape=(2,))
    parameter.random_state = np.random.RandomState(seed)
    if bounded:
        parameter.set_bounds(-5.0, 5.0)
    optimizer = ng.optimizers.registry[optimizer_name](parametrization=parameter, budget=80)
    points = []

    def objective(x: np.ndarray) -> float:
        points.append(x.copy())
        return float(np.sum((x - 0.1) ** 2))

    try:
        optimizer.minimize(objective)
    finally:
        optimizer.close()
    return np.asarray(points)


@pytest.mark.parametrize("optimizer_name", ["CmaFmin2", "MetaModelFmin2"])
@pytest.mark.parametrize("bounded", [False, True])
def test_cma_seeded_trajectory(optimizer_name: str, bounded: bool) -> None:
    """The full evaluation trace must depend on the supplied seed, not global state."""
    np.random.seed(100)
    first = _cma_trace(optimizer_name, bounded, 12)
    np.random.seed(200)
    second = _cma_trace(optimizer_name, bounded, 12)
    np.testing.assert_array_equal(first, second)
    different = _cma_trace(optimizer_name, bounded, 13)
    assert not np.array_equal(first, different)


@pytest.mark.parametrize("optimizer_name", ["CmaFmin2", "MetaModelFmin2"])
@pytest.mark.parametrize("bounded", [False, True])
def test_cma_preserves_global_random_state(optimizer_name: str, bounded: bool) -> None:
    """An explicitly seeded optimizer must not reseed or consume the global RNG."""
    np.random.seed(100)
    state = np.random.get_state()
    _cma_trace(optimizer_name, bounded, 12)
    np.testing.assert_equal(np.random.get_state(), state)


def test_metamodel_preserves_global_random_state() -> None:
    """The surrogate's inner optimizer must inherit the outer parameter's RNG."""
    parameter = ng.p.Array(shape=(2,))
    parameter.random_state.seed(12)
    archive: utils.Archive[utils.MultiValue] = utils.Archive()
    for coordinates in itertools.product([-1.0, 0.0, 1.0], repeat=2):
        data = np.asarray(coordinates)
        point = parameter.spawn_child().set_standardized_data(data)
        loss = float(np.sum((data - [0.1, 0.173]) ** 2))
        archive[data] = utils.MultiValue(point, loss, reference=parameter)

    np.random.seed(100)
    state = np.random.get_state()
    optimum = metamodel.learn_on_k_best(archive, len(archive), para=parameter)
    np.testing.assert_allclose(optimum, [0.1, 0.173], atol=1e-6)
    np.testing.assert_equal(np.random.get_state(), state)


@pytest.mark.parametrize("bounded", [False, True])
def test_cma_seeded_restarts(bounded: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Early convergence must not make the outer restart points unseeded."""
    import cma

    original_fmin = cma.fmin
    calls = []

    def stop_after_generation(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        calls.append(1)
        kwargs["options"] = dict(kwargs["options"], maxiter=1)
        kwargs["restarts"] = 0
        return original_fmin(*args, **kwargs)

    monkeypatch.setattr(cma, "fmin", stop_after_generation)
    first = _cma_trace("CmaFmin2", bounded, 12)
    assert len(calls) > 1
    second = _cma_trace("CmaFmin2", bounded, 12)
    np.testing.assert_array_equal(first, second)
