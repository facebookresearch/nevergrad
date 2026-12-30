# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from unittest import SkipTest
import numpy as np
import pytest
import nevergrad.common.typing as tp
import nevergrad as ng
from .. import base
from ..optimizerlib import registry
from . import core
from .core import HypervolumePareto, ParetoFront


def test_hypervolume_pareto_function() -> None:
    hvol = core.HypervolumePareto(upper_bounds=(100, 100))
    tuples = [
        (110, 110),  # -0 + distance
        (110, 90),  # -0 + distance
        (80, 80),  # -400 + distance
        (50, 50),  # -2500 + distance
        (50, 50),  # -2500 + distance
        (80, 80),  # -2500 + distance --> -2470
        (30, 60),  # [30,50]x[60,100] + [50,100]x[50,100] --> -2500 -800 = -3300
        (60, 30),
    ]  # [30,50]x[60,100] + [50,100]x[50,100] + [60,100]x[30,50] --> -2500 -800 -800= -4100
    values = []
    for tup in tuples:
        param = ng.p.Tuple(*(ng.p.Scalar(x) for x in tup))
        param._losses = np.array(tup)
        values.append(hvol.add(param))
    expected = [20, 10, -400, -2500.0, -2500.0, -2470.0, -3300.0, -4100.0]
    assert values == expected, f"Expected {expected} but got {values}"
    front = [p.value for p in hvol.pareto_front()]
    expected_front = [(50, 50), (30, 60), (60, 30)]
    assert front == expected_front, f"Expected {expected_front} but got {front}"


@pytest.mark.parametrize("second", [(0.0, 1.0), (np.nextafter(0.5, 0.0), 0.75)])
def test_hypervolume_pareto_without_volume_gain(second: tp.Tuple[float, float]) -> None:
    hvol = HypervolumePareto(upper_bounds=(1, 1))
    points = [(0.5, 0.5), second]
    for losses in points:
        param = ng.p.Scalar()
        param._losses = np.array(losses)
        assert hvol.add(param) == -0.25
    assert hvol.best_volume == 0.25
    assert [tuple(p.losses) for p in hvol.pareto_front()] == points


def test_hypervolume_pareto_with_no_good_point() -> None:
    hvol = core.HypervolumePareto(upper_bounds=(100, 100))
    tuples = [(110, 110), (110, 90), (90, 110)]
    values = []
    for tup in tuples:
        param = ng.p.Tuple(*(ng.p.Scalar(x) for x in tup))
        param._losses = np.array(tup)
        values.append(hvol.add(param))
    expected = [20, 10, 10]
    assert values == expected, f"Expected {expected} but got {values}"
    front = [p.value for p in hvol.pareto_front()]
    expected_front = [(110, 90), (90, 110)]
    assert front == expected_front, f"Expected {expected_front} but got {front}"
    assert hvol._best_volume == -10  # used in xps


def test_hypervolume_pareto_with_ties() -> None:
    # the first point is dominated by the second one and shares 3 coordinates with it,
    # the third point extends the front
    hvol = core.HypervolumePareto(upper_bounds=(1, 1, 1, 1))
    values = []
    for losses in [(0.5, 0.5, 0.25, 0.5), (0.5, 0.5, 0.25, 0.25), (0.25, 0.75, 0.75, 0.75)]:
        param = ng.p.Tuple(*(ng.p.Scalar(x) for x in losses))
        param._losses = np.array(losses)
        values.append(hvol.add(param))
    assert values[-1] == -0.14453125
    assert hvol.best_volume == 0.14453125


@pytest.mark.parametrize("losses", [(12, [3, 4]), ([3, 4], 12)])  # type: ignore
def test_num_losses_error(losses: tp.Tuple[tp.Any, tp.Any]) -> None:
    opt = ng.optimizers.CMA(parametrization=3, budget=100)
    cand = opt.ask()
    opt.tell(cand, losses[0])
    cand = opt.ask()
    with pytest.raises(ValueError):
        opt.tell(cand, losses[1])


def mofunc(array: np.ndarray) -> np.ndarray:
    return abs(array - 1)  # type: ignore


@pytest.mark.parametrize("name", registry)  # type: ignore
def test_optimizers_multiobjective(name: str) -> None:  # pylint: disable=redefined-outer-name
    def doint(s):  # Converting a string into an int.
        return 7 + sum([ord(c) * i for i, c in enumerate(s)])

    if doint(name) % 5 > 0 or "BO" in name or "AX" in name or "pysot" in name:
        raise SkipTest("BO is currently failing for unclear reasons")  # TODO solve
    with warnings.catch_warnings():
        # tests do not need to be efficient
        warnings.simplefilter("ignore", category=base.errors.InefficientSettingsWarning)
        optimizer = registry[name](parametrization=4, budget=100)
        candidate = optimizer.ask()
        optimizer.tell(candidate, mofunc(candidate.value))
    # to be tested
    optimizer.ask()
    to_be_tested = {"DE"}  # specific mo adapatation
    assert not to_be_tested - set(registry), "Testing some unknown optimizers"
    if optimizer.name in to_be_tested:
        optimizer.minimize(mofunc)


# pylint: disable=redefined-outer-name,unsubscriptable-object,
# pylint: disable=unused-variable,unused-import,reimported,import-outside-toplevel
def test_doc_multiobjective() -> None:
    # DOC_MULTIOBJ_OPT_0
    import nevergrad as ng
    import numpy as np

    def multiobjective(x):
        return [np.sum(x**2), np.sum((x - 1) ** 2)]

    print("Example: ", multiobjective(np.array([1.0, 2.0, 0])))
    # >>> Example: [5.0, 2.0]

    optimizer = ng.optimizers.CMA(parametrization=3, budget=100)

    # for all but DE optimizers, deriving a volume out of the losses,
    # it's not strictly necessary but highly advised to provide an
    # upper bound reference for the losses (if not provided, such upper
    # bound is automatically inferred with the first few "tell")
    optimizer.tell(ng.p.MultiobjectiveReference(), [5, 5])
    # note that you can provide a Parameter to MultiobjectiveReference,
    # which will be passed to the optimizer

    optimizer.minimize(multiobjective, verbosity=2)

    # The function embeds its Pareto-front:
    print("Pareto front:")
    for param in sorted(optimizer.pareto_front(), key=lambda p: p.losses[0]):
        print(f"{param} with losses {param.losses}")

    # >>> Array{(3,)}:[0. 0. 0.] with loss [0. 3.]
    #     Array{(3,)}:[0.39480968 0.98105712 0.55785803] with loss [1.42955333 0.56210368]
    #     Array{(3,)}:[1.09901515 0.97673712 0.97153943] with loss [3.10573857 0.01115516]

    # It can also provide subsets:
    print("Random subset:", optimizer.pareto_front(2, subset="random"))
    print("Loss-covering subset:", optimizer.pareto_front(2, subset="loss-covering"))
    print("Domain-covering subset:", optimizer.pareto_front(2, subset="domain-covering"))
    print("EPS subset:", optimizer.pareto_front(2, subset="EPS"))

    # DOC_MULTIOBJ_OPT_1
    assert len(optimizer.pareto_front()) > 1
    assert len(optimizer.pareto_front(2, "loss-covering")) == 2
    assert len(optimizer.pareto_front(2, "domain-covering")) == 2
    assert len(optimizer.pareto_front(2, "hypervolume")) == 2
    assert len(optimizer.pareto_front(2, "random")) == 2
    assert len(optimizer.pareto_front(2, "EPS")) == 2


def test_hypervolume_pareto_with_point_beyond_upper_bounds() -> None:
    hvol = HypervolumePareto(upper_bounds=np.array([1.0, 1.0, 1.0]))
    for losses in [[0.5, 0.1, 1.2], [0.2, 0.3, 0.4]]:
        param = ng.p.Scalar()
        param._losses = np.array(losses)
        loss = hvol.add(param)
    np.testing.assert_almost_equal(loss, -0.8 * 0.7 * 0.6)


def test_pareto_front_eps_subset() -> None:
    front = []
    for a in np.linspace(0, 1, 21):
        param = ng.p.Scalar()
        param._losses = np.array([a, 1 - a])
        front.append(param)

    def eps(subset: tp.List[ng.p.Parameter]) -> float:
        return max(min(max(s.losses - v.losses) for s in subset) for v in front)

    pf = ParetoFront(seed=0)
    for param in front:
        pf.add_to_pareto(param)
    chosen = pf.get_front(size=4, subset="EPS", subset_tentatives=50)
    rng = np.random.RandomState(0)
    tentatives = [rng.choice(front, 4).tolist() for _ in range(50)]  # type: ignore
    np.testing.assert_almost_equal(eps(chosen), min(eps(t) for t in tentatives))


@pytest.mark.parametrize("auto_bound", [False, True])  # type: ignore
@pytest.mark.parametrize("num_objectives", [2, 3, 4, 5])  # type: ignore
def test_hypervolume_pareto_incremental_volume(num_objectives: int, auto_bound: bool) -> None:
    rng = np.random.RandomState(num_objectives)
    kwargs: tp.Dict[str, tp.Any] = (
        {"auto_bound": 5} if auto_bound else {"upper_bounds": np.ones(num_objectives)}
    )
    for _ in range(20):
        # values on a coarse grid give ties and duplicates, values above 1 go beyond the upper bounds
        grid = rng.choice([4, 10, 1000])
        losses_list = np.round(rng.uniform(0, 1.2, size=(30, num_objectives)) * grid) / grid
        hvol = HypervolumePareto(**kwargs)
        for losses in losses_list:
            raw = np.array([pa.losses for pa in hvol._pf.get_raw()]).reshape(-1, num_objectives)
            best_volume = hvol.best_volume
            param = ng.p.Scalar()
            param._losses = losses
            loss = hvol.add(param)
            if hvol._raw_volume is None:
                continue
            assert hvol._hypervolume is not None
            new_raw = [pa.losses for pa in hvol._pf.get_raw()]
            np.testing.assert_allclose(hvol._raw_volume, hvol._hypervolume.compute(new_raw), rtol=1e-12)
            if len(new_raw) > len(raw) and best_volume >= 0:  # added while a point within bounds exists
                assert not (raw <= losses).all(axis=1).any(), "A weakly dominated point was added"
                assert loss == -hvol._raw_volume


@pytest.mark.parametrize("subset", ["random", "loss-covering", "EPS", "domain-covering"])  # type: ignore
def test_pareto_front_subset_follows_seed(subset: str) -> None:
    def multiobjective(x: np.ndarray) -> tp.List[float]:
        return [float(x[0] ** 2 + x[1] ** 2), float((x[0] - 1) ** 2 + x[1] ** 2)]

    subsets = []
    for _ in range(2):
        param = ng.p.Array(shape=(2,))
        param.random_state.seed(12)
        optimizer = ng.optimizers.RandomSearch(parametrization=param, budget=80)
        optimizer.minimize(multiobjective)
        assert len(optimizer.pareto_front()) > 3
        # several draws, so that identical subsets by chance are unlikely without the seed
        subsets.append([[tuple(p.value) for p in optimizer.pareto_front(3, subset=subset)] for _ in range(4)])
    assert subsets[0] == subsets[1]
