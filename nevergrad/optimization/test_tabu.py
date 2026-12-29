# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import numpy as np
import sys
from scipy import stats
import nevergrad as ng
import nevergrad.common.typing as tp
from nevergrad.parametrization import core

# decorators to be used when testing on Windows is unecessary
# or cumbersome
skip_win_perf = pytest.mark.skipif(
    sys.platform == "win32", reason="Slow, and no need to test performance on all platforms"
)


@skip_win_perf  # type: ignore
def no_test_tabu() -> None:

    num_tests = 97
    for o in ["DiscreteOnePlusOne"]:
        values = []
        valuesT = []
        for _ in range(num_tests):
            dim = 4
            arity = 7
            budget = (arity**dim) // 50
            domain = ng.p.TransitionChoice(range(arity), ordered=False, repetitions=dim)
            optimum = np.random.randint(arity, size=dim)

            def of(x):
                return -np.sum((np.asarray(x) == optimum))

            recom = ng.optimizers.registry[o](domain, budget).minimize(of).value
            recomT = ng.optimizers.registry[o + "T"](domain, budget).minimize(of).value
            values += [of(recom)]
            valuesT += [of(recomT)]
        pval = stats.mannwhitneyu(valuesT, values, alternative="less").pvalue
        assert pval < 0.15, f"{o} fails the Tabu search test: pval = {pval}."


def summation(x: tp.ArrayLike) -> float:
    return sum(x)


@skip_win_perf  # type: ignore
def test_tabu_sum() -> None:

    num_tests = 147
    for o in ["DiscreteOnePlusOne"]:
        values = []
        valuesT = []
        for _ in range(num_tests):
            dim = 24
            arity = 3
            budget = 7
            domain = ng.p.TransitionChoice(range(arity), ordered=False, repetitions=dim)
            domain.tabu_congruence = summation
            optimum = np.random.randint(arity, size=dim)

            def of(x):
                return np.abs(sum(x) - sum(optimum))

            recom = ng.optimizers.registry[o](domain, budget).minimize(of).value
            recomT = ng.optimizers.registry[o + "T"](domain, budget).minimize(of).value
            values += [of(recom)]
            valuesT += [of(recomT)]
        pval = stats.mannwhitneyu(valuesT, values, alternative="less").pvalue
        assert pval < 0.1, f"{o} fails the Tabu search test: pval = {pval}."


@pytest.mark.parametrize("name", ["DiscreteOnePlusOneT", "SADiscreteLenglerOnePlusOneExp09"])  # type: ignore
@pytest.mark.parametrize(  # type: ignore
    "make_param",
    [
        lambda: ng.p.Instrumentation(ng.p.Choice(["a", "b", "c"]), y=ng.p.Array(shape=(2,))),
        lambda: ng.p.Tuple(ng.p.Array(shape=(2,)), ng.p.Choice([[1, 2], [3]])),
        lambda: ng.p.Dict(x=ng.p.Choice([{1, 2}, {3}])),  # unhashable leaf, works on main through str
    ],
)
def test_tabu_with_nested_values(name: str, make_param: tp.Callable[[], ng.p.Parameter]) -> None:
    optim = ng.optimizers.registry[name](make_param(), budget=10)
    optim.minimize(lambda *args, **kwargs: 0.0)
    assert optim.parametrization.tabu_set


def test_tabu_with_mixed_key_dict_options() -> None:
    param = ng.p.Dict(x=ng.p.Choice([{1: 2, "a": 3}, {1: 3}]), y=ng.p.Choice(range(30)))
    optim = ng.optimizers.DiscreteOnePlusOneT(param, budget=10)
    optim.minimize(lambda x: 0.0)
    assert optim.parametrization.tabu_set


@pytest.mark.parametrize(  # type: ignore
    "first,second",
    [(1, 1.0), (1, True), (np.zeros(2), np.zeros((2, 1))), (np.zeros(1, dtype=int), np.zeros(1))],
)
def test_tabu_key_keeps_distinct_values(first: tp.Any, second: tp.Any) -> None:
    assert core._tabu_key({"a": first}) != core._tabu_key({"a": second})


def test_tabu_rejects_evaluated_values() -> None:
    param = ng.p.Instrumentation(ng.p.Choice(["a", "b", "c"]))
    param.random_state.seed(12)
    optim = ng.optimizers.DiscreteOnePlusOneT(param, budget=3)
    values = set()
    for _ in range(3):
        candidate = optim.ask()
        values.add(candidate.args[0])
        optim.tell(candidate, 0.0)
    assert values == {"a", "b", "c"}


TABU_OPTIMIZERS = [
    name
    for name, opt in ng.optimizers.registry.items()
    if isinstance(opt, ng.optimizers.ParametrizedOnePlusOne) and opt.config().get("tabu_length", 0)
]


@pytest.mark.parametrize("name", TABU_OPTIMIZERS)  # type: ignore
def test_tabu_optimizers_recommend_their_best_point(name: str) -> None:
    param = ng.p.TransitionChoice(range(2), repetitions=30)
    param.random_state.seed(12)
    optim = ng.optimizers.registry[name](param, budget=100)
    losses = []
    for _ in range(100):
        candidate = optim.ask()
        losses.append(30.0 - sum(candidate.value))
        optim.tell(candidate, losses[-1])
    assert min(losses) < losses[0]
    assert 30 - sum(optim.recommend().value) == min(losses)
    assert len(optim.archive) > 1


def test_tabu_still_penalizes_constraint_violations() -> None:
    param = ng.p.TransitionChoice(range(10), repetitions=2)
    param.register_cheap_constraint(lambda x: x[0] >= 5)
    optim = ng.optimizers.DiscreteOnePlusOneT(param, budget=10)
    allowed, forbidden = param.spawn_child(new_value=(5, 0)), param.spawn_child(new_value=(0, 0))
    optim.tell(allowed, 1.0)
    optim.tell(forbidden, 0.0)
    assert tuple(optim.recommend().value) == (5, 0)
    assert len(optim.archive) == 1
