# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import functools
import pickle
import subprocess
import sys
import numpy as np
import pytest
import nevergrad as ng
import nevergrad.common.typing as tp
from nevergrad.functions import ArtificialFunction
from nevergrad.benchmark import experiments
from nevergrad.benchmark.xpbase import Experiment
from . import recaster
from . import optimizerlib


def fake_caller(func: tp.Callable[[int], int]) -> int:
    output = 0
    for k in range(10):
        output += func(k)
    return output


def endless_caller(func: tp.Callable[[int], int]) -> int:
    while True:
        func(0)


def test_automatic_thread_deletion() -> None:
    thread = recaster.MessagingThread(endless_caller)
    assert thread.is_alive()
    inner = thread._thread
    del thread  # the finalizer stops the thread
    inner.join(timeout=10)
    assert not inner.is_alive()


def fake_cost_function(x: tp.ArrayLike) -> float:
    return float(np.sum(np.array(x) ** 2))


class FakeOptimizer(recaster.SequentialRecastOptimizer):
    def get_optimization_function(self) -> tp.Callable[[tp.Callable[..., tp.Any]], tp.ArrayLike]:
        # create a new instance to avoid deadlock
        return self.__class__(self.parametrization, self.budget, self.num_workers)._optim_function

    def _optim_function(self, func: tp.Callable[..., tp.Any]) -> tp.ArrayLike:
        suboptim = optimizerlib.OnePlusOne(parametrization=2, budget=self.budget)
        recom = suboptim.minimize(func)
        return recom.get_standardized_data(reference=self.parametrization)


def test_recast_optimizer() -> None:
    optimizer = FakeOptimizer(parametrization=2, budget=100)
    optimizer.minimize(fake_cost_function)
    assert optimizer._messaging_thread is not None
    np.testing.assert_equal(optimizer._messaging_thread._thread.call_count, 100)


def test_recast_optimizer_with_error() -> None:
    optimizer = FakeOptimizer(parametrization=2, budget=100)
    np.testing.assert_raises(TypeError, optimizer.minimize)  # type: ignore


def test_recast_optimizer_and_stop() -> None:
    optimizer = FakeOptimizer(parametrization=2, budget=100)
    optimizer.ask()
    # thread is not finished... but should not hang!


def test_provide_recommendation() -> None:
    opt = optimizerlib.SQP(parametrization=2, budget=100)
    assert isinstance(
        opt.provide_recommendation(), ng.p.Parameter
    ), "Recommendation should be available from start"
    # the recommended solution should be the better one among the told points
    x1 = opt.ask()
    opt.tell(x1, 10)
    x2 = opt.ask()
    opt.tell(x2, 5)
    recommendation = opt.provide_recommendation()
    np.testing.assert_array_almost_equal(recommendation.value, x2.value)


def test_sqp_with_constraint() -> None:
    func = ArtificialFunction("ellipsoid", block_dimension=10, rotation=True, translation_factor=0.1)
    func.parametrization.register_cheap_constraint(experiments._Constraint("sum", as_bool=True))
    xp = Experiment(func, optimizer="ChainMetaModelSQP", budget=150, seed=4290846341)
    xp._run_with_error()


class ErroringSequentialRecastOptimizer(recaster.SequentialRecastOptimizer):
    def get_optimization_function(self) -> tp.Callable[[tp.Callable[..., tp.Any]], tp.ArrayLike]:
        def optim_function(func: tp.Callable[..., tp.Any]) -> tp.ArrayLike:
            func(np.zeros(2))
            raise ValueError("ErroringOptimizer")

        return optim_function


class ErroringBatchRecastOptimizer(recaster.BatchRecastOptimizer):

    # pylint: disable=abstract-method

    def get_optimization_function(self) -> tp.Callable[[tp.Callable[..., tp.Any]], tp.ArrayLike]:
        def optim_function(func: tp.Callable[..., tp.Any]) -> tp.ArrayLike:
            func(np.zeros((1, 2)))
            raise ValueError("ErroringOptimizer")

        return optim_function


def test_recast_optimizer_error() -> None:
    sequential = ErroringSequentialRecastOptimizer(parametrization=2, budget=100)
    sequential.tell(sequential.ask(), 4.2)
    with pytest.raises(ValueError, match="ErroringOptimizer"):
        sequential.ask()

    batch = ErroringBatchRecastOptimizer(parametrization=2, budget=100)
    batch.tell(batch.ask(), 4.2)
    with pytest.raises(ValueError, match="ErroringOptimizer"):
        batch.ask()


class ReplayableOptimizer(recaster.SequentialRecastOptimizer):
    """Recast (1+1) evolution strategy, deterministic given its seed so that pickling can replay it"""

    def __init__(
        self, parametrization: tp.Any, budget: tp.Optional[int] = None, num_workers: int = 1
    ) -> None:
        super().__init__(parametrization, budget=budget, num_workers=num_workers)
        self._seed = -1

    def get_optimization_function(self) -> tp.Callable[[tp.Callable[..., tp.Any]], tp.ArrayLike]:
        if self._seed == -1:
            self._seed = self._rng.randint(2**30)
        return functools.partial(self._optim_function, self._seed, self.dimension)

    @staticmethod
    def _optim_function(seed: int, dimension: int, func: tp.Callable[..., tp.Any]) -> tp.ArrayLike:
        rng = np.random.RandomState(seed)
        best_x = rng.normal(size=dimension)
        best_loss = func(best_x)
        while True:
            x = best_x + 0.3 * rng.normal(size=dimension)
            loss = func(x)
            if loss < best_loss:
                best_x, best_loss = x, loss


@pytest.mark.parametrize("after_ask", [False, True])  # type: ignore
def test_recast_pickle(after_ask: bool) -> None:
    # Do 10 ask/tells and optionally another ask.
    optimizer = ReplayableOptimizer(parametrization=2, budget=300)
    optimizer.enable_pickling()
    optimizer.parametrization.random_state.seed(12)
    for _ in range(10):
        x = optimizer.ask()
        optimizer.tell(x, fake_cost_function(x.value))
    if after_ask:
        x_active = optimizer.ask()
        x_active_2 = pickle.loads(pickle.dumps(x_active))

    # Copy the optimizer and copy the copy and complete both to a total
    # of 60 ask/tells
    optimizer_remade = pickle.loads(pickle.dumps(optimizer))
    optimizer_remade_remade = pickle.loads(pickle.dumps(optimizer_remade))
    asked: tp.Dict[str, tp.List[np.ndarray]] = {"remade": [], "remade_remade": [], "fresh": []}
    for i in range(50):
        x = x_active if (i == 0 and after_ask) else optimizer_remade.ask()
        asked["remade"].append(x.value)
        optimizer_remade.tell(x, fake_cost_function(x.value))

    for i in range(50):
        x = x_active_2 if (i == 0 and after_ask) else optimizer_remade_remade.ask()
        asked["remade_remade"].append(x.value)
        optimizer_remade_remade.tell(x, fake_cost_function(x.value))

    # Do a single optimization with 60 ask/tells
    optimizer_2 = ReplayableOptimizer(parametrization=2, budget=300)
    optimizer_2.parametrization.random_state.seed(12)
    for _ in range(60):
        x = optimizer_2.ask()
        asked["fresh"].append(x.value)
        optimizer_2.tell(x, fake_cost_function(x.value))

    # Check the results all agree.
    for opt in (optimizer_remade, optimizer_remade_remade, optimizer_2):
        assert opt.num_ask == 60
        assert opt.num_tell == 60
    np.testing.assert_array_almost_equal(asked["remade"], asked["fresh"][10:])
    np.testing.assert_array_almost_equal(asked["remade_remade"], asked["fresh"][10:])

    # Check that unpickling hasn't caused extra random draws.
    expected_rand = optimizer_2._rng.randint(999999)
    assert optimizer_remade._rng.randint(999999) == expected_rand
    assert optimizer_remade_remade._rng.randint(999999) == expected_rand

    with pytest.raises(ValueError, match="you should have asked"):
        pickle.dumps(optimizer_2)
    for opt in (optimizer, optimizer_remade, optimizer_remade_remade, optimizer_2):
        opt.close()


@pytest.mark.parametrize("first_violation", [1.0, float("nan")])  # type: ignore
def test_recast_pickle_with_constraint_violation(first_violation: float) -> None:
    optimizer = ReplayableOptimizer(parametrization=2, budget=300)
    optimizer.enable_pickling()
    optimizer.parametrization.random_state.seed(12)
    for k in range(20):
        x = optimizer.ask()
        optimizer.tell(x, fake_cost_function(x.value), [max(0.0, 1 - x.value[0]) if k else first_violation])
    # the replay must provide the penalized losses, otherwise it does not ask for the same points
    optimizer_remade = pickle.loads(pickle.dumps(optimizer))
    np.testing.assert_array_equal(optimizer_remade.ask().value, optimizer.ask().value)
    for opt in (optimizer, optimizer_remade):
        opt.close()


class EndlessOptimizer(recaster.SequentialRecastOptimizer):
    """Recast optimizer whose underlying optimization never finishes on its own"""

    swallow_exceptions = False

    def _internal_tell_not_asked(self, candidate: tp.Any, loss: float) -> None:
        pass  # like recastlib optimizers, so that it can be used in a Chaining

    def get_optimization_function(self) -> tp.Callable[[tp.Callable[..., tp.Any]], tp.ArrayLike]:
        dimension = self.dimension
        swallow = self.swallow_exceptions

        def optim_function(func: tp.Callable[..., tp.Any]) -> tp.ArrayLike:
            while True:
                try:
                    func(np.zeros(dimension))
                except Exception:  # pylint: disable=broad-except
                    if not swallow:  # mimics libraries catching exceptions around evaluations
                        raise

        return optim_function


class SwallowingOptimizer(EndlessOptimizer):
    swallow_exceptions = True


def _thread(optimizer: tp.Any) -> tp.Any:
    assert optimizer._messaging_thread is not None
    return optimizer._messaging_thread._thread


def test_recast_thread_stops_when_budget_is_spent() -> None:
    optimizer = EndlessOptimizer(parametrization=2, budget=10)
    optimizer.minimize(fake_cost_function)
    thread = _thread(optimizer)
    thread.join(timeout=10)
    assert not thread.is_alive()
    with pytest.warns(ng.errors.FinishedUnderlyingOptimizerWarning):
        optimizer.ask()  # random point, as if the underlying optimizer had converged


@pytest.mark.parametrize("cls", [EndlessOptimizer, SwallowingOptimizer])  # type: ignore
def test_recast_close(cls: tp.Type[EndlessOptimizer]) -> None:
    optimizer = cls(parametrization=2, budget=10)
    optimizer.tell(optimizer.ask(), 1.0)
    thread = _thread(optimizer)
    assert thread.is_alive()
    optimizer.close()  # waits for the thread
    assert not thread.is_alive()
    optimizer.close()  # idempotent


def test_recast_context_manager() -> None:
    with EndlessOptimizer(parametrization=2, budget=10) as optimizer:
        optimizer.ask()
        thread = _thread(optimizer)
        assert thread.is_alive()
    assert not thread.is_alive()


def test_recast_stop_survives_reference_cycle() -> None:
    optimizer = SwallowingOptimizer(parametrization=2, budget=10)
    optimizer.tell(optimizer.ask(), 1.0)
    setattr(optimizer, "myself", optimizer)  # a reference cycle: deletion would require garbage collection
    thread = _thread(optimizer)
    optimizer.close()
    assert not thread.is_alive()


def test_chaining_stops_recast_threads() -> None:
    # the recast optimizer is done after its budget of 5: its thread stops right away
    chain: tp.Any = optimizerlib.Chaining([EndlessOptimizer, optimizerlib.OnePlusOne], [5])(2, budget=20)
    chain.minimize(fake_cost_function)
    thread = _thread(chain.optimizers[0])
    thread.join(timeout=10)
    assert not thread.is_alive()
    # the recast optimizer is still running: closing the chain closes it
    chain = optimizerlib.Chaining([optimizerlib.OnePlusOne, EndlessOptimizer], [5])(2, budget=100)
    for _ in range(10):
        chain.tell(chain.ask(), 1.0)
    thread = _thread(chain.optimizers[1])
    assert thread.is_alive()
    chain.close()
    assert not thread.is_alive()


@pytest.mark.parametrize("rescaled", [False, True])  # type: ignore
def test_portfolio_stops_threads_of_members_without_budget(rescaled: bool) -> None:
    # the recast member has no budget of its own, so only the portfolio's budget can stop it
    param = ng.p.Array(shape=(2,))
    cls: tp.Any = (
        optimizerlib.Rescaled(base_optimizer=EndlessOptimizer, scale=0.5) if rescaled else EndlessOptimizer
    )
    member = cls(param, budget=None)
    recast = member._optimizer if rescaled else member
    assert recast.budget is None
    portfolio = optimizerlib.ConfPortfolio(optimizers=[member, optimizerlib.OnePlusOne(param)])(
        param, budget=20
    )
    for _ in range(19):
        portfolio.tell(portfolio.ask(), 1.0)
    thread = _thread(recast)
    assert thread.is_alive()
    portfolio.tell(portfolio.ask(), 1.0)  # spends the budget
    thread.join(timeout=10)
    assert not thread.is_alive()
    for _ in range(4):  # still usable, the recast member now provides random points
        portfolio.tell(portfolio.ask(), 1.0)
    portfolio.close()


_EXIT_SCRIPT_HEADER = """
import warnings
import numpy as np
from nevergrad.optimization import optimizerlib, recaster
warnings.filterwarnings("ignore")


class EndlessOptimizer(recaster.SequentialRecastOptimizer):
    def get_optimization_function(self):
        dimension = self.dimension

        def optim_function(func):
            while True:
                func(np.zeros(dimension))

        return optim_function


def cost(x):
    return float(np.sum(np.asarray(x) ** 2))
"""

_EXIT_SCRIPTS = {
    "budget_spent": """
optimizer = EndlessOptimizer(parametrization=2, budget=10)
optimizer.minimize(cost)
""",
    "context_manager": """
with EndlessOptimizer(parametrization=2, budget=10) as optimizer:
    optimizer.tell(optimizer.ask(), 1.0)
""",
    "portfolio_member_without_budget": """
import nevergrad as ng
param = ng.p.Array(shape=(2,))
members = [EndlessOptimizer(param, budget=None), optimizerlib.OnePlusOne(param)]
optimizer = optimizerlib.ConfPortfolio(optimizers=members)(param, budget=20)
optimizer.minimize(cost)
""",
    "chaining_with_scipy": """
chaining = optimizerlib.Chaining([optimizerlib.Cobyla, optimizerlib.OnePlusOne, optimizerlib.SQP], ["tenth", "most"])
optimizer = chaining(parametrization=3, budget=60)
optimizer.minimize(cost)
""",
}


@pytest.mark.parametrize("name", list(_EXIT_SCRIPTS))  # type: ignore
def test_recast_interpreter_exit_does_not_hang(name: str) -> None:
    # the optimizer is kept at module level until interpreter shutdown, which used to
    # wait forever for its background thread
    result = subprocess.run(
        [sys.executable, "-c", _EXIT_SCRIPT_HEADER + _EXIT_SCRIPTS[name]],
        timeout=120,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
