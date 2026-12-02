# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Optimizers from external libraries which provide their own ask and tell interface.

Unlike the optimizers of recastlib.py, they do not need to run the library in a background thread.
"""

import contextlib
import math
import shutil
import tempfile
import warnings
from pathlib import Path
import numpy as np
import nevergrad.common.typing as tp
from nevergrad.parametrization import parameter as p
from nevergrad.common import errors
from . import base
from .base import IntOrParameter
from . import recaster
from .recastlib import _NonObjectMinimizeBase


class _CmaFmin2(base.Optimizer):
    """IPOP-CMA-ES through pycma's ask/tell interface, with no thread.

    This reproduces what the recast version did with ``cma.fmin(..., sigma0=0.2, restarts=9)``:
    up to 10 runs with the population size doubling at each restart, the final mean of each run
    evaluated once, and NaN losses resampled. After these 10 runs, a new cycle starts from a
    random point. In dimension 1, BOBYQA is used instead.
    """

    _KEY = "#cmafmin2#"

    # pylint: disable=unused-argument
    def __init__(
        self,
        parametrization: IntOrParameter,
        budget: tp.Optional[int] = None,
        num_workers: int = 1,
        *,
        method: str = "CmaFmin2",
        random_restart: bool = False,
    ) -> None:
        super().__init__(parametrization, budget=budget, num_workers=num_workers)
        self._normalizer = p.helpers.Normalizer(self.parametrization)
        # with full bounds, CMA works in [0, 1]^d, otherwise in the standardized space
        self._bounded = self._normalizer.fully_bounded
        self._bobyqa: tp.Optional[base.Optimizer] = None
        if self.dimension == 1:  # cma does not work in dimension 1
            self._bobyqa = _NonObjectMinimizeBase(
                self.parametrization, budget=budget, num_workers=num_workers, method="BOBYQA"
            )
        self._es: tp.Any = None
        self._run_id = -1  # increased at each (re)start, to ignore late tells from a previous run
        self._irun = 0  # index of the run inside the current IPOP cycle
        self._popsize0 = 0.0
        self._x0: tp.Optional[np.ndarray] = None
        self._to_ask: tp.List[tp.Tuple[np.ndarray, bool]] = []  # (point in CMA space, is final mean)
        self._told: tp.List[tp.Tuple[np.ndarray, float]] = []
        self._final_mean_done = False

    def _new_es(self) -> None:
        import cma  # type: ignore  # pylint: disable=import-outside-toplevel

        if self._x0 is None:
            self._x0 = 0.5 * np.ones(self.dimension) if self._bounded else np.zeros(self.dimension)
        if self._irun > 9:  # all restarts done: cma.fmin returned and was called again from a random point
            self._irun = 0
            self._x0 = (
                0.5 + self._rng.uniform() * self._rng.uniform(low=-0.5, high=0.5, size=self.dimension)
                if self._bounded
                else self._rng.randn(self.dimension)
            )
        options: tp.Dict[str, tp.Any]
        if self._irun:
            # like cma.fmin: restart with the processed options of the previous run (so that defaults
            # depending on the population size are not recomputed), with a doubled population size
            options = dict(self._es.opts)
            options["popsize"] = self._popsize0 * 2**self._irun
        else:
            options = {"verbose": -9, "seed": np.nan, "randn": self._rng.randn}
            if self._bounded:
                options["bounds"] = [0.0, 1.0]
        self._es = cma.CMAEvolutionStrategy(self._x0, 0.2, options)
        if not self._irun:  # as in cma.fmin, from the processed option, which may not be an integer
            self._popsize0 = self._es.opts["popsize"]
        self._run_id += 1
        self._irun += 1
        self._to_ask = []
        self._told = []
        self._final_mean_done = False

    def _internal_ask_candidate(self) -> p.Parameter:
        if self._bobyqa is not None:
            return self._bobyqa.ask()
        if self._es is None:
            self._new_es()
        if not self._to_ask:
            es = self._es
            if es.stop():
                if not self._final_mean_done:
                    self._final_mean_done = True
                    mean = es.gp.pheno(es.mean, into_bounds=es.boundary_handler.repair)
                    self._to_ask.append((mean, True))
                else:
                    self._new_es()
            if not self._to_ask:
                self._to_ask = [(x, False) for x in self._es.ask()]
        x, is_mean = self._to_ask.pop(0)
        data = self._normalizer.backward(np.asarray(x, dtype=float)) if self._bounded else x
        candidate = self.parametrization.spawn_child().set_standardized_data(data)
        candidate._meta[self._KEY] = (self._run_id, x, is_mean)
        return candidate

    def _internal_tell_candidate(self, candidate: p.Parameter, loss: tp.FloatLoss) -> None:
        if self._bobyqa is not None:
            self._bobyqa.tell(candidate, loss)
            return
        run_id, x, is_mean = candidate._meta.get(self._KEY, (None, None, False))
        if run_id != self._run_id or is_mean:
            return  # final mean, previous run, or not from CMA (e.g. a suggestion)
        if np.isnan(loss):  # like cma's ask_and_eval: resample instead of telling
            self._to_ask.append((self._es.ask(1)[0], False))
            return
        self._told.append((x, float(loss)))
        if len(self._told) == self._es.popsize:
            self._es.tell([t[0] for t in self._told], [t[1] for t in self._told])
            self._told = []

    def _internal_tell_not_asked(self, candidate: p.Parameter, loss: tp.FloatLoss) -> None:
        if self._bobyqa is not None:
            self._bobyqa.tell(candidate, loss)

    def enable_pickling(self) -> None:
        if self._bobyqa is not None:
            self._bobyqa.enable_pickling()


def _never_called(config: tp.Any, seed: int = 0) -> float:
    raise RuntimeError("SMAC3 is used through ask and tell, so it should not call the objective function")


class _SMAC3(base.Optimizer):
    """SMAC3 (HyperparameterOptimizationFacade) through its ask/tell interface, with no thread.

    As in the previous recast version, the seed is SMAC's default (0) and points told without
    being asked are not passed to SMAC.
    """

    # pylint: disable=unused-argument
    def __init__(
        self,
        parametrization: IntOrParameter,
        budget: tp.Optional[int] = None,
        num_workers: int = 1,
        *,
        method: str = "SMAC3",
        random_restart: bool = False,
    ) -> None:
        super().__init__(parametrization, budget=budget, num_workers=num_workers)
        self._normalizer = p.helpers.Normalizer(self.parametrization)
        self._names = [f"x{i}" for i in range(self.dimension)]
        self._smac: tp.Any = None  # not pickled, rebuilt by replaying _history
        # ask (None) and tell (values, seed, loss) calls made to SMAC, in order
        self._history: tp.List[tp.Optional[tp.Tuple[tp.List[float], int, float]]] = []

    def _get_smac(self) -> tp.Any:
        # pylint: disable=import-outside-toplevel
        from ConfigSpace import ConfigurationSpace, UniformFloatHyperparameter  # type: ignore
        from smac import HyperparameterOptimizationFacade, Scenario  # type: ignore

        if self._smac is not None:
            return self._smac
        cs = ConfigurationSpace()
        hyperparameters = [UniformFloatHyperparameter(n, 0.0, 1.0, default_value=0.0) for n in self._names]
        (cs.add if hasattr(cs, "add") else cs.add_hyperparameters)(hyperparameters)  # add is ConfigSpace>=1.0
        # SMAC writes its scenario at construction: give it a private directory and delete it.
        # With overwrite=True it never resumes an earlier run, and tell(save=False) writes nothing.
        outdir = tempfile.mkdtemp(prefix="nevergrad_smac3_")
        try:
            scenario = Scenario(
                cs,
                deterministic=True,
                n_trials=100 if self.budget is None else self.budget,  # sizes the initial design
                output_directory=Path(outdir),
            )
            smac = HyperparameterOptimizationFacade(
                scenario, _never_called, overwrite=True, logging_level=False
            )
        finally:
            shutil.rmtree(outdir, ignore_errors=True)
        for call in self._history:  # SMAC uses its random state in ask too: replay both
            if call is None:
                smac.ask()
            else:
                self._smac_tell(smac, *call)
        self._smac = smac
        return smac

    def _smac_tell(self, smac: tp.Any, values: tp.List[float], seed: int, loss: float) -> None:
        # pylint: disable=import-outside-toplevel
        from ConfigSpace import Configuration  # type: ignore
        from smac.runhistory.dataclasses import TrialInfo, TrialValue  # type: ignore

        config = Configuration(smac.scenario.configspace, values=dict(zip(self._names, values)))
        smac.tell(TrialInfo(config=config, seed=seed), TrialValue(cost=loss), save=False)

    def _internal_ask_candidate(self) -> p.Parameter:
        info = self._get_smac().ask()
        self._history.append(None)
        values = [float(info.config[n]) for n in self._names]
        data = self._normalizer.backward(np.asarray(values, dtype=float))
        candidate = self.parametrization.spawn_child().set_standardized_data(data)
        candidate._meta["smac3"] = (values, info.seed)
        return candidate

    def _internal_tell_candidate(self, candidate: p.Parameter, loss: tp.FloatLoss) -> None:
        if "smac3" not in candidate._meta:
            return  # not asked to SMAC (e.g. a suggestion)
        values, seed = candidate._meta["smac3"]
        self._smac_tell(self._get_smac(), values, seed, float(loss))
        self._history.append((values, seed, float(loss)))

    def _internal_tell_not_asked(self, candidate: p.Parameter, loss: tp.FloatLoss) -> None:
        pass  # as for the other NonObjectOptimizer methods: only the bests are updated

    def _internal_provide_recommendation(self) -> tp.Optional[tp.ArrayLike]:
        if self._smac is None:
            return None
        incumbents = self._smac.intensifier.get_incumbents()
        if not incumbents:
            return None
        values = [float(incumbents[0][n]) for n in self._names]
        return self._normalizer.backward(np.asarray(values, dtype=float))

    def __getstate__(self) -> tp.Dict[str, tp.Any]:
        state = self.__dict__.copy()
        state["_smac"] = None  # SMAC holds lambdas and cannot be pickled
        return state


_PYSOT_PROBLEM_CLASS: tp.List[tp.Any] = []  # created on first use, since pySOT is an optional dependency


def _pysot_unit_cube_problem(dim: int) -> tp.Any:
    """Optimization problem in [0, 1]^d for pySOT, which only accepts subclasses of its OptimizationProblem"""
    if not _PYSOT_PROBLEM_CLASS:
        from pySOT.optimization_problems import OptimizationProblem  # type: ignore  # pylint: disable=import-outside-toplevel

        class UnitCubeProblem(OptimizationProblem):  # type: ignore
            def __init__(self, dim: int) -> None:  # pylint: disable=super-init-not-called
                self.dim = dim
                self.lb = np.zeros(dim)
                self.ub = np.ones(dim)
                self.int_var = np.array([], dtype=int)
                self.cont_var = np.arange(dim)

            def eval(self, x: tp.Any) -> float:
                raise RuntimeError("pySOT is used through ask and tell, so it should not evaluate")

            def __reduce__(self) -> tp.Any:  # the class is local, so pickle through the factory
                return (_pysot_unit_cube_problem, (self.dim,))

        _PYSOT_PROBLEM_CLASS.append(UnitCubeProblem)
    return _PYSOT_PROBLEM_CLASS[0](dim)


class _PySOT(base.Optimizer):
    """pySOT's DYCORS strategy, driven event by event without a POAP controller or thread."""

    # pylint: disable=unused-argument
    def __init__(
        self,
        parametrization: IntOrParameter,
        budget: tp.Optional[int] = None,
        num_workers: int = 1,
        *,
        method: str = "pysot",
        random_restart: bool = False,
    ) -> None:
        super().__init__(parametrization, budget=budget, num_workers=num_workers)
        self._normalizer = p.helpers.Normalizer(self.parametrization)
        self._negate = method == "negpysot"
        self._strategy: tp.Any = None
        self._np_state: tp.Any = None
        self._records: tp.Dict[str, tp.Any] = {}  # candidate uid -> POAP EvalRecord
        self._next_proposal: tp.Any = None
        self._terminated = False

    @contextlib.contextmanager
    def _private_np_random(self) -> tp.Iterator[None]:
        """pySOT samples with numpy's global RNG: give it a private state, seeded from self._rng"""
        if self._np_state is None:
            self._np_state = np.random.RandomState(self._rng.randint(2**32, dtype=np.uint64)).get_state()
        outer = np.random.get_state()
        np.random.set_state(self._np_state)
        try:
            yield
        finally:
            self._np_state = np.random.get_state()
            np.random.set_state(outer)

    def _make_strategy(self) -> tp.Any:
        # pylint: disable=import-outside-toplevel
        from pySOT.experimental_design import SymmetricLatinHypercube  # type: ignore
        from pySOT.strategy import DYCORSStrategy  # type: ignore
        from pySOT.surrogate import CubicKernel, LinearTail, RBFInterpolant  # type: ignore

        if self.budget is None:
            raise ValueError("pysot requires a budget")
        dim = self.dimension
        problem = _pysot_unit_cube_problem(dim)
        rbf = RBFInterpolant(
            dim=dim, lb=problem.lb, ub=problem.ub, kernel=CubicKernel(), tail=LinearTail(dim)
        )
        slhd = SymmetricLatinHypercube(dim=dim, num_pts=2 * (dim + 1))
        return DYCORSStrategy(
            opt_prob=problem, exp_design=slhd, surrogate=rbf, max_evals=self.budget, asynchronous=True
        )

    def _propose(self) -> tp.Any:
        """Returns pySOT's next evaluation, accepted, or None if it has none"""
        from poap.strategy import EvalRecord  # type: ignore  # pylint: disable=import-outside-toplevel

        if self._strategy is None:
            self._strategy = self._make_strategy()
        while not self._terminated:
            proposal = self._strategy.propose_action()
            if proposal is None:  # pySOT waits for pending evaluations
                return None
            if proposal.action == "eval":
                proposal.record = EvalRecord(proposal.args, status="pending")
                proposal.accept()
                return proposal
            if proposal.action == "terminate":
                proposal.accept()
                self._terminated = True
            else:
                proposal.reject()
        return None

    def _internal_ask_candidate(self) -> p.Parameter:
        proposal, self._next_proposal = self._next_proposal, None
        if proposal is None:
            with self._private_np_random():
                proposal = self._propose()
        if proposal is None:
            warnings.warn(
                "pySOT has nothing to propose, returning random points",
                errors.FinishedUnderlyingOptimizerWarning,
            )
            data = self._rng.normal(0, 1, self.dimension)
            return self.parametrization.spawn_child().set_standardized_data(data)
        # float32 as in the previous recast version, so that results do not change
        data = self._normalizer.backward(np.asarray(proposal.args[0], dtype=np.float32))
        candidate = self.parametrization.spawn_child().set_standardized_data(data)
        self._records[candidate.uid] = proposal.record
        return candidate

    def _internal_tell_candidate(self, candidate: p.Parameter, loss: tp.FloatLoss) -> None:
        record = self._records.pop(candidate.uid, None)
        if record is None:
            return  # random point, or not asked to pySOT (e.g. a suggestion)
        with self._private_np_random():
            if self._next_proposal is None:
                # The previous recast version ran pySOT in POAP's ThreadController, which got the
                # next proposal before passing the loss to pySOT, so that each point was chosen
                # without knowing the loss of the previous one. This is kept so that results do not change.
                self._next_proposal = self._propose()
            record.complete(-float(loss) if self._negate else float(loss))

    def _internal_tell_not_asked(self, candidate: p.Parameter, loss: tp.FloatLoss) -> None:
        pass  # as for the other NonObjectOptimizer methods: only the bests are updated


ASK_TELL_METHODS: tp.Dict[str, tp.Type[base.Optimizer]] = {
    "CmaFmin2": _CmaFmin2,
    "SMAC3": _SMAC3,
    "pysot": _PySOT,
    "negpysot": _PySOT,
}


class ExternalAskTellOptimizer(base.ConfiguredOptimizer):
    """Wrapper over optimizers of external libraries, through the libraries' own ask and tell interface.

    Parameters
    ----------
    method: str
        Name of the method to use among:

        - CmaFmin2: IPOP-CMA-ES from pycma, as run by ``cma.fmin(..., restarts=9)``
          (BOBYQA in dimension 1)
        - SMAC3: SMAC3's HyperparameterOptimizationFacade, with SMAC's default seed
        - pysot: pySOT's DYCORS strategy (negpysot maximizes instead)

    Note
    ----
    These optimizers do not support asking several candidates in a row
    """

    no_parallelization = True

    # pylint: disable=unused-argument
    def __init__(self, *, method: str) -> None:
        if method not in ASK_TELL_METHODS:
            raise ValueError(f"Unknown method {method!r}, expected one of {sorted(ASK_TELL_METHODS)}")
        super().__init__(ASK_TELL_METHODS[method], locals())


CmaFmin2 = ExternalAskTellOptimizer(method="CmaFmin2").set_name("CmaFmin2", register=True)
SMAC3 = ExternalAskTellOptimizer(method="SMAC3").set_name("SMAC3", register=True)
pysot = ExternalAskTellOptimizer(method="pysot").set_name("pysot", register=True)


_PYMOO_ALGORITHMS = {
    "de": "pymoo.algorithms.soo.nonconvex.de.DE",
    "ga": "pymoo.algorithms.soo.nonconvex.ga.GA",
    "brkga": "pymoo.algorithms.soo.nonconvex.brkga.BRKGA",
    "nelder-mead": "pymoo.algorithms.soo.nonconvex.nelder.NelderMead",
    "pattern-search": "pymoo.algorithms.soo.nonconvex.pattern.PatternSearch",
    "cmaes": "pymoo.algorithms.soo.nonconvex.cmaes.CMAES",
    "nsga2": "pymoo.algorithms.moo.nsga2.NSGA2",
    "rnsga2": "pymoo.algorithms.moo.rnsga2.RNSGA2",
    "nsga3": "pymoo.algorithms.moo.nsga3.NSGA3",
    "unsga3": "pymoo.algorithms.moo.unsga3.UNSGA3",
    "rnsga3": "pymoo.algorithms.moo.rnsga3.RNSGA3",
    "moead": "pymoo.algorithms.moo.moead.MOEAD",
    "ctaea": "pymoo.algorithms.moo.ctaea.CTAEA",
}


def _get_pymoo_algorithm(name: str, budget: tp.Optional[int], x0: tp.Optional[np.ndarray]) -> tp.Any:
    """Instantiate a pymoo algorithm by name (replaces removed pymoo.factory.get_algorithm)."""
    # pylint:disable=import-outside-toplevel
    import importlib

    if name in ("CMAES", "BIPOP"):
        from pymoo.algorithms.soo.nonconvex.cmaes import CMAES  # type: ignore

        if name == "CMAES":
            return CMAES(x0=x0, maxfevals=budget)
        return CMAES(
            x0=x0,
            sigma=0.5,
            restarts=2,
            maxfevals=budget,
            tolfun=1e-6,
            tolx=1e-6,
            restart_from_best=True,
            bipop=True,
        )
    module_path, class_name = _PYMOO_ALGORITHMS[name].rsplit(".", 1)
    return getattr(importlib.import_module(module_path), class_name)()


def _create_pymoo_problem(n_var: int, n_obj: int) -> tp.Any:
    # pylint:disable=import-outside-toplevel
    from pymoo.core.problem import Problem  # type: ignore

    class _PymooProblem(Problem):  # type: ignore
        def _evaluate(self, X, out, *args, **kwargs):
            raise RuntimeError("pymoo is used through ask and tell, so it should not evaluate")

    # pymoo works with bounded parameters in [-pi/2,pi/2], mapped to nevergrad's unbounded reals with tan.
    return _PymooProblem(n_var=n_var, n_obj=n_obj, n_ieq_constr=0, xl=-math.pi * 0.5, xu=math.pi * 0.5)


class _PymooMinimizeBase(base.Optimizer):
    """pymoo algorithm driven through its ask/tell interface, with no thread.

    Each population that pymoo asks for is handed out one candidate per ask,
    and passed back to pymoo once all its candidates have been told.
    """

    _ask_from_end = False  # order in which the candidates of a population are handed out

    def __init__(
        self,
        parametrization: IntOrParameter,
        budget: tp.Optional[int] = None,
        num_workers: int = 1,
        *,
        algorithm: str,
    ) -> None:
        super().__init__(parametrization, budget=budget, num_workers=num_workers)
        # configuration
        self.algorithm = algorithm
        self._no_hypervolume = True
        self._initial_seed = -1
        self._x0: tp.Optional[np.ndarray] = None
        # pymoo objects, not pickled but rebuilt by replaying _replay_log
        self._algorithm: tp.Any = None
        self._problem: tp.Any = None
        self._infills: tp.Any = None  # population (or individual) currently being evaluated
        # state of the current population
        self._todo: tp.List[int] = []  # indices of _infills which need evaluating
        self._to_ask: tp.List[p.Parameter] = []
        self._rows: tp.Dict[str, int] = {}  # uid of asked candidate -> row in _losses
        self._losses: tp.Optional[np.ndarray] = None
        self._replay_log: tp.List[np.ndarray] = []  # losses of each completed population
        self._finished = False

    def _start(self) -> None:
        if self._initial_seed == -1:
            self._initial_seed = self._rng.randint(2**30)
            if self.algorithm in ("CMAES", "BIPOP"):
                self._x0 = self._rng.uniform(0, 1, self.dimension)
        self._problem = _create_pymoo_problem(self.dimension, self.num_objectives)
        self._algorithm = _get_pymoo_algorithm(self.algorithm, self.budget, self._x0)
        self._algorithm.setup(self._problem, seed=self._initial_seed)

    def _next_infills(self) -> bool:
        """Runs pymoo until it asks for points to evaluate. Returns False if it has finished."""
        # pylint:disable=import-outside-toplevel
        from pymoo.core.population import Population  # type: ignore
        from pymoo.problems.static import StaticProblem  # type: ignore

        algo = self._algorithm
        while algo.has_next():
            infills = algo.ask()
            if infills is None:  # nothing to evaluate in this iteration (as in pymoo's Algorithm.next)
                algo.tell()
                continue
            pop = infills if isinstance(infills, Population) else Population.create(infills)
            wanted = algo.evaluator.evaluate_values_of
            todo = [i for i, ind in enumerate(pop) if not all(e in ind.evaluated for e in wanted)]
            if not todo:  # already evaluated, pymoo's evaluator would not evaluate them again
                empty = StaticProblem(self._problem, F=np.zeros((0, self.num_objectives)))
                algo.evaluator.eval(empty, infills)
                algo.tell(infills=infills)
                continue
            self._infills, self._todo = infills, todo
            self._losses = np.full((len(todo), self.num_objectives), np.nan)
            return True
        return False

    def _complete_infills(self, losses: np.ndarray) -> None:
        from pymoo.problems.static import StaticProblem  # pylint:disable=import-outside-toplevel

        # going through the evaluator keeps pymoo's evaluation count right
        self._algorithm.evaluator.eval(StaticProblem(self._problem, F=losses), self._infills)
        self._algorithm.tell(infills=self._infills)
        self._infills, self._todo, self._losses = None, [], None

    def _internal_ask_candidate(self) -> p.Parameter:
        if self.num_objectives == 0:
            # dummy ask i.e. not activating pymoo until num_objectives is set
            warnings.warn(
                "with this optimizer, it is more efficient to set num_objectives before the optimization begins",
                errors.NevergradRuntimeWarning,
            )
            # We need to get a datapoint that is a random point in parameter space,
            # and waste an evaluation on it.
            return self.parametrization.spawn_child()
        if self._algorithm is None and not self._finished:
            self._start()
        if not self._to_ask:
            if self._rows:
                raise recaster.TooManyAskError(
                    "You can't get a new batch until the old one has been fully told on."
                )
            if self._finished or not self._next_infills():
                self._finished = True
                warnings.warn(
                    "Underlying optimizer has already converged, returning random points",
                    errors.FinishedUnderlyingOptimizerWarning,
                )
                data = self._rng.normal(0, 1, self.dimension)
                return self.parametrization.spawn_child().set_standardized_data(data)
            points = np.atleast_2d(self._infills.get("X"))[self._todo]
            for row, point in enumerate(points):
                candidate = self.parametrization.spawn_child().set_standardized_data(np.tan(point))
                self._rows[candidate.uid] = row
                self._to_ask.append(candidate)
        return self._to_ask.pop() if self._ask_from_end else self._to_ask.pop(0)

    def _internal_tell_candidate(self, candidate: p.Parameter, loss: tp.FloatLoss) -> None:
        row = self._rows.pop(candidate.uid, None)
        if row is None:
            return  # dummy or random point, or not asked to pymoo (e.g. a suggestion)
        assert self._losses is not None
        try:
            self._losses[row] = candidate.losses  # all objectives
        except RuntimeError:  # base.ask's cheap constraint loop tells before any loss is set
            self._losses[row] = loss
        if not self._rows and not self._to_ask:
            losses = self._losses
            self._replay_log.append(losses)
            self._complete_infills(losses)

    def _internal_tell_not_asked(self, candidate: p.Parameter, loss: tp.FloatLoss) -> None:
        raise errors.TellNotAskedNotSupportedError

    def __getstate__(self) -> tp.Dict[str, tp.Any]:
        state = self.__dict__.copy()
        state["_algorithm"] = state["_problem"] = state["_infills"] = None
        return state

    def __setstate__(self, state: tp.Dict[str, tp.Any]) -> None:
        self.__dict__.update(state)
        if self._algorithm is not None or self._initial_seed == -1 or self._finished:
            return  # nothing to rebuild
        losses, todo = self._losses, self._todo
        self._start()  # pymoo is deterministic given its seed: replay what it was told
        for told in self._replay_log:
            if not self._next_infills() or len(told) != len(self._todo):
                raise RuntimeError("Mismatch in pymoo replay while unpickling.")
            self._complete_infills(told)
        if losses is not None:  # a population was being evaluated
            if not self._next_infills() or self._todo != todo:
                raise RuntimeError("Mismatch in pymoo replay while unpickling.")
            self._losses = losses


class Pymoo(base.ConfiguredOptimizer):
    """Wrapper over Pymoo optimizer implementations, in standard ask and tell format.
    This is actually an import from Pymoo Optimize.

    Parameters
    ----------
    algorithm: str

        Use "algorithm-name" with following names to access algorithm classes:
        Single-Objective
        -"de"
        -'ga'
        -"brkga"
        -"nelder-mead"
        -"pattern-search"
        -"cmaes"
        Multi-Objective
        -"nsga2"
        Multi-Objective requiring reference directions, points or lines
        -"rnsga2"
        -"nsga3"
        -"unsga3"
        -"rnsga3"
        -"moead"
        -"ctaea"

    Note
    ----
    These optimizers do not support asking several candidates in a row
    """

    no_parallelization = True

    # pylint: disable=unused-argument
    def __init__(self, *, algorithm: str) -> None:
        super().__init__(_PymooMinimizeBase, locals())


class _PymooBatchMinimizeBase(_PymooMinimizeBase):
    _ask_from_end = True

    @property
    def batch_size(self) -> int:
        """Number of points in the population currently being evaluated"""
        return 0 if self._losses is None else len(self._losses)

    def can_ask(self) -> bool:
        """Whether a new ask is possible: a new population can only start once the previous one is fully told"""
        return bool(self._to_ask) or not self._rows


class PymooBatch(base.ConfiguredOptimizer):
    """Wrapper over Pymoo optimizer implementations, in standard ask and tell format.
    This is actually an import from Pymoo Optimize.

    Parameters
    ----------
    algorithm: str

        Use "algorithm-name" with following names to access algorithm classes:
        Single-Objective
        -"de"
        -'ga'
        -"brkga"
        -"nelder-mead"
        -"pattern-search"
        -"cmaes"
        Multi-Objective
        -"nsga2"
        Multi-Objective requiring reference directions, points or lines
        -"rnsga2"
        -"nsga3"
        -"unsga3"
        -"rnsga3"
        -"moead"
        -"ctaea"

    Note
    ----
    All the points of a population can be asked before any is told,
    but a population must be fully told before the next one can be asked (see can_ask).
    """

    # pylint: disable=unused-argument
    def __init__(self, *, algorithm: str) -> None:
        super().__init__(_PymooBatchMinimizeBase, locals())


PymooCMAES = Pymoo(algorithm="CMAES").set_name("PymooCMAES", register=True)
PymooBIPOP = Pymoo(algorithm="BIPOP").set_name("PymooBIPOP", register=True)
PymooNSGA2 = Pymoo(algorithm="nsga2").set_name("PymooNSGA2", register=True)
PymooBatchNSGA2 = PymooBatch(algorithm="nsga2").set_name("PymooBatchNSGA2", register=False)
