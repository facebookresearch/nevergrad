# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import contextlib
import functools
import math
import shutil
import tempfile
import warnings
import weakref
from pathlib import Path
import numpy as np
from scipy import optimize as scipyoptimize
import nevergrad.common.typing as tp
from nevergrad.parametrization import parameter as p
from nevergrad.common import errors
from . import base
from .base import IntOrParameter
from . import recaster


class _NonObjectMinimizeBase(recaster.SequentialRecastOptimizer):
    def __init__(
        self,
        parametrization: IntOrParameter,
        budget: tp.Optional[int] = None,
        num_workers: int = 1,
        *,
        method: str = "Nelder-Mead",
        random_restart: bool = False,
    ) -> None:
        super().__init__(parametrization, budget=budget, num_workers=num_workers)
        self.multirun = 1  # work in progress
        self._normalizer: tp.Any = None
        self.initial_guess: tp.Optional[tp.ArrayLike] = None
        # configuration
        # assert method in ["Nelder-Mead", "COBYLA", "SLSQP", "Powell", "BOBYQA", "AX"], f"Unknown method '{method}'"
        # assert method in ["SMAC3", "SMAC", "Nelder-Mead", "COBYLA", "SLSQP", "Powell"], f"Unknown method '{method}'"
        self.method = method
        self.random_restart = random_restart
        # self._normalizer = p.helpers.Normalizer(self.parametrization)
        assert (
            method
            in [
                "CmaFmin2",
                "gomea",
                "gomeablock",
                "gomeatree",
                "SMAC3",
                "BFGS",
                "RBFGS",
                "LBFGSB",
                "L-BFGS-B",
                "SMAC",
                "AX",
                "Lamcts",
                "Nelder-Mead",
                "COBYLA",
                "BOBYQA",
                "SLSQP",
                "pysot",
                "negpysot",
                "Powell",
            ]
            or "NLOPT" in method
            or "DS" in method
            or "BFGS" in method
        ), f"Unknown method '{method}'"
        if "NLOPT" in method or "AX" in method or "BOBYQA" in method or "SMAC" in method:
            normalizer = p.helpers.Normalizer(self.parametrization)
            #            if normalizer.fully_bounded or method == "AX" or "pysot" == method or "SMAC" in method:
            #                self._normalizer = normalizer
            self._normalizer = normalizer

    def _internal_tell_not_asked(self, candidate: p.Parameter, loss: tp.Loss) -> None:
        """Called whenever calling "tell" on a candidate that was not "asked".
        Defaults to the standard tell pipeline.
        """  # We do not do anything; this just updates the current best.

    def get_optimization_function(self) -> tp.Callable[[tp.Callable[[tp.ArrayLike], float]], tp.ArrayLike]:
        return functools.partial(self._optimization_function, weakref.proxy(self))

    @staticmethod
    def _optimization_function(
        weakself: tp.Any, objective_function: tp.Callable[[tp.ArrayLike], float]
    ) -> tp.ArrayLike:
        # pylint:disable=unused-argument
        budget = np.inf if weakself.budget is None else weakself.budget
        best_res = np.inf
        best_x: np.ndarray = weakself.current_bests["average"].x
        if weakself.initial_guess is not None:
            best_x = np.array(weakself.initial_guess, copy=True)  # copy, just to make sure it is not modified

        remaining: float = budget - weakself._num_ask

        def ax_obj(p):
            data = [p["x" + str(i)] for i in range(weakself.dimension)]  # type: ignore
            if weakself._normalizer:
                data = weakself._normalizer.backward(np.asarray(data, dtype=np.float64))
            return objective_function(data)

        while remaining > 0:  # try to restart if budget is not elapsed
            # print(f"Iteration with remaining={remaining}")
            options: tp.Dict[str, tp.Any] = {} if weakself.budget is None else {"maxiter": remaining}
            if weakself.method == "BOBYQA":
                import pybobyqa  # type: ignore

                res = pybobyqa.solve(objective_function, best_x, maxfun=budget, do_logging=False)
                if res.f < best_res:
                    best_res = res.f
                    best_x = res.x
            elif weakself.method[:2] == "DS":
                import directsearch  # type: ignore

                dict_solvers = {
                    "base": directsearch.solve_directsearch,
                    "proba": directsearch.solve_probabilistic_directsearch,
                    "subspace": directsearch.solve_subspace_directsearch,
                    "3p": directsearch.solve_stp,
                }
                solve = dict_solvers[weakself.method[2:]]
                best_x = solve(objective_function, x0=best_x, maxevals=budget).x
                if weakself._normalizer is not None:
                    best_x = weakself._normalizer.backward(np.asarray(best_x, dtype=np.float32))
            elif weakself.method[:3] == "PDS":
                import directsearch  # type: ignore

                solve = directsearch.solve_probabilistic_directsearch
                DSseed = int(weakself.method[3:])
                best_x = solve(
                    objective_function,
                    x0=best_x,
                    maxevals=budget,
                    gamma_inc=1.0 + np.random.RandomState(DSseed).rand() * 3.0,
                    gamma_dec=np.random.RandomState(DSseed + 42).rand(),
                ).x
                if weakself._normalizer is not None:
                    best_x = weakself._normalizer.backward(np.asarray(best_x, dtype=np.float32))
            elif weakself.method == "AX":
                from ax import optimize as axoptimize  # type: ignore

                parameters = [
                    {"name": "x" + str(i), "type": "range", "bounds": [0.0, 1.0]}
                    for i in range(weakself.dimension)
                ]
                best_parameters, _best_values, _experiment, _model = axoptimize(
                    parameters, evaluation_function=ax_obj, minimize=True, total_trials=budget
                )
                best_x = np.array([float(best_parameters["x" + str(i)]) for i in range(weakself.dimension)])
                best_x = weakself._normalizer.backward(np.asarray(best_x, dtype=float))
            # options: tp.Dict[str, tp.Any] = {} if weakself.budget is None else {"maxiter": remaining}
            elif weakself.method[:5] == "NLOPT":
                # This is NLOPT, used as in the PCSE simulator notebook.
                # ( https://github.com/ajwdewit/pcse_notebooks ).
                import nlopt  # type: ignore

                def nlopt_objective_function(*args):
                    try:
                        data = np.asarray([arg for arg in args if len(arg) > 0])[0]
                    except Exception as e:
                        raise ValueError(f"{e}:\n{args}\n {[arg for arg in args]}")
                    assert len(data) == weakself.dimension, (
                        str(data) + " does not have length " + str(weakself.dimension)
                    )
                    if weakself._normalizer is not None:
                        data = weakself._normalizer.backward(np.asarray(data, dtype=np.float32))
                    return objective_function(data)

                # Sbplx (based on Subplex) is used by default.
                nlopt_param = (
                    getattr(nlopt, weakself.method[6:]) if len(weakself.method) > 5 else nlopt.LN_SBPLX
                )
                opt = nlopt.opt(nlopt_param, weakself.dimension)
                # Assign the objective function calculator
                opt.set_min_objective(nlopt_objective_function)
                # Set the bounds.
                opt.set_lower_bounds(np.zeros(weakself.dimension))
                opt.set_upper_bounds(np.ones(weakself.dimension))
                # opt.set_initial_step([0.05, 0.05])
                opt.set_maxeval(budget)

                # Start the optimization with the first guess
                firstguess = 0.5 * np.ones(weakself.dimension)
                best_x = opt.optimize(firstguess)
                # print("\noptimum at TDWI: %s, SPAN: %s" % (x[0], x[1]))
                # print("minimum value = ",  opt.last_optimum_value())
                # print("result code = ", opt.last_optimize_result())
                # print("With %i function calls" % objfunc_calculator.n_calls)
                if weakself._normalizer is not None:
                    best_x = weakself._normalizer.backward(np.asarray(best_x, dtype=np.float32))
            #            elif weakself.method == "SMAC":
            #                import smac  # noqa  # pylint: disable=unused-import
            #                import scipy.optimize  # noqa  # pylint: disable=unused-import
            #                from smac.facade.func_facade import fmin_smac  # noqa  # pylint: disable=unused-import
            #
            #                import threading
            #                import os
            #                import time
            #                from pathlib import Path
            #
            #                the_date = str(time.time())
            #                feed = "/tmp/smac_feed" + the_date + ".txt"
            #                fed = "/tmp/smac_fed" + the_date + ".txt"
            #
            #                def dummy_function():
            #                    for u in range(remaining):
            #                        print(f"side thread waiting for request... ({u}/{weakself.budget})")
            #                        while (not Path(feed).is_file()) or os.stat(feed).st_size == 0:
            #                            time.sleep(0.1)
            #                        time.sleep(0.1)
            #                        print("side thread happy to work on a request...")
            #                        data = np.loadtxt(feed)
            #                        os.remove(feed)
            #                        print("side thread happy to really work on a request...")
            #                        res = objective_function(data)
            #                        print("side thread happy to forward the result of a request...")
            #                        f = open(fed, "w")
            #                        f.write(str(res))
            #                        f.close()
            #                    return
            #
            #                thread = threading.Thread(target=dummy_function)
            #                thread.start()
            #
            #                def smac_obj(p):
            #                    print(f"SMAC proposes {p}")
            #                    data = weakself._normalizer.backward(
            #                        np.asarray([p[i] for i in range(len(p))], dtype=np.float)
            #                    )
            #                    print(f"converted to {data}")
            #                    if Path(fed).is_file():
            #                        os.remove(fed)
            #                    np.savetxt(feed, data)
            #                    while (not Path(fed).is_file()) or os.stat(fed).st_size == 0:
            #                        time.sleep(0.1)
            #                    time.sleep(0.1)
            #                    f = open(fed, "r")
            #                    res = np.float(f.read())
            #                    f.close()
            #                    print(f"SMAC will receive {res}")
            #                    return res
            #
            #                print(f"start SMAC optimization with budget {budget} in dimension {weakself.dimension}")
            #                assert budget is not None
            #                x, cost, _ = fmin_smac(
            #                    # func=lambda x: sum([(x_ - 1.234)**2  for x_ in x]),
            #                    func=smac_obj,
            #                    x0=[0.0] * weakself.dimension,
            #                    bounds=[(0.0, 1.0)] * weakself.dimension,
            #                    maxfun=remaining,
            #                    rng=weakself._rng.randint(5000),
            #                )  # Passing a seed makes fmin_smac determistic
            #                print("end SMAC optimization")
            #                thread.join()
            #                weakself._num_ask = budget
            #
            #                if cost < best_res:
            #                    best_res = cost
            #                    best_x = weakself._normalizer.backward(np.asarray(x, dtype=float))
            #

            #            elif "gomea" in weakself.method:
            #                import gomea
            #
            #                class gomea_function(gomea.fitness.BBOFitnessFunctionRealValued):
            #                    def objective_function(self, objective_index, data):  # type: ignore
            #                        if weakself._normalizer is not None:
            #                            data = weakself._normalizer.backward(np.asarray(data, dtype=np.float32))
            #                        return objective_function(data)
            #
            #                gomea_f = gomea_function(weakself.dimension)
            #                lm = {
            #                    "gomea": gomea.linkage.Univariate(),
            #                    "gomeablock": gomea.linkage.BlockMarginalProduct(2),
            #                    "gomeatree": gomea.linkage.LinkageTree("NMI".encode(), True, 0),
            #                }[weakself.method]
            #                rvgom = gomea.RealValuedGOMEA(
            #                    fitness=gomea_f,
            #                    linkage_model=lm,
            #                    lower_init_range=0.0,
            #                    upper_init_range=1.0,
            #                    max_number_of_evaluations=budget,
            #                )
            #                rvgom.run()
            #                best_x = gomea_f.best_x

            else:
                # COBYLA uses tol as its final trust region radius (rhoend), which must be positive:
                # since scipy 1.16, tol=0 is replaced by 1e-6 with a warning, so pass 1e-6 directly (#1702).
                res = scipyoptimize.minimize(
                    objective_function,
                    (
                        best_x
                        if not weakself.random_restart
                        else weakself._rng.normal(0.0, 1.0, weakself.dimension)
                    ),
                    method=weakself.method,
                    options=options,
                    tol=1e-6 if weakself.method == "COBYLA" else 0,
                )
                if res.fun < best_res:
                    best_res = res.fun
                    best_x = res.x
            remaining = budget - weakself._num_ask
        assert best_x is not None
        return best_x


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


# methods of NonObjectOptimizer which use the library's own ask and tell instead of a recast thread
_ASK_TELL_METHODS: tp.Dict[str, tp.Type[base.Optimizer]] = {
    "CmaFmin2": _CmaFmin2,
    "SMAC3": _SMAC3,
    "pysot": _PySOT,
    "negpysot": _PySOT,
}


class NonObjectOptimizer(base.ConfiguredOptimizer):
    """Wrapper over Scipy optimizer implementations, in standard ask and tell format.
    This is actually an import from scipy-optimize, including Sequential Quadratic Programming,

    Parameters
    ----------
    method: str
        Name of the method to use among:

        - Nelder-Mead
        - COBYLA
        - SQP (or SLSQP): very powerful e.g. in continuous noisy optimization. It is based on
          approximating the objective function by quadratic models.
        - Powell
        - NLOPT* (https://nlopt.readthedocs.io/en/latest/; by default, uses Sbplx, based on Subplex);
            can be NLOPT,
                NLOPT_LN_SBPLX,
                NLOPT_LN_PRAXIS,
                NLOPT_GN_DIRECT,
                NLOPT_GN_DIRECT_L,
                NLOPT_GN_CRS2_LM,
                NLOPT_GN_AGS,
                NLOPT_GN_ISRES,
                NLOPT_GN_ESCH,
                NLOPT_LN_COBYLA,
                NLOPT_LN_BOBYQA,
                NLOPT_LN_NEWUOA_BOUND,
                NLOPT_LN_NELDERMEAD.
    random_restart: bool
        whether to restart at a random point if the optimizer converged but the budget is not entirely
        spent yet (otherwise, restarts from best point)

    Note
    ----
    These optimizers do not support asking several candidates in a row
    """

    recast = True
    no_parallelization = True

    # pylint: disable=unused-argument
    def __init__(self, *, method: str = "Nelder-Mead", random_restart: bool = False) -> None:
        super().__init__(_ASK_TELL_METHODS.get(method, _NonObjectMinimizeBase), locals())
        self.recast = method not in _ASK_TELL_METHODS


AX = NonObjectOptimizer(method="AX").set_name("AX", register=True)
BOBYQA = NonObjectOptimizer(method="BOBYQA").set_name("BOBYQA", register=True)
NelderMead = NonObjectOptimizer(method="Nelder-Mead").set_name("NelderMead", register=True)
CmaFmin2 = NonObjectOptimizer(method="CmaFmin2").set_name("CmaFmin2", register=True)
# GOMEA = NonObjectOptimizer(method="gomea").set_name("GOMEA", register=True)
# GOMEABlock = NonObjectOptimizer(method="gomeablock").set_name("GOMEABlock", register=True)
# GOMEATree = NonObjectOptimizer(method="gomeatree").set_name("GOMEATree", register=True)
# NLOPT = NonObjectOptimizer(method="NLOPT").set_name("NLOPT", register=True)
Powell = NonObjectOptimizer(method="Powell").set_name("Powell", register=True)
RPowell = NonObjectOptimizer(method="Powell", random_restart=True).set_name("RPowell", register=True)
BFGS = NonObjectOptimizer(method="BFGS", random_restart=False).set_name("BFGS", register=True)
RBFGS = NonObjectOptimizer(method="BFGS", random_restart=True).set_name("RBFGS", register=True)
LBFGSB = NonObjectOptimizer(method="L-BFGS-B", random_restart=True).set_name("LBFGSB", register=True)
Cobyla = NonObjectOptimizer(method="COBYLA").set_name("Cobyla", register=True)
RCobyla = NonObjectOptimizer(method="COBYLA", random_restart=True).set_name("RCobyla", register=True)
SQP = NonObjectOptimizer(method="SLSQP").set_name("SQP", register=True)
SLSQP = SQP  # Just so that people who are familiar with SLSQP naming are not lost.
RSQP = NonObjectOptimizer(method="SLSQP", random_restart=True).set_name("RSQP", register=True)
RSLSQP = RSQP  # Just so that people who are familiar with SLSQP naming are not lost.
# NEWUOA = NonObjectOptimizer(method="NLOPT_LN_NEWUOA_BOUND").set_name("NEWUOA", register=True)
NLOPT_LN_SBPLX = NonObjectOptimizer(method="NLOPT_LN_SBPLX").set_name("NLOPT_LN_SBPLX", register=True)
NLOPT_LN_PRAXIS = NonObjectOptimizer(method="NLOPT_LN_PRAXIS").set_name("NLOPT_LN_PRAXIS", register=True)
NLOPT_GN_DIRECT = NonObjectOptimizer(method="NLOPT_GN_DIRECT").set_name("NLOPT_GN_DIRECT", register=True)
NLOPT_GN_DIRECT_L = NonObjectOptimizer(method="NLOPT_GN_DIRECT_L").set_name(
    "NLOPT_GN_DIRECT_L", register=True
)
NLOPT_GN_CRS2_LM = NonObjectOptimizer(method="NLOPT_GN_CRS2_LM").set_name("NLOPT_GN_CRS2_LM", register=True)
NLOPT_GN_AGS = NonObjectOptimizer(method="NLOPT_GN_AGS").set_name("NLOPT_GN_AGS", register=True)
NLOPT_GN_ISRES = NonObjectOptimizer(method="NLOPT_GN_ISRES").set_name("NLOPT_GN_ISRES", register=True)
NLOPT_GN_ESCH = NonObjectOptimizer(method="NLOPT_GN_ESCH").set_name("NLOPT_GN_ESCH", register=True)
NLOPT_LN_COBYLA = NonObjectOptimizer(method="NLOPT_LN_COBYLA").set_name("NLOPT_LN_COBYLA", register=True)
NLOPT_LN_BOBYQA = NonObjectOptimizer(method="NLOPT_LN_BOBYQA").set_name("NLOPT_LN_BOBYQA", register=True)
NLOPT_LN_NEWUOA_BOUND = NonObjectOptimizer(method="NLOPT_LN_NEWUOA_BOUND").set_name(
    "NLOPT_LN_NEWUOA_BOUND", register=True
)
NLOPT_LN_NELDERMEAD = NonObjectOptimizer(method="NLOPT_LN_NELDERMEAD").set_name(
    "NLOPT_LN_NELDERMEAD", register=True
)
# AX = NonObjectOptimizer(method="AX").set_name("AX", register=True)
# BOBYQA = NonObjectOptimizer(method="BOBYQA").set_name("BOBYQA", register=True)
# SMAC = NonObjectOptimizer(method="SMAC").set_name("SMAC", register=True)
SMAC3 = NonObjectOptimizer(method="SMAC3").set_name("SMAC3", register=True)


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


##Not yet included, coming.
# from .lamcts.MCTS import lamcts_minimize
#
#
# class _LamctsMinimizeBase(recaster.SequentialRecastOptimizer):
#    def __init__(
#        self,
#        parametrization: IntOrParameter,
#        budget: tp.Optional[int] = None,
#        num_workers: int = 1,
#        *,
#        method: str = "Nelder-Mead",
#        random_restart: bool = False,
#        device: str = "cpu",
#    ) -> None:
#        super().__init__(parametrization, budget=budget, num_workers=num_workers)
#        self.multirun = 1  # work in progress
#        normalizer = p.helpers.Normalizer(self.parametrization)
#        self._normalizer = normalizer
#
#        self.initial_guess: tp.Optional[tp.ArrayLike] = None
#        # configuration
#        assert method in ["Nelder-Mead", "COBYLA", "SLSQP", "Powell"], f"Unknown method '{method}'"
#        self.method = method
#        self.random_restart = random_restart
#        self.device = device
#
#    def _internal_tell_not_asked(self, candidate: p.Parameter, value: float) -> None:
#        """Called whenever calling "tell" on a candidate that was not "asked".
#        Defaults to the standard tell pipeline.
#        """  # We do not do anything; this just updates the current best.
#
#    def get_optimization_function(self) -> tp.Callable[[tp.Callable[[tp.ArrayLike], float]], tp.ArrayLike]:
#        # create a different sub-instance, so that the current instance is not referenced by the thread
#        # (consequence: do not create a thread at initialization, or we get a thread explosion)
#        subinstance = self.__class__(
#            parametrization=self.parametrization,
#            budget=self.budget,
#            num_workers=self.num_workers,
#            method=self.method,
#            random_restart=self.random_restart,
#        )
#        subinstance.archive = self.archive
#        subinstance.current_bests = self.current_bests
#        return subinstance._optimization_function
#
#    def _optimization_function(self, objective_function: tp.Callable[[tp.ArrayLike], float]) -> tp.ArrayLike:
#        # pylint:disable=unused-argument
#        budget = np.inf if self.budget is None else self.budget
#        best_res = np.inf
#        best_x: np.ndarray = self.current_bests["average"].x  # np.zeros(self.dimension)
#        if self.initial_guess is not None:
#            best_x = np.array(self.initial_guess, copy=True)  # copy, just to make sure it is not modified
#        remaining = budget - self._num_ask
#        while remaining > 0:  # try to restart if budget is not elapsed
#            options: Dict[str, int] = {} if self.budget is None else {"maxiter": remaining}
#
#            def lamcts_obj(data):
#                # print("transform", data)
#                data = (data + 1.0) / 2.0
#                data = self._normalizer.backward(np.asarray(data, dtype=np.float))
#                return objective_function(data)
#
#            res = lamcts_minimize(
#                # func=objective_function,
#                func=lamcts_obj,
#                dims=self.parametrization.dimension,
#                budget=self.budget,
#                device=self.device,
#                #                best_x if not self.random_restart else self._rng.normal(0.0, 1.0, self.dimension),
#                #                method=self.method,
#                #                options=options,
#                #                tol=0,
#            )
#            # def lamcts_minimize(func, dims, budget, lb=None, ub=None):
#            if res.fun < best_res:
#                best_res = res.fun
#                best_x = res.x
#                best_x = 2.0 * weakself._normalizer.backward(np.asarray(best_x, dtype=np.float32)) - 1.0
#            remaining = budget - self._num_ask
#        return best_x
#
#
# class LamctsOptimizer(base.ConfiguredOptimizer):
#    """Wrapper over Lamcts optimizer implementations, in standard ask and tell format.
#    Sequential Quadratic Programming. Inside Nevergrad, this code is in https://github.com/facebookresearch/nevergrad/blob/master/nevergrad/optimization/optimizerlib.py; this is actually an import from scipy-optimize. It is very powerful e.g. in continuous noisy optimization. It is based on approximating the objective function by quadratic models.
#
#        Parameters
#        ----------
#        method: str
#            Name of the method to use among:
#
#            - Nelder-Mead
#            - COBYLA
#            - SQP (or SLSQP): very powerful e.g. in continuous noisy optimization. It is based on
#              approximating the objective function by quadratic models.
#            - Powell
#        random_restart: bool
#            whether to restart at a random point if the optimizer converged but the budget is not entirely
#            spent yet (otherwise, restarts from best point)
#
#        Note
#        ----
#        These optimizers do not support asking several candidates in a row
#    """
#
#    recast = True
#    no_parallelization = True
#
#    # pylint: disable=unused-argument
#    def __init__(self, *, random_restart: bool = False, device: str = "cpu") -> None:
#        super().__init__(_LamctsMinimizeBase, locals())
#

PymooBatchNSGA2 = PymooBatch(algorithm="nsga2").set_name("PymooBatchNSGA2", register=False)
pysot = NonObjectOptimizer(method="pysot").set_name("pysot", register=True)

DSbase = NonObjectOptimizer(method="DSbase").set_name("DSbase", register=True)
DS3p = NonObjectOptimizer(method="DS3p").set_name("DS3p", register=True)
DSsubspace = NonObjectOptimizer(method="DSsubspace").set_name("DSsubspace", register=True)
DSproba = NonObjectOptimizer(method="DSproba").set_name("DSproba", register=True)
# DSproba2 = NonObjectOptimizer(method="PDS2").set_name("DSproba2", register=True)
# DSproba3 = NonObjectOptimizer(method="PDS3").set_name("DSproba3", register=True)
# DSproba4 = NonObjectOptimizer(method="PDS4").set_name("DSproba4", register=True)
# DSproba5 = NonObjectOptimizer(method="PDS5").set_name("DSproba5", register=True)
# DSproba6 = NonObjectOptimizer(method="PDS6").set_name("DSproba6", register=True)
# DSproba7 = NonObjectOptimizer(method="PDS7").set_name("DSproba7", register=True)
# DSproba8 = NonObjectOptimizer(method="PDS8").set_name("DSproba8", register=True)
# DSproba9 = NonObjectOptimizer(method="PDS9").set_name("DSproba9", register=True)
