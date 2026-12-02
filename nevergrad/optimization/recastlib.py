# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import functools
import weakref
import numpy as np
from scipy import optimize as scipyoptimize
import nevergrad.common.typing as tp
from nevergrad.parametrization import parameter as p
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
                "gomea",
                "gomeablock",
                "gomeatree",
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
        super().__init__(_non_object_optimizer_class(method), locals())
        self.recast = method not in _EXTERNAL_ASK_TELL_METHODS


# methods which now use their library's own ask and tell interface (see externallib.py),
# still accepted by NonObjectOptimizer for backward compatibility
_EXTERNAL_ASK_TELL_METHODS = ("CmaFmin2", "SMAC3", "pysot", "negpysot")


def _non_object_optimizer_class(method: str) -> tp.Type[base.Optimizer]:
    if method in _EXTERNAL_ASK_TELL_METHODS:
        from . import externallib  # pylint: disable=import-outside-toplevel  # externallib imports recastlib

        return externallib.ASK_TELL_METHODS[method]
    return _NonObjectMinimizeBase


AX = NonObjectOptimizer(method="AX").set_name("AX", register=True)
BOBYQA = NonObjectOptimizer(method="BOBYQA").set_name("BOBYQA", register=True)
NelderMead = NonObjectOptimizer(method="Nelder-Mead").set_name("NelderMead", register=True)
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
