from typing import Any
from dataclasses import dataclass, field
from enum import Enum, auto
from math import ceil, floor, inf

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array


@dataclass(frozen=True)
class ScipySolver:
    """SciPy MILP options; presolve defaults off due to invalid HiGHS incumbents."""
    time_limit: float | None = 0.1
    node_limit: int | None = None
    presolve: bool = False
    disp: bool = False
    mip_rel_gap: float | None = None

    def options(self) -> dict:
        return {
            key: value
            for key, value in vars(self).items()
            if value is not None
        }

Solver = Any
StandardSolverArgs = {"time_limit": 0.1}
StandardSolver = ScipySolver
try:
    import pulp as pl
    if pl.HiGHS_CMD().available():
        StandardSolverArgs = {"timeLimit": 0.1, "msg": False, "threads": 1}
        StandardSolver = pl.HiGHS_CMD
    elif pl.PYGLPK().available():
        StandardSolverArgs = {"timeLimit": 0.1, "msg": False, "threads": 1}
        StandardSolver = pl.PYGLPK
except ImportError:
    pass

@dataclass(eq=False)
class LinearExpression:
    terms: dict[int, int | float] = field(default_factory=dict)
    constant: int | float = 0

    def __add__(self, other):
        other = self._expr(other)
        terms = self.terms.copy()
        for index, coefficient in other.terms.items():
            terms[index] = terms.get(index, 0) + coefficient
        return LinearExpression(terms, self.constant + other.constant)

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self._expr(other)

    def __rsub__(self, other):
        return self._expr(other) - self

    def __mul__(self, value):
        return LinearExpression(
            {index: coefficient * value for index, coefficient in self.terms.items()},
            self.constant * value,
        )

    def __rmul__(self, value):
        return self.__mul__(value)

    def __eq__(self, other): # type: ignore
        return Constraint(self - other, 0, 0)

    def __le__(self, other):
        return Constraint(self - other, -inf, 0)

    def __ge__(self, other):
        return Constraint(self - other, 0, inf)

    def _expr(self, value):
        return value if isinstance(value, LinearExpression) else LinearExpression(constant=value)



@dataclass
class Constraint:
    expression: LinearExpression
    lower: int | float
    upper: int | float


class MilpModel:
    def __init__(self):
        self.variables: list[tuple[str, int | float, int | float, bool]] = []
        self.constraints: list[Constraint] = []

    def add_variable(self, name, low=0, high=None, integer=True) -> LinearExpression:
        index = len(self.variables)
        self.variables.append((name, low if low is not None else -inf,
                               high if high is not None else inf, integer))
        return LinearExpression({index: 1})

    def add_constraint(self, constraint: Constraint):
        self.constraints.append(constraint)


class MilpStatus(Enum):
    FEASIBLE = auto()
    INFEASIBLE = auto()
    UNKNOWN = auto()


def solve_milp(model: MilpModel, solver: Solver) -> MilpStatus:
    if not model.variables:
        return (
            MilpStatus.FEASIBLE
            if all(row.lower <= row.expression.constant <= row.upper
                   for row in model.constraints)
            else MilpStatus.INFEASIBLE
        )
    if isinstance(solver, ScipySolver):
        return _scipy_solve(model, solver)
    return _pulp_solve(model, solver)


def _scipy_solve(model: MilpModel, solver: ScipySolver) -> MilpStatus:
    rows, columns, data = [], [], []
    lower, upper = [], []
    for i, row in enumerate(model.constraints):
        for j, value in row.expression.terms.items():
            if value:
                rows.append(i)
                columns.append(j)
                data.append(value)
        lower.append(row.lower - row.expression.constant)
        upper.append(row.upper - row.expression.constant)
    matrix = coo_array(
        (np.asarray(data, dtype=float), (np.asarray(rows, dtype=np.int32),
                                         np.asarray(columns, dtype=np.int32))),
        shape=(len(model.constraints), len(model.variables)),
    ).tocsc()
    result = milp(
        np.zeros(len(model.variables)),
        integrality=np.array([v[3] for v in model.variables], dtype=int),
        bounds=Bounds([v[1] for v in model.variables], [v[2] for v in model.variables]),
        constraints=LinearConstraint(matrix, lower, upper),
        options=solver.options(),
    )
    if result.status == 2:
        return MilpStatus.INFEASIBLE
    if result.x is not None and _valid_result(model, result.x):
        return MilpStatus.FEASIBLE
    return MilpStatus.UNKNOWN


def _pulp_solve(model: MilpModel, solver: Solver) -> MilpStatus:
    try:
        import pulp as pl
        if not isinstance(solver, pl.LpSolver):
            raise TypeError("solver must be a ScipySolver or PuLP solver")
    except ImportError:
        raise ImportError("PuLP is required for non-Scipy solvers")

    problem = pl.LpProblem("IntegerEquation", pl.LpMinimize)
    variables = [
        problem.add_variable(name, lowBound=None if low == -inf else low,
                             upBound=None if high == inf else high,
                             cat="Integer" if integer else "Continuous")
        for name, low, high, integer in model.variables
    ]
    for row in model.constraints:
        expr = pl.lpSum(value * variables[index]
                        for index, value in row.expression.terms.items())
        low = row.lower - row.expression.constant
        high = row.upper - row.expression.constant
        if low == high:
            problem += expr == low
        else:
            if low != -inf:
                problem += expr >= low
            if high != inf:
                problem += expr <= high
    result = problem.solve(solver)
    if result.has_solution:
        values = [variable.varValue for variable in variables]
        used = {index for row in model.constraints
                for index, coefficient in row.expression.terms.items() if coefficient}
        for index, value in enumerate(values):
            if value is None and index not in used:
                _, low, high, integer = model.variables[index]
                candidate = max(low, min(0, high))
                if integer and candidate != -inf and candidate != inf:
                    candidate = ceil(candidate) if candidate == low else floor(candidate)
                values[index] = candidate
        if all(value is not None for value in values) and _valid_result(model, values):
            return MilpStatus.FEASIBLE
        return MilpStatus.UNKNOWN
    if result.status == pl.LpSolveStatus.Infeasible:
        return MilpStatus.INFEASIBLE
    return MilpStatus.UNKNOWN


def _valid_result(model: MilpModel, values) -> bool:
    if len(values) != len(model.variables):
        return False
    normalized = []
    for value, (_, lower, upper, integer) in zip(values, model.variables):
        if not np.isfinite(value):
            return False
        if integer:
            rounded = round(value)
            if abs(value - rounded) > 1e-6:
                return False
            value = rounded
        if value < lower - 1e-7 or value > upper + 1e-7:
            return False
        normalized.append(value)
    for row in model.constraints:
        value = row.expression.constant + sum(
            coefficient * normalized[index]
            for index, coefficient in row.expression.terms.items()
        )
        if value < row.lower - 1e-7 or value > row.upper + 1e-7:
            return False
    return True
