from typing import Sequence, overload, Generator
from itertools import product

from .backend import ArrayLike, ArrayNamespace
from .digit import Digit
from .dimension import Dimension
from .trainshape import trainshape, TrainShape
from .trainbase import TrainBase
from .full import full
from .integerequation import IntegerEquation

@overload
def binary_train[T: ArrayLike](
        xp: ArrayNamespace[T],
        shape: TrainShape,
        eqs: Sequence[IntegerEquation],
        check_linear_dependencies: bool = False,
        /) -> TrainBase[T]: ...
@overload
def binary_train[T: ArrayLike](
        xp: ArrayNamespace[T],
        dim: Dimension,
        eqs: Sequence[IntegerEquation],
        check_linear_dependencies: bool = False,
        /) -> TrainBase[T]: ...
@overload
def binary_train[T: ArrayLike](
        xp: ArrayNamespace[T],
        dims: tuple[Dimension, ...],
        eqs: Sequence[IntegerEquation],
        check_linear_dependencies: bool = False,
        /) -> TrainBase[T]: ...
def binary_train[T: ArrayLike](
        xp: ArrayNamespace[T],
        dims: Dimension | tuple[Dimension, ...] | TrainShape,
        eqs: Sequence[IntegerEquation],
        check_linear_dependencies: bool = False,
        ) -> TrainBase[T]:

    if isinstance(dims, Dimension):
        dims = (dims,)

    if not any(eq.has_solution() for eq in eqs):
        shape = trainshape(*dims) if not isinstance(dims, TrainShape) else dims
        return full(xp, shape, 0.0)
    
    if isinstance(dims, TrainShape):
        shape = dims
        dims = tuple(shape.dims)
        eqs = list(eqs)
        cores = []
        for dgts in shape.digits[:-1]:
            idxs = get_bases(dims, dgts)
            core, eqs = factor_eqs(xp, eqs, idxs,
                                   check_linear_dependencies)
            factorized_digits = [
                dim[digit_idx]
                for dim, digit_idxs in zip(dims, idxs)
                for digit_idx in digit_idxs
            ]
            permutation = [factorized_digits.index(digit) + 1 for digit in dgts]
            if permutation != list(range(1, len(permutation) + 1)):
                core = xp.permute_dims(
                    core,
                    (0, *permutation, len(core.shape) - 1),
                )
            cores.append(core)
        cores.append(vector(xp, eqs, shape.digits[-1]))

    else:
        eqs = list(eqs)
        cores = []
        digits = []
        dim_pos = [0 for _ in dims]
        while any(dim_pos[i] < len(dims[i])-1 for i in range(len(dims))):
            min_eqs = int(10**10)
            tmp = None
            for idxs in iter_positions(dims, dim_pos):
                tmp_core, tmp_eqs = factor_eqs(xp, eqs, idxs,
                                               check_linear_dependencies)
                if len(tmp_eqs) < min_eqs and len(tmp_eqs) > 0:
                    min_eqs = len(tmp_eqs)
                    tmp = (tmp_core, tmp_eqs, idxs)
            if tmp is None:
                raise RuntimeError("Failed to factor equations")

            cores.append(tmp[0])
            eqs = tmp[1]

            dgts = []
            for i in range(len(dim_pos)):
                if len(tmp[2][i]) != 0:
                    dgts.append(dims[i][dim_pos[i]])
                    dim_pos[i] += 1
            digits.append(dgts)

        dgts = []
        for i in range(len(dim_pos)):
            if dim_pos[i] < len(dims[i]):
                dgts.append(dims[i][dim_pos[i]])
                dim_pos[i] += 1
        digits.append(dgts)
        cores.append(vector(xp, eqs, dgts))

        shape = trainshape(*dims, digits=digits)

    if cores[0].shape[0] != 1:
        tmp = xp.ones(cores[0].shape[0])
        cores[0] = xp.tensordot(cores[0], tmp, axes=([0], [0]))[xp.newaxis, ...]

    train = TrainBase(shape, cores)
    return train

def factor_eqs[T: ArrayLike, S: IntegerEquation](
    xp: ArrayNamespace[T],
    eqs: Sequence[S],
    idxs: Sequence[Sequence[int]],
    check_linear_dependencies: bool = False,
) -> tuple[T, Sequence[S]]:
    if len(eqs) == 0:
        raise ValueError("No matrices provided")

    dims = eqs[0].dims
    if any(dims != m.dims for m in eqs):
        raise ValueError("All matrices must have the same shape")

    shape = get_shape(dims, idxs)
    if check_linear_dependencies:
        return _factor_eqs_pivoted(xp, eqs, idxs, shape)

    eq_dict, neqs, coeffs = {}, [], []
    for eq in eqs:
        cpos, ceqs = eq.factorize(*idxs) # current
        coeffs.append([])
        for eq, pos in zip(ceqs, cpos):
            idx = eq_dict.setdefault(eq, len(neqs))
            if idx == len(neqs):
                neqs.append(eq)
            coeffs[-1].append((pos, idx, 1.0))

    core = xp.zeros((len(eqs), *shape, len(eq_dict)))
    for i, eq_coeffs in enumerate(coeffs):
        for pos, idx, val in eq_coeffs:
            core[i, *pos, idx] += val

    return core, neqs


def _factor_eqs_pivoted[T: ArrayLike, S: IntegerEquation](
    xp: ArrayNamespace[T],
    eqs: Sequence[S],
    idxs: Sequence[Sequence[int]],
    shape: Sequence[int],
) -> tuple[T, Sequence[S]]:
    candidates: list[S] = []
    candidate_indices: dict[S, int] = {}
    occurrences: list[list[tuple[Sequence[int], int]]] = [
        [] for _ in eqs
    ]

    for row, equation in enumerate(eqs):
        positions, factored = equation.factorize(*idxs)
        for candidate, position in zip(factored, positions):
            candidate_index = candidate_indices.setdefault(candidate, len(candidates))
            if candidate_index == len(candidates):
                candidates.append(candidate)
            occurrences[row].append((position, candidate_index))

    count = len(candidates)
    gram = [[0.0] * count for _ in range(count)]
    for i, left in enumerate(candidates):
        for j in range(i, count):
            value = float(left.inner(candidates[j]))
            gram[i][j] = value
            gram[j][i] = value

    pivots, cholesky = _pivoted_cholesky(gram)
    pivot_positions = {candidate_index: i for i, candidate_index in enumerate(pivots)}
    basis = [candidates[i] for i in pivots]
    coefficients: list[list[float]] = []
    rank = len(pivots)

    for candidate_index in range(count):
        if candidate_index in pivot_positions:
            values = [0.0] * rank
            values[pivot_positions[candidate_index]] = 1.0
            coefficients.append(values)
            continue

        cross = [gram[pivot][candidate_index] for pivot in pivots]
        lower = [[cholesky[pivot][j] for j in range(rank)] for pivot in pivots]
        forward = [0.0] * rank
        for i in range(rank):
            value = cross[i] - sum(lower[i][j] * forward[j] for j in range(i))
            forward[i] = value / lower[i][i]

        values = [0.0] * rank
        for i in range(rank - 1, -1, -1):
            value = forward[i] - sum(
                lower[j][i] * values[j] for j in range(i + 1, rank)
            )
            values[i] = value / lower[i][i]
        coefficients.append(values)

    core = xp.zeros((len(eqs), *shape, rank))
    for row, equation_occurrences in enumerate(occurrences):
        for position, candidate_index in equation_occurrences:
            for basis_index, value in enumerate(coefficients[candidate_index]):
                if abs(value) > 1e-10:
                    core[row, *position, basis_index] += value
    return core, basis


def _pivoted_cholesky(gram: Sequence[Sequence[float]]) -> tuple[list[int], list[list[float]]]:
    size = len(gram)
    if size == 0:
        return [], []

    residuals = [gram[i][i] for i in range(size)]
    threshold = 1e-10 * max(1.0, max(residuals))
    factor = [[0.0] * size for _ in range(size)]
    selected = [False] * size
    pivots = []

    while True:
        pivot = max(
            (i for i in range(size) if not selected[i]),
            key=lambda i: residuals[i],
            default=None,
        )
        if pivot is None or residuals[pivot] <= threshold:
            break

        column = len(pivots)
        diagonal = residuals[pivot] ** 0.5
        pivots.append(pivot)
        selected[pivot] = True
        factor[pivot][column] = diagonal

        for i in range(size):
            if selected[i]:
                continue
            value = gram[i][pivot] - sum(
                factor[i][j] * factor[pivot][j] for j in range(column)
            )
            value /= diagonal
            factor[i][column] = value
            residuals[i] = max(0.0, residuals[i] - value * value)

    return pivots, factor


def vector[T: ArrayLike, S: IntegerEquation](
    xp: ArrayNamespace[T], eqs: Sequence[S], digits: Sequence[Digit]
) -> T:
    shape = tuple(digit.base for digit in digits)
    core = xp.zeros((len(eqs), *shape, 1))
    dimensions = eqs[0].dims
    dimension_indices = {dimension.idf: i for i, dimension in enumerate(dimensions)}

    for i, eq in enumerate(eqs):
        if eq.dims != dimensions:
            raise ValueError("All matrices must have the same shape")

        free_digits = [
            digit
            for dimension, evaluated in zip(eq.dims, eq.evaluated)
            for digit, value in zip(dimension, evaluated)
            if value is None
        ]
        free_core_digits = [
            digit
            for digit in digits
            if eq.evaluated[dimension_indices[digit.idf]][digit.idx] is None
        ]
        permutation = [free_digits.index(digit) for digit in free_core_digits]
        tensor = eq.to_tensor(xp)
        if permutation != list(range(len(permutation))):
            tensor = xp.permute_dims(tensor, permutation)

        axis = 0
        for digit in digits:
            dim_idx = dimension_indices[digit.idf]
            value = eq.evaluated[dim_idx][digit.idx]
            if value is None:
                axis += 1
                continue
            tensor = xp.expand_dims(tensor, axis=axis)
            mask_shape = [1] * len(tensor.shape)
            mask_shape[axis] = digit.base
            mask = xp.reshape(xp.arange(digit.base) == value, mask_shape)
            tensor = tensor * mask
            axis += 1

        core[i, ..., 0] = tensor
    return core

def get_bases(dims: Sequence[Dimension], digits: Sequence[Digit]) -> Sequence[Sequence[int]]:
    idxs = [[] for _ in range(len(dims))]
    dmap = {dim.idf: i for i, dim in enumerate(dims)}
    for digit in digits:
        didx = dmap[digit.idf]
        idxs[didx].append(dims[didx].index(digit))
    return idxs

def get_shape(dims: Sequence[Dimension], idxs: Sequence[Sequence[int]]) -> Sequence[int]:
    facs = []
    for dim, idx in zip(dims, idxs):
        if len(idx) != 0:
            facs.extend(dim[i].base for i in idx)
    return facs

def iter_positions(dims: Sequence[Dimension], dim_pos: Sequence[int]) -> Generator[tuple[tuple[int,...], ...]]:
    tmp = []
    for dim, idx in zip(dims, dim_pos):
        if idx < len(dim):
            tmp.append(((idx,), tuple()))
        else:
            tmp.append((tuple(),))
    for idxs in product(*tmp):
        if all(len(idx) == 0 for idx in idxs):
            continue
        yield idxs
