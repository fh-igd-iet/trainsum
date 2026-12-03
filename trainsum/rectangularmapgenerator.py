from dataclasses import dataclass
from typing import Generator, Sequence
from copy import deepcopy

from trainsum.implicitmatrix import ImplicitMatrix

from .backend import ArrayLike
from .localrange import LocalRange
from .trainshape import TrainShape, change_dims
from .trainbase import TrainBase
from .einsumequation import EinsumEquation
from .einsumcontraction import EinsumContraction
from .operandstring import OperandString
from .localcontraction import LocalContraction
from .environment import Environment
from .contractor import ArrayContractor, OptimizeKind, DEFAULT_OPTIMIZER
from .sweepingstrategy import SweepingStrategy
from .utils import shape_map, get_shapes, namespace_of_trains, check_operand_shapes
from .contractorinput import ContractorInput
from .generatorcallabletype import GeneratorCallableType
from .contains import contains
from .middleenvironment import (
    DenseLocalMatrixCache,
    MiddleEnvironment,
    MiddlePlan,
)


@dataclass(frozen=True)
class _LocalExpressions[T: ArrayLike]:
    fixed_contraction: LocalContraction
    forward: ArrayContractor
    adjoint: ArrayContractor
    output_shape: tuple[int, ...]
    input_shape: tuple[int, ...]
    output_labels: str
    input_labels: str
    contracted_output_labels: str
    contracted_input_labels: str
    dense_middle: ArrayContractor | None
    middle_plan: MiddlePlan[T] | None
    diagonal: ArrayContractor | None = None
    contracted_diagonal_labels: str = ""


class RectangularMapGenerator[T: ArrayLike]:
    @property
    def result_shape(self) -> TrainShape:
        return self._ref_shape

    @property
    def target_shape(self) -> TrainShape:
        return self._target_shape

    optimizer: OptimizeKind
    _contr: EinsumContraction
    _inp: None | ContractorInput = None
    _ref_shape: TrainShape
    _target_shape: TrainShape
    _exprs: dict[
        tuple[LocalRange, LocalRange, GeneratorCallableType], _LocalExpressions[T]
    ]

    def __init__(
        self,
        contr: EinsumContraction,
        target: int,
        optimizer: OptimizeKind = DEFAULT_OPTIMIZER,
        middle_max_bytes: int = 64 * 1024 * 1024,
        dense_middle_max_bytes: int = 0,
    ) -> None:
        self.optimizer = deepcopy(optimizer)
        self._contr = self._get_contr(contr, target)
        self._env = Environment(self._contr)
        self._target = target
        self._ref_shape = self._contr.operand_shapes[0]
        self._target_shape = self._contr.operand_shapes[target]

        res = contains(self._contr.operation_shape, self._contr.operand_shapes[0])
        if not res.found:
            raise ValueError("Output shape is not contained in the operation shape")
        self._lcmap = res.core_idxs
        res = contains(self._contr.operation_shape, self._contr.operand_shapes[-1])
        if not res.found:
            raise ValueError("Input shape is not contained in the operation shape")
        self._rcmap = res.core_idxs
        self._exprs = {}
        self._middle_environment = MiddleEnvironment[T](middle_max_bytes, optimizer)
        self._dense_matrix_cache = DenseLocalMatrixCache[T](dense_middle_max_bytes)

    def __call__(
        self, *ops: TrainBase[T], expr: bool = False
    ) -> Generator[ImplicitMatrix[T], tuple[LocalRange, LocalRange, GeneratorCallableType]]:
        gen = self._gen(*ops, calc_expr=expr)
        next(gen)  # warm up
        return gen

    def calc_expressions(
        self, strategy: SweepingStrategy, *ops: TrainShape | TrainBase
    ) -> None:
        ops_ = list(ops)
        guess = ops_.pop(self._target)
        if isinstance(guess, TrainBase):
            guess = guess.shape
        ops_ = [guess, *ops_, guess]
        shapes = get_shapes(*ops_)
        check_operand_shapes(self._contr.operand_shapes, shapes)

        self._inp = ContractorInput(*ops_)
        self._exprs = {}
        for _, local_range in strategy(guess):
            for mode in (
                GeneratorCallableType.FULL,
                GeneratorCallableType.LEFT,
                GeneratorCallableType.RIGHT,
            ):
                self._expression(local_range, local_range, mode, *ops_)
        self._env.calc_expressions(*ops_)

    # ------------------------------------------------------------------------
    # Contraction generators

    def _gen(
        self, *ops: TrainBase[T], calc_expr: bool = False
    ) -> Generator[ImplicitMatrix[T], tuple[LocalRange, LocalRange, GeneratorCallableType]]:
        ops_ = list(ops)
        guess = ops_.pop(self._target+1)
        ops_ = [*ops_, guess]

        shapes = get_shapes(*ops_)
        if self._inp is None:
            self._inp = ContractorInput(*shapes)
        self._inp.check_operands(*ops_)
        xp = namespace_of_trains(*ops_)

        env_gen = self._env(*ops_)
        func = ImplicitMatrix[T]()
        try:
            while True:
                left_lrange, right_lrange, mtype = yield func
                if calc_expr or (left_lrange, right_lrange, mtype) not in self._exprs:
                    self._expression(left_lrange, right_lrange, mtype, *ops_)
                lrange = self._environment_range(left_lrange, right_lrange)
                env_data = env_gen.send(lrange)
                expression = self._exprs[left_lrange, right_lrange, mtype]
                fixed_tensors = expression.fixed_contraction.get_data(
                    *ops_, idx_map=self._inp.idx_map
                )
                middle_factors = (
                    expression.middle_plan.evaluate(ops_, self._inp.idx_map)
                    if expression.middle_plan is not None
                    else ()
                )
                fixed_tensors = (
                    middle_factors if expression.middle_plan is not None else fixed_tensors
                )
                dense_matrix = self._build_dense_matrix(
                    expression,
                    env_data.left,
                    env_data.right,
                    fixed_tensors,
                    ops_[-1].dtype,
                    mtype,
                )
                self._bind_actions(
                    func,
                    expression,
                    env_data.left,
                    env_data.right,
                    fixed_tensors,
                    dense_matrix,
                    xp,
                    mtype,
                )
        finally:
            env_gen.close()

    def _build_dense_matrix(
        self,
        expression: _LocalExpressions[T],
        left: T,
        right: T,
        fixed_tensors: Sequence[T],
        dtype: object,
        mtype: GeneratorCallableType,
    ) -> T | None:
        if expression.dense_middle is None or mtype != GeneratorCallableType.FULL:
            return None
        return self._dense_matrix_cache.prepare(
            lambda: expression.dense_middle(left, *fixed_tensors, right),
            expression.output_shape,
            expression.input_shape,
            dtype,
        )

    @staticmethod
    def _bind_actions(
        matrix: ImplicitMatrix[T],
        expression: _LocalExpressions[T],
        left: T,
        right: T,
        fixed_tensors: Sequence[T],
        dense_matrix: T | None,
        xp,
        mtype: GeneratorCallableType,
    ) -> None:
        if dense_matrix is not None:
            matrix.forward = lambda x, operator=dense_matrix: xp.reshape(
                xp.matmul(operator, xp.reshape(x, (-1,))),
                expression.output_shape,
            )
            matrix.adjoint = lambda x, operator=dense_matrix: xp.reshape(
                xp.matmul(
                    xp.permute_dims(xp.conj(operator), (1, 0)),
                    xp.reshape(x, (-1,)),
                ),
                expression.input_shape,
            )
        elif mtype == GeneratorCallableType.FULL:
            matrix.forward = lambda x: RectangularMapGenerator._restore_unit_axes(
                expression.forward(left, *fixed_tensors, x, right),
                expression.output_labels,
                expression.contracted_output_labels,
                xp,
            )
            matrix.adjoint = lambda x: RectangularMapGenerator._restore_unit_axes(
                expression.adjoint(left, *fixed_tensors, x, right),
                expression.input_labels,
                expression.contracted_input_labels,
                xp,
            )
        elif mtype == GeneratorCallableType.LEFT:
            matrix.forward = lambda x: RectangularMapGenerator._restore_unit_axes(
                expression.forward(left, *fixed_tensors, x),
                expression.output_labels,
                expression.contracted_output_labels,
                xp,
            )
            matrix.adjoint = lambda x: RectangularMapGenerator._restore_unit_axes(
                expression.adjoint(left, *fixed_tensors, x),
                expression.input_labels,
                expression.contracted_input_labels,
                xp,
            )
        else:
            matrix.forward = lambda x: RectangularMapGenerator._restore_unit_axes(
                expression.forward(*fixed_tensors, x, right),
                expression.output_labels,
                expression.contracted_output_labels,
                xp,
            )
            matrix.adjoint = lambda x: RectangularMapGenerator._restore_unit_axes(
                expression.adjoint(*fixed_tensors, x, right),
                expression.input_labels,
                expression.contracted_input_labels,
                xp,
            )
        if mtype == GeneratorCallableType.FULL and expression.diagonal is not None:
            matrix.diagonal = lambda: RectangularMapGenerator._restore_diagonal(
                expression.diagonal(left, *fixed_tensors, right),
                expression.output_labels,
                expression.contracted_diagonal_labels,
                expression.output_shape,
                xp,
            )
        else:
            matrix.diagonal = None

    @staticmethod
    def _restore_unit_axes(
        array: T, full_labels: str, contracted_labels: str, xp
    ) -> T:
        if full_labels == contracted_labels:
            return array
        axis_sizes = iter(array.shape)
        target_shape = tuple(
            next(axis_sizes) if label in contracted_labels else 1
            for label in full_labels
        )
        return xp.reshape(array, target_shape)

    @staticmethod
    def _restore_diagonal(
        array: T, full_labels: str, contracted_labels: str,
        output_shape: tuple[int, ...], xp,
    ) -> T:
        restored = RectangularMapGenerator._restore_unit_axes(
            array, full_labels, contracted_labels, xp
        )
        shape = tuple(
            actual if label in contracted_labels else expected
            for label, actual, expected in zip(full_labels, restored.shape, output_shape)
        )
        return xp.broadcast_to(restored, shape)

    def _environment_range(
        self, output_range: LocalRange, input_range: LocalRange
    ) -> LocalRange:
        output = self._transform_output_range(output_range)
        input_ = self._transform_input_range(input_range)
        return LocalRange(
            begin=min(output.begin, input_.begin),
            end=max(output.end, input_.end),
        )

    # ------------------------------------------------------------------------
    # Expression builders

    def _expression(
        self,
        left_lrange: LocalRange,
        right_lrange: LocalRange,
        mtype: GeneratorCallableType,
        *ops: TrainShape | TrainBase,
    ) -> None:
        shapes = get_shapes(*ops)
        left_trange = self._transform_output_range(left_lrange)
        right_trange = self._transform_input_range(right_lrange)
        trange = LocalRange(
            begin=min(left_trange.begin, right_trange.begin),
            end=max(left_trange.end, right_trange.end),
        )

        left = self._contr[trange.begin].result.left
        right = self._contr[trange.end - 1].result.right

        output_cores = []
        input_cores = []
        res_str = OperandString()
        inp_str = OperandString()
        tcontr = LocalContraction()
        for lcontr in self._contr[trange.begin : trange.end]:
            zipped = zip(lcontr.train_idxs, lcontr.core_idxs, lcontr.operands)
            for train_idx, core_idx, op_str in zipped:
                if train_idx == 0 and left_lrange.begin <= core_idx < left_lrange.end:
                    output_cores.append(op_str)
                    res_str.middle += op_str.middle
                elif (
                    train_idx == len(self._contr.operand_shapes) - 1
                    and right_lrange.begin <= core_idx < right_lrange.end
                ):
                    input_cores.append(op_str)
                    inp_str.middle += op_str.middle
                else:
                    tcontr.add_operand(train_idx, core_idx, op_str)

        if not output_cores or not input_cores:
            raise ValueError(
                "The selected output and input ranges must each cover at least one core"
            )
        res_str.left = output_cores[0].left
        res_str.right = output_cores[-1].right
        inp_str.left = input_cores[0].left
        inp_str.right = input_cores[-1].right

        smap = shape_map(shapes, *self._contr[trange.begin : trange.end])
        left_shape = [smap[char] for char in left]
        right_shape = [smap[char] for char in right]
        inp_shape = [smap[char] for char in str(inp_str)]
        _, tns = tcontr.get_constants(*shapes)
        excluded = {
            (0, core_idx)
            for core_idx in range(left_lrange.begin, left_lrange.end)
        } | {
            (len(self._contr.operand_shapes) - 1, core_idx)
            for core_idx in range(right_lrange.begin, right_lrange.end)
        }
        middle_plan = None
        if mtype == GeneratorCallableType.FULL:
            dtype = getattr(ops[-1], "dtype", None)
            itemsize = getattr(dtype, "itemsize", 8)
            middle_plan = self._middle_environment.plan(
                self._contr[trange.begin : trange.end],
                shapes,
                excluded,
                itemsize,
            )
        middle_ops = (
            [(factor.output_labels, factor.output_shape) for factor in middle_plan.factors]
            if middle_plan is not None
            else list(zip((str(op) for op in tcontr.operands), tns))
        )

        if mtype == GeneratorCallableType.FULL:
            forward_ops = [
                *((((str(left), left_shape),) if str(left) else ())),
                *middle_ops,
                (str(inp_str), inp_shape),
                *((((str(right), right_shape),) if str(right) else ())),
            ]
            forward_eq = ",".join(op for op, _ in forward_ops) + f"->{res_str}"
            forward_tns = [shape for _, shape in forward_ops]
            res_shape = [smap[char] for char in str(res_str)]
            adjoint_ops = [
                *((((str(left), left_shape),) if str(left) else ())),
                *middle_ops,
                (str(res_str), res_shape),
                *((((str(right), right_shape),) if str(right) else ())),
            ]
            adjoint_eq = ",".join(op for op, _ in adjoint_ops) + f"->{inp_str}"
            adjoint_tns = [shape for _, shape in adjoint_ops]
        elif mtype == GeneratorCallableType.LEFT:
            res_str.left = left[0]
            res_str.right = right[1:]
            forward_ops = [
                *((((str(left), left_shape),) if str(left) else ())),
                *zip((str(op) for op in tcontr.operands), tns),
                (str(inp_str), inp_shape),
            ]
            forward_eq = ",".join(op for op, _ in forward_ops) + f"->{res_str}"
            forward_tns = [shape for _, shape in forward_ops]
            res_shape = [smap[char] for char in str(res_str)]
            adjoint_ops = [
                *((((str(left), left_shape),) if str(left) else ())),
                *zip((str(op) for op in tcontr.operands), tns),
                (str(res_str), res_shape),
            ]
            adjoint_eq = ",".join(op for op, _ in adjoint_ops) + f"->{inp_str}"
            adjoint_tns = [shape for _, shape in adjoint_ops]
        else:  # mtype == GeneratorCallableType.RIGHT
            res_str.left = left[1:]
            res_str.right = right[0]
            forward_ops = [
                *zip((str(op) for op in tcontr.operands), tns),
                (str(inp_str), inp_shape),
                *((((str(right), right_shape),) if str(right) else ())),
            ]
            forward_eq = ",".join(op for op, _ in forward_ops) + f"->{res_str}"
            forward_tns = [shape for _, shape in forward_ops]
            res_shape = [smap[char] for char in str(res_str)]
            adjoint_ops = [
                *zip((str(op) for op in tcontr.operands), tns),
                (str(res_str), res_shape),
                *((((str(right), right_shape),) if str(right) else ())),
            ]
            adjoint_eq = ",".join(op for op, _ in adjoint_ops) + f"->{inp_str}"
            adjoint_tns = [shape for _, shape in adjoint_ops]

        diagonal_expr = None
        diagonal_labels = ""
        if mtype == GeneratorCallableType.FULL:
            input_pos = len(forward_ops) - (2 if str(right) else 1)
            diagonal_ops = [
                op for i, op in enumerate(forward_ops) if i != input_pos
            ]
            diagonal_eq = self._diagonal_equation(
                diagonal_ops, str(res_str), str(inp_str), smap
            )
            if diagonal_eq is not None:
                diagonal_labels = diagonal_eq.split("->")[1]
                diagonal_expr = ArrayContractor(
                    diagonal_eq,
                    *(shape for _, shape in diagonal_ops),
                    optimizer=self.optimizer,
                )

        # tcontr.set_result(res_str)
        forward_shape = tuple(smap[char] for char in str(res_str))
        adjoint_shape = tuple(smap[char] for char in str(inp_str))
        output_labels = str(res_str)
        input_labels = str(inp_str)
        forward_eq = self._drop_unit_outputs(forward_eq, smap)
        adjoint_eq = self._drop_unit_outputs(adjoint_eq, smap)
        contracted_output_labels = forward_eq.split("->")[1]
        contracted_input_labels = adjoint_eq.split("->")[1]
        forward_expr = ArrayContractor(forward_eq, *forward_tns, optimizer=self.optimizer)
        adjoint_expr = ArrayContractor(
            adjoint_eq, *adjoint_tns, optimizer=self.optimizer
        )
        middle_expr = None
        forward_operands, _ = forward_eq.split("->")
        forward_operand_strs = forward_operands.split(",")
        input_idx = next(
            (i for i, operand in enumerate(forward_operand_strs) if operand == str(inp_str)),
            None,
        )
        matrix_output = str(res_str) + str(inp_str)
        if (
            self._dense_matrix_cache.max_bytes > 0
            and input_idx is not None
            and not (set(str(res_str)) & set(str(inp_str)))
        ):
            matrix_operands = [
                operand for i, operand in enumerate(forward_tns) if i != input_idx
            ]
            matrix_eq = (
                ",".join(
                    operand
                    for i, operand in enumerate(forward_operand_strs)
                    if i != input_idx
                )
                + f"->{matrix_output}"
            )
            matrix_shape_map = {
                char: smap[char] for char in matrix_output
            }
            matrix_eq = self._drop_unit_outputs(matrix_eq, matrix_shape_map)
            middle_expr = ArrayContractor(
                matrix_eq, *matrix_operands, optimizer=self.optimizer
            )
        self._exprs[left_lrange, right_lrange, mtype] = _LocalExpressions(
            tcontr,
            forward_expr,
            adjoint_expr,
            forward_shape,
            adjoint_shape,
            output_labels,
            input_labels,
            contracted_output_labels,
            contracted_input_labels,
            middle_expr,
            middle_plan,
            diagonal_expr,
            diagonal_labels,
        )

    @classmethod
    def _diagonal_equation(
        cls,
        operator_ops: Sequence[tuple[str, Sequence[int]]],
        output_labels: str,
        input_labels: str,
        shape_map_: dict[str, int],
    ) -> str | None:
        """
        Equation for the diagonal of the local operator, or ``None`` if the
        operator is not square. ``operator_ops`` are the forward operands
        without the input; each input label is renamed to the output label on
        the same axis.
        """
        if len(output_labels) != len(input_labels) or any(
            shape_map_[out] != shape_map_[inp]
            for out, inp in zip(output_labels, input_labels)
        ):
            return None
        renames = {
            inp: out for out, inp in zip(output_labels, input_labels) if out != inp
        }
        if set(renames) & set(output_labels) or set(renames.values()) & set(input_labels):
            return None
        table = str.maketrans(renames)
        operands = [op.translate(table) for op, _ in operator_ops]
        present = set("".join(operands))
        shared = {
            out for out, inp in zip(output_labels, input_labels) if out == inp
        }
        missing = [label for label in output_labels if label not in present]
        if any(shape_map_[label] != 1 and label not in shared for label in missing):
            return None
        output = "".join(label for label in output_labels if label in present)
        return ",".join(operands) + f"->{output}"

    @staticmethod
    def _drop_unit_outputs(
        equation: str, shape_map_: dict[str, int]
    ) -> str:
        operands, output = equation.split("->")
        present = set(operands.replace(",", ""))
        missing = [char for char in output if char not in present]
        if any(shape_map_[char] != 1 for char in missing):
            raise ValueError(
                "A local output bond is disconnected from the contraction "
                "environment and is not a singleton"
            )
        reduced = "".join(char for char in output if char in present)
        return f"{operands}->{reduced}"

    def _transform_output_range(self, lrange: LocalRange) -> LocalRange:
        return LocalRange(
            begin=self._lcmap[lrange.begin],
            end=self._lcmap[lrange.end - 1] + 1,
        )

    def _transform_input_range(self, lrange: LocalRange) -> LocalRange:
        return LocalRange(
            begin=self._rcmap[lrange.begin],
            end=self._rcmap[lrange.end - 1] + 1,
        )

    def _get_contr(self, contr: EinsumContraction, target: int) -> EinsumContraction:
        ops = [*contr.operand_shapes]
        ref = ops.pop(target)
        ops = [contr.result_shape, *ops, ref]
        op_strs = [str(op) for op in contr.equation.operands]
        ref_op_str = op_strs.pop(target)
        eq = ",".join([contr.equation.result, *op_strs, ref_op_str]) + "->"
        eq = EinsumEquation(eq, *ops)

        if set(contr.equation.result) & set(ref_op_str):
            dim_map = {}
            for in_shape, out_shape in zip(ops, eq.shapes):
                for in_dim, out_dim in zip(in_shape.dims, out_shape.dims):
                    dim_map[in_dim] = out_dim
            op_shape_dims = [
                dim_map[dim] for dim in contr.operation_shape.dims
            ]
            op_shape = change_dims(contr.operation_shape, op_shape_dims)
        else:
            tmp_eq = (
                ",".join([contr.equation.result, *op_strs, ref_op_str])
                + f"->{contr.equation.result}{ref_op_str}"
            )
            tmp_eq = EinsumEquation(tmp_eq, *ops)
            tmp_contr = EinsumContraction(tmp_eq)

            dim_map = {}
            for tmp_shape, shape in zip(tmp_eq.shapes, eq.shapes):
                for tmp_dim, dim in zip(tmp_shape.dims, shape.dims):
                    dim_map[tmp_dim] = dim
            op_shape_dims = [
                dim_map[dim] for dim in tmp_contr.operation_shape.dims
            ]
            op_shape = change_dims(tmp_contr.operation_shape, op_shape_dims)
        return EinsumContraction(eq, op_shape=op_shape)

    # def _get_ops(self, *ops: TrainShape)
