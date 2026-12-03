from types import NoneType
from copy import deepcopy
from typing import Sequence

from .trainshape import TrainShape
from .trainbase import TrainBase
from .einsumcontraction import EinsumContraction
from .contractor import ArrayContractor, OptimizeKind
from .utils import check_operand_shapes, get_shapes, namespace_of_trains, shape_map
from .contractorinput import ContractorInput

class FullContractor:
    optimizer: OptimizeKind
    _contr: EinsumContraction
    _inp: NoneType | ContractorInput = None
    _expr: NoneType | Sequence[ArrayContractor] = None

    def __init__(
        self, contr: EinsumContraction, optimizer: OptimizeKind = "greedy"
    ) -> None:
        if contr.equation.result != "":
            raise ValueError("FullContractor can only be used for full contractions.")

        self.optimizer = deepcopy(optimizer)
        self._contr = deepcopy(contr)

    def __call__(self, *ops: TrainBase, expr: bool = False) -> TrainBase:
        shapes = get_shapes(*ops)
        if expr or self._inp is None:
            self.calc_expressions(*shapes)
        else:
            self._inp.check_operands(*ops)
        return self._contract(*ops)

    def calc_expressions(self, *ops: TrainShape | TrainBase) -> None:
        check_operand_shapes(self._contr.operand_shapes, get_shapes(*ops))
        self._inp = ContractorInput(*ops)
        self._expr = self._expression(*ops)

    def _expression(self, *shapes: TrainShape | TrainBase) -> Sequence[ArrayContractor]:
        exprs = []
        for lcontr in self._contr:
            eq = f"{lcontr.result.left}," + ",".join(str(op) for op in lcontr.operands) + f"->{lcontr.result.right}"
            _, tns = lcontr.get_constants(*shapes)
            smap = shape_map(shapes, lcontr)
            tmp_shape = tuple(smap[char] for char in lcontr.result.left)
            expr = ArrayContractor(eq, tmp_shape, *tns, optimizer=self.optimizer)
            exprs.append(expr)
        return exprs

    def _contract(self, *ops: TrainBase) -> TrainBase:
        if self._expr is None or self._inp is None:
            raise RuntimeError("Expression or input cannot be None here.")
        xp = namespace_of_trains(*ops)
        for op in ops:
            op.normalize(0)
        tmp = xp.ones(1)
        for lcontr, expr in zip(self._contr, self._expr):
            tns = lcontr.get_data(*ops, idx_map=self._inp.idx_map)
            tmp = expr(tmp, *tns)
        tmp = xp.reshape(tmp, (1, 1, 1))
        return TrainBase(self._contr.result_shape, [tmp])
