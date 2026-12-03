from .backend import ArrayLike
from .options import OptionType, get_options, ExactOptions, VariationalOptions
from .trainbase import TrainBase
from .utils import arrays_to_train, namespace_of_trains

from .exactaddition import ExactAddition
from .decompositionaddition import DecompositionAddition
from .variationaladdition import VariationalAddition


def add[T: ArrayLike](
    train1: T | TrainBase[T],
    train2: T | TrainBase[T],
    *trains: T | TrainBase[T]
) -> TrainBase[T]:
    xp = namespace_of_trains(train1, train2, *trains)
    opts = get_options(xp, OptionType.EINSUM)
    ops = [train1, train2, *trains]

    shapes = [op.shape if isinstance(op, TrainBase) else train1.shape for op in ops]
    if len(shapes) == 0:
        return sum(*ops)  # type: ignore
    shapes = [shapes[0]] * len(ops)
    nops = arrays_to_train(ops, shapes)

    if isinstance(opts, ExactOptions):
        return ExactAddition()(*nops)
    if opts.decomposition is None or opts.strategy is None:
        raise ValueError(
            "Decomposition and strategy must be provided for"
            "'decomposition' and 'variational' methods."
        )
    add = DecompositionAddition(opts.strategy, opts.decomposition)
    guess = add(*nops)
    if isinstance(opts, VariationalOptions):
        var_add = VariationalAddition(
            train1.shape, opts.decomposition, opts.strategy, opts.optimizer
        )
        guess = var_add(guess, train1, train2, *trains)
    return guess
