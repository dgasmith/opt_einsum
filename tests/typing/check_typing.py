"""Exercise public annotations and runtime calls as an installed-package consumer."""

import sys
from decimal import Decimal
from importlib.metadata import distribution
from importlib.resources import files
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, assert_type
from unittest.mock import Mock

import numpy as np

import opt_einsum as oe
from opt_einsum.contract import ContractExpression, PathInfo
from opt_einsum.sharing import CacheType
from opt_einsum.typing import BackendType, PathType

# The runner copies this file outside the checkout and installs a wheel.
package = distribution("opt_einsum")
assert Path(oe.__file__).resolve() == Path(str(package.locate_file("opt_einsum/__init__.py"))).resolve()
assert package.files is not None and "opt_einsum/py.typed" in {str(path) for path in package.files}
assert files("opt_einsum").joinpath("py.typed").is_file()

a = np.arange(6).reshape(2, 3)
b = np.arange(12).reshape(3, 4)
expected = a @ b

result = oe.contract("ij,jk->ik", a, b, backend="numpy")
# Array backends are deliberately duck typed, so array results remain Any.
assert_type(result, Any)
np.testing.assert_array_equal(result, expected)

# An explicit custom module is part of the documented backend interface.
backend = ModuleType("consumer_backend")
custom_tensordot = Mock(wraps=np.tensordot)
custom_einsum = Mock(wraps=np.einsum)
backend.__dict__.update(tensordot=custom_tensordot, transpose=np.transpose, einsum=custom_einsum)
sys.modules[backend.__name__] = backend
backend_name: BackendType = backend.__name__
np.testing.assert_array_equal(oe.contract("ij,jk->ik", a, b, backend=backend_name), expected)
assert custom_tensordot.called or custom_einsum.called
np.testing.assert_array_equal(oe.contract(a, [0, 1], b, [1, 2], [0, 2], backend="numpy"), expected)

path, info = oe.contract_path("ij,jk->ik", a, b, optimize="greedy")
assert_type(path, PathType)
assert_type(info, PathInfo)
assert_type(info.largest_intermediate, Decimal)
assert_type(oe.contract_path(a, [0, 1], b, [1, 2], [0, 2]), tuple[PathType, PathInfo])
np.testing.assert_array_equal(oe.contract("ij,jk->ik", a, b, optimize=path), expected)

expression = oe.contract_expression("ij,jk->ik", (2, 3), (3, 4))
assert_type(expression, ContractExpression)
np.testing.assert_array_equal(expression(a, b, backend="numpy"), expected)

with oe.shared_intermediates() as cache:
    assert_type(cache, CacheType)
    np.testing.assert_array_equal(oe.contract("ij,jk->ik", a, b), expected)

assert_type(oe.get_symbol(0), str)
assert_type(oe.__version__, str)
assert_type(oe.BranchBound(), oe.BranchBound)
assert_type(oe.DynamicProgramming(), oe.DynamicProgramming)
assert_type(oe.RandomGreedy(), oe.RandomGreedy)

if TYPE_CHECKING:
    # warn_unused_ignores makes these fail if annotations disappear or weaken.
    oe.contract("ij,jk->ik", a, b, backend=123)  # type: ignore[call-overload]
    oe.contract_path("ij,jk->ik", a, b, use_blas="yes")  # type: ignore[call-overload]
    oe.contract_expression("ij,jk->ik", (2, 3), (3, 4), memory_limit="invalid")  # type: ignore[call-overload]
    oe.get_symbol("a")  # type: ignore[arg-type]
