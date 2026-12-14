# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Restricted unpickling for annotation files that may be attacker-controlled.

Plain ``pickle.load`` executes arbitrary code while deserializing, so it must
never be pointed at a file that arrived over the network. ``RestrictedUnpickler``
only resolves the globals needed to rebuild plain containers and numpy arrays,
which covers the annotation format used by the 3D BEV detection pipeline.
"""

import io
import pickle
from typing import Any, BinaryIO, Union

__all__ = ["RestrictedUnpickler", "safe_pickle_load", "safe_pickle_loads"]

# Only constructors that cannot execute caller-supplied code. In particular
# no function, method, class or module object is resolvable.
_ALLOWED_GLOBALS = frozenset(
    {
        ("builtins", "bool"),
        ("builtins", "bytearray"),
        ("builtins", "bytes"),
        ("builtins", "complex"),
        ("builtins", "dict"),
        ("builtins", "float"),
        ("builtins", "frozenset"),
        ("builtins", "int"),
        ("builtins", "list"),
        ("builtins", "set"),
        ("builtins", "slice"),
        ("builtins", "str"),
        ("builtins", "tuple"),
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        # numpy stores arrays and scalars via these two helpers. They are
        # constructors, not general callables. Module paths differ between
        # numpy 1.x (`numpy.core`) and 2.x (`numpy._core`).
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
    }
)


class RestrictedUnpickler(pickle.Unpickler):
    """An unpickler that refuses to resolve any global outside the allowlist."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Refusing to unpickle disallowed global '{module}.{name}'. "
            "The annotation file is not in a supported safe format; "
            "re-export it as JSON or NPZ instead of pickle."
        )


def safe_pickle_load(file: Union[str, BinaryIO]) -> Any:
    """Load a pickle file, allowing only data globals.

    Args:
        file: Path to the file, or an already-open binary file object.

    Returns:
        The deserialized object.

    Raises:
        pickle.UnpicklingError: If the file references a disallowed global.
    """
    if isinstance(file, (str, bytes)):
        with open(file, "rb") as f:
            return RestrictedUnpickler(f).load()
    return RestrictedUnpickler(file).load()


def safe_pickle_loads(data: bytes) -> Any:
    """Load pickled bytes, allowing only data globals. See `safe_pickle_load`."""
    return RestrictedUnpickler(io.BytesIO(data)).load()
