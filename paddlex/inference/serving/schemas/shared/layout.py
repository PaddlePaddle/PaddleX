# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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

from typing import Dict, Tuple, Union

from pydantic import AfterValidator, BeforeValidator, Field
from typing_extensions import Annotated, Literal, TypeAlias


def _validate_class_id(value):
    # JSON represents integer keys as strings. Do not let aliases such as
    # "03" and "3" silently overwrite each other during dict validation.
    if isinstance(value, str) and (
        not value.isascii()
        or not value.isdecimal()
        or (len(value) > 1 and value.startswith("0"))
    ):
        raise ValueError("Expected a non-negative class ID in decimal notation")
    if isinstance(value, bool):
        raise ValueError("Expected a non-negative integer class ID")
    return value


def _as_unclip_pair(value):
    # The box processors expect a width/height pair for each mapped class.
    return value if isinstance(value, tuple) else (value, value)


_ClassID: TypeAlias = Annotated[int, BeforeValidator(_validate_class_id), Field(ge=0)]
_Score: TypeAlias = Annotated[float, Field(strict=True, ge=0, le=1)]
_Ratio: TypeAlias = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
_ClassUnclipRatio: TypeAlias = Annotated[
    Union[_Ratio, Tuple[_Ratio, _Ratio]], AfterValidator(_as_unclip_pair)
]

LayoutThreshold: TypeAlias = Union[float, Dict[_ClassID, _Score]]
LayoutUnclipRatio: TypeAlias = Union[
    float, Tuple[float, float], Dict[_ClassID, _ClassUnclipRatio]
]
LayoutMergeBboxesMode: TypeAlias = Union[
    str, Dict[_ClassID, Literal["union", "large", "small"]]
]
