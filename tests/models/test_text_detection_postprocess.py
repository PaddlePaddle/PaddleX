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


from unittest.mock import patch

import numpy as np
import pytest

from paddlex.inference.models.text_detection.processors import DBPostProcess


@pytest.mark.parametrize("box_type", ["quad", "poly"])
def test_max_candidates_per_call(box_type):
    postprocess = DBPostProcess(box_type=box_type, max_candidates=1)
    pred = np.zeros((1, 1, 32, 64), dtype=np.float32)
    pred[0, 0, 8:24, 4:20] = 1
    pred[0, 0, 8:24, 40:56] = 1
    shapes = [(32, 64, 1, 1)]

    with patch(
        "paddlex.inference.models.text_detection.processors.logging.warning"
    ) as warn:
        boxes, scores = postprocess([pred], shapes, max_candidates=2)
        assert len(boxes[0]) == len(scores[0]) == 2
        warn.assert_not_called()

        boxes, scores = postprocess([pred], shapes)
        assert len(boxes[0]) == len(scores[0]) == 1
        warn.assert_called_once()
        assert "max_candidates=1" in warn.call_args.args[0]
