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

import numpy as np
import pytest

from paddlex.inference.pipelines.components.faisser import FaissIndexer, IndexData


@pytest.mark.parametrize(
    "metric,accepted,rejected", [("IP", 0.5, 0.25), ("hamming", 4, 5)]
)
def test_search_filters_low_confidence_and_missing_neighbors(
    monkeypatch, metric, accepted, rejected
):
    """The PaddleTest catalog has no PP-ShiTuV2 retrieval case."""

    class Index:
        def search(self, features, topk):
            assert len(features) == 2 and topk == 2
            return np.array([[accepted, rejected], [rejected, rejected]]), np.array(
                [[7, -1], [7, -1]]
            )

    monkeypatch.setattr(
        IndexData, "load", lambda index: (index, {7: "label"}, metric, "Flat")
    )
    search = FaissIndexer(Index())
    assert search([[1], [2]], score_thres=0.5, hamming_radius=4, topk=2) == [
        {"score": [accepted], "label": ["label"]},
        {"score": None, "label": None},
    ]
