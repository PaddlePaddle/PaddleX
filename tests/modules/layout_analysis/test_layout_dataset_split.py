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

import json

from paddlex.modules.base import build_dataset_checker
from paddlex.modules.layout_analysis.dataset_checker.dataset_src.check_dataset import (
    validate_read_order,
)
from paddlex.utils.config import AttrDict


def test_layout_split_preserves_instance_masks_and_read_order(tmp_path):
    """PaddleTest checks PP-DocBlockLayout. Exercise the V3 split separately."""
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    files = [annotations / f"instance_{subset}.json" for subset in ("train", "val")]
    mask = [[0, 0, 4, 0, 4, 4, 0, 4]]
    for index, path in enumerate(files):
        path.write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": f"{index}.png"}],
                    "categories": [{"id": 1, "name": "text"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "segmentation": mask,
                            "read_order": 0,
                        }
                    ],
                }
            )
        )
    config = AttrDict(
        Global=AttrDict(model="PP-DocLayoutV3", output=str(tmp_path)),
        CheckDataset=AttrDict(split=AttrDict(train_percent=50, val_percent=50)),
    )
    checker = build_dataset_checker(config)
    assert checker.get_dataset_type() == "COCOInstSegDataset"
    checker.split_dataset(str(tmp_path))

    seen = set()
    for path in files:
        split = json.loads(path.read_text())
        (image,) = split["images"]
        (annotation,) = split["annotations"]
        seen.add(image["file_name"])
        assert annotation["image_id"] == image["id"]
        assert annotation["segmentation"] == mask
        assert validate_read_order(split["annotations"], image["id"])
    assert seen == {"0.png", "1.png"}
