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

import inspect
import os
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Union

from ....utils import logging
from ....utils.cache import CACHE_DIR
from ....utils.download import download
from ....utils.safe_pickle import safe_pickle_load
from .base_batch_sampler import BaseBatchSampler

# `filter` was added to `TarFile.extractall` in the security backports
# (3.8.17 / 3.9.17 / 3.10.12 / 3.11.4) and to 3.12+.
_TAR_FILTER_SUPPORTED = (
    "filter" in inspect.signature(tarfile.TarFile.extractall).parameters
)


class Det3DBatchSampler(BaseBatchSampler):

    def __init__(self, temp_dir) -> None:
        super().__init__()
        self.temp_dir = temp_dir

    # XXX: auto download for url
    def _download_from_url(self, in_path: str) -> str:
        file_name = Path(in_path).name
        save_path = Path(CACHE_DIR) / "predict_input" / file_name
        download(in_path, save_path, overwrite=True)
        return save_path.as_posix()

    @property
    def batch_size(self) -> int:
        """Gets the batch size."""
        return self._batch_size

    @batch_size.setter
    def batch_size(self, batch_size: int) -> None:
        """Sets the batch size.

        Args:
            batch_size (int): The batch size to set.
        """
        if batch_size != 1:
            logging.warning(
                "inference for 3D models only support batch_size equal to 1"
            )
        self._batch_size = batch_size

    def load_annotations(self, ann_file: str, data_root_dir: str) -> List[Dict]:
        """Load annotations from ann_file.

        Args:
            ann_file (str): Path of the annotation file.
            data_root_dir: (str): Path of the data root directory.

        Returns:
            list[dict]: List of annotations sorted by timestamps.
        """
        data = safe_pickle_load(ann_file)
        data_infos = list(sorted(data["infos"], key=lambda e: e["timestamp"]))
        # append root_dir to image and lidar filepaths
        for item in data_infos:
            # lidar data
            lidar_path = item["lidar_path"]
            new_lidar_path = os.path.join(data_root_dir, lidar_path)
            item["lidar_path"] = new_lidar_path
            # camera data
            cam_data = item["cams"]
            for cam_data_item_key in cam_data:
                cam_data_item = cam_data[cam_data_item_key]
                cam_data_item_path = cam_data_item["data_path"]
                new_cam_data_item_path = os.path.join(data_root_dir, cam_data_item_path)
                cam_data_item["data_path"] = new_cam_data_item_path
            # sweep data
            sweeps = item["sweeps"]
            for sweep_item in sweeps:
                sweep_item_path = sweep_item["data_path"]
                new_sweep_item_path = os.path.join(data_root_dir, sweep_item_path)
                sweep_item["data_path"] = new_sweep_item_path
        return data_infos

    def sample(self, inputs: Union[List[str], str]):
        if not isinstance(inputs, list):
            inputs = [inputs]

        sample_set = []
        for input in inputs:
            if isinstance(input, str):
                ann_path = (
                    self._download_from_url(input)
                    if input.startswith("http")
                    else input
                )
            else:
                logging.warning(
                    f"Not supported input data type! Only `str` is supported! So has been ignored: {input}."
                )
            # extract tar file to tempdir
            dataset_name = self.extract_tar(ann_path, self.temp_dir)
            data_root_dir = os.path.join(self.temp_dir, dataset_name)
            ann_pkl_path = os.path.join(data_root_dir, "nuscenes_infos_val.pkl")
            self.data_infos = self.load_annotations(ann_pkl_path, data_root_dir)
            sample_set.extend(self.data_infos)

        batch = []
        for sample in sample_set:
            batch.append(sample)
            if len(batch) == self.batch_size:
                yield batch
                batch = []

        if len(batch) > 0:
            yield batch

    def _rand_batch(self, data_size: int) -> List[Any]:
        raise NotImplementedError(
            "rand batch is not supported for 3D detection annotation data"
        )

    @staticmethod
    def _validate_member(member: tarfile.TarInfo, extract_root: str) -> str:
        """Reject archive members that could write outside `extract_root`.

        Returns:
            str: The top-level directory name of the member.
        """
        name = member.name
        if member.issym() or member.islnk():
            raise ValueError(f"Links are not allowed in the archive: {name}")
        if member.ischr() or member.isblk() or member.isfifo():
            raise ValueError(f"Device files are not allowed in the archive: {name}")

        # `parts` is empty for names that normalize away, e.g. "", "." and "./."
        parts = PurePosixPath(name).parts
        if not parts:
            raise ValueError("Archive member has an empty name.")
        if name.startswith("/") or PurePosixPath(name).is_absolute():
            raise ValueError(f"Absolute paths are not allowed in the archive: {name}")
        if ".." in parts:
            raise ValueError(f"Path traversal is not allowed in the archive: {name}")
        if "\\" in name or (len(parts[0]) == 2 and parts[0][1] == ":"):
            raise ValueError(f"Invalid path in the archive: {name}")

        dest = os.path.realpath(os.path.join(extract_root, *parts))
        if dest != extract_root and not dest.startswith(extract_root + os.sep):
            raise ValueError(f"Archive member escapes the extraction directory: {name}")

        return parts[0]

    def extract_tar(self, tar_path, extract_path="."):
        extract_root = os.path.realpath(extract_path)
        try:
            with tarfile.open(tar_path, "r") as tar:
                members = tar.getmembers()
                # Validate every member up front: once extraction starts, files
                # are already on disk and cannot be un-written by a late check.
                memdirs = {self._validate_member(m, extract_root) for m in members}
                # An explicit raise, not `assert`: `python -O` strips asserts,
                # which would let the archive through unchecked.
                if len(memdirs) != 1:
                    raise ValueError(
                        "Only one base directory is allowed for 3d bev dataset!"
                    )
                if _TAR_FILTER_SUPPORTED:
                    tar.extractall(members=members, path=extract_root, filter="data")
                else:
                    tar.extractall(members=members, path=extract_root)
                logging.info(f"file extract to {extract_root}")
            return list(memdirs)[0]
        except Exception as e:
            logging.error(f"error occurred while extracting tar file")
            raise e
