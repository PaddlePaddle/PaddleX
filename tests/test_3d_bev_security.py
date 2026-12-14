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

"""Regression tests for untrusted input handling in the 3D BEV detection pipeline.

`POST /bev-3d-object-detection` accepts a base64 tar archive, extracts it and
deserializes `nuscenes_infos_val.pkl` from it. Both the tar member names and the
pickle payload are fully attacker-controlled, so this covers:

  * deserialization of the uploaded annotation file
  * tar member names used as extraction paths
  * the ordering of validation vs. extraction
"""

import io
import os
import pickle
import tarfile

import pytest

from paddlex.utils.safe_pickle import safe_pickle_load, safe_pickle_loads


class _Exploit:
    """Pickles to a call that would write a file if it were ever unpickled."""

    def __init__(self, marker):
        self._marker = marker

    def __reduce__(self):
        return (eval, (f"open({self._marker!r}, 'w').write('pwned')",))


def _annotation_payload():
    import numpy as np

    return pickle.dumps(
        {
            "infos": [
                {
                    "timestamp": 1,
                    "lidar_path": "a.pcd",
                    "token": "t",
                    "gt_boxes": np.zeros((2, 7), dtype=np.float32),
                    "gt_names": np.array(["car", "ped"]),
                    "cams": {"CAM_FRONT": {"data_path": "x.jpg"}},
                    "sweeps": [{"data_path": "s.pcd"}],
                }
            ],
            "version": "v1.0",
        }
    )


def _build_tar(path, entries):
    """entries: (name, kind, payload) with kind in {"dir", "file", "sym"}."""
    with tarfile.open(path, "w") as tar:
        for name, kind, payload in entries:
            member = tarfile.TarInfo(name)
            if kind == "dir":
                member.type = tarfile.DIRTYPE
                member.mode = 0o755
                tar.addfile(member)
            elif kind == "sym":
                member.type = tarfile.SYMTYPE
                member.linkname = payload
                tar.addfile(member)
            else:
                member.size = len(payload)
                tar.addfile(member, io.BytesIO(payload))


# --------------------------------------------------------------------------
# Restricted unpickler
# --------------------------------------------------------------------------


def test_annotation_payload_still_loads():
    data = safe_pickle_loads(_annotation_payload())
    assert len(data["infos"]) == 1
    assert data["infos"][0]["gt_names"].tolist() == ["car", "ped"]


def test_exploit_payload_is_rejected(tmp_path):
    marker = str(tmp_path / "pwned.txt")
    with pytest.raises(pickle.UnpicklingError):
        safe_pickle_loads(pickle.dumps(_Exploit(marker)))
    assert not os.path.exists(marker)


def test_exploit_payload_from_file_is_rejected(tmp_path):
    marker = str(tmp_path / "pwned.txt")
    ann = tmp_path / "nuscenes_infos_val.pkl"
    ann.write_bytes(pickle.dumps(_Exploit(marker)))
    with pytest.raises(pickle.UnpicklingError):
        safe_pickle_load(ann.as_posix())
    assert not os.path.exists(marker)


@pytest.mark.parametrize(
    "module,name",
    [
        ("os", "system"),
        ("posix", "system"),
        ("nt", "system"),
        ("subprocess", "Popen"),
        ("builtins", "exec"),
        ("builtins", "eval"),
        ("builtins", "__import__"),
        ("builtins", "getattr"),
        ("builtins", "type"),
        ("functools", "partial"),
        ("copyreg", "_reconstructor"),
        ("operator", "attrgetter"),
    ],
)
def test_known_gadgets_are_rejected(module, name):
    # A bare GLOBAL opcode; it only needs to reach find_class to be caught.
    payload = b"c" + module.encode() + b"\n" + name.encode() + b"\n"
    with pytest.raises(pickle.UnpicklingError):
        safe_pickle_loads(payload)


# --------------------------------------------------------------------------
# Tar extraction of the uploaded dataset
# --------------------------------------------------------------------------


@pytest.fixture
def sampler():
    from paddlex.inference.common.batch_sampler.det_3d_batch_sampler import (
        Det3DBatchSampler,
    )

    return Det3DBatchSampler(temp_dir=None)


def test_legit_dataset_tar_extracts_and_loads(sampler, tmp_path):
    tar_path = tmp_path / "good.tar"
    _build_tar(
        tar_path,
        [
            ("evil", "dir", None),
            ("evil/nuscenes_infos_val.pkl", "file", _annotation_payload()),
        ],
    )
    dest = tmp_path / "out"
    dest.mkdir()

    name = sampler.extract_tar(str(tar_path), str(dest))
    infos = sampler.load_annotations(
        str(dest / name / "nuscenes_infos_val.pkl"), str(dest)
    )
    assert len(infos) == 1


@pytest.mark.parametrize(
    "member_name",
    [
        "../../escaped.txt",
        "../escaped.txt",
        "/absolute.txt",
        "evil/../../../escaped.txt",
    ],
)
def test_traversal_members_are_rejected_before_writing(sampler, tmp_path, member_name):
    tar_path = tmp_path / "trav.tar"
    _build_tar(tar_path, [("evil", "dir", None), (member_name, "file", b"x")])
    dest = tmp_path / "out"
    dest.mkdir()

    with pytest.raises(ValueError):
        sampler.extract_tar(str(tar_path), str(dest))
    # Nothing may be written anywhere outside (or inside) the destination.
    assert list(dest.iterdir()) == []
    assert not (tmp_path.parent / "escaped.txt").exists()


def test_symlink_member_is_rejected(sampler, tmp_path):
    tar_path = tmp_path / "sym.tar"
    _build_tar(tar_path, [("evil", "dir", None), ("evil/link", "sym", "/etc")])
    dest = tmp_path / "out"
    dest.mkdir()

    with pytest.raises(ValueError):
        sampler.extract_tar(str(tar_path), str(dest))
    assert list(dest.iterdir()) == []


def test_multiple_top_level_dirs_rejected_before_extracting(sampler, tmp_path):
    tar_path = tmp_path / "two.tar"
    _build_tar(
        tar_path, [("a", "dir", None), ("b", "dir", None), ("a/x", "file", b"x")]
    )
    dest = tmp_path / "out"
    dest.mkdir()

    with pytest.raises(ValueError):
        sampler.extract_tar(str(tar_path), str(dest))
    # The archive must not be partially extracted.
    assert list(dest.iterdir()) == []


def test_uploaded_exploit_pickle_does_not_execute(sampler, tmp_path):
    marker = str(tmp_path / "pwned.txt")
    tar_path = tmp_path / "evil.tar"
    _build_tar(
        tar_path,
        [
            ("evil", "dir", None),
            ("evil/nuscenes_infos_val.pkl", "file", pickle.dumps(_Exploit(marker))),
        ],
    )
    dest = tmp_path / "out"
    dest.mkdir()

    name = sampler.extract_tar(str(tar_path), str(dest))
    with pytest.raises(pickle.UnpicklingError):
        sampler.load_annotations(str(dest / name / "nuscenes_infos_val.pkl"), str(dest))
    assert not os.path.exists(marker)
