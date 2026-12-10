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


import asyncio
import gc
import time
import weakref
from typing import Dict

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("aiohttp")

from paddlex.inference.serving.basic_serving import _app as app


class _Tag:
    """Trivial object that supports weak references."""


class _Boom(RuntimeError):
    pass


class _Payload:
    """Stands in for a request input (for example the pages of a PDF)."""

    def __init__(self):
        self.marker = _Tag()


class _Pipeline:
    def __init__(self, mode):
        self._mode = mode

    def predict(self, payload):
        if self._mode == "raise":
            raise _Boom("boom")
            yield  # pragma: no cover
        if self._mode == "error_item":
            yield {"error": "boom"}
            return
        yield {"page": _Tag()}


async def _send(wrapper, mode):
    """Run one request, drop everything the caller owns, return weakrefs."""
    payload = _Payload()
    refs: Dict[str, "weakref.ReferenceType"] = {"input": weakref.ref(payload.marker)}
    if mode == "success":
        output = await wrapper.infer(payload)
        refs["output"] = weakref.ref(output[0]["page"])
        assert len(output) == 1
        del output
    else:
        expected = _Boom if mode == "raise" else app.fastapi.HTTPException
        try:
            await wrapper.infer(payload)
        except expected as exc:
            refs["exception"] = weakref.ref(exc)
        else:
            pytest.fail(f"{mode}: the request was expected to fail")
    del payload
    return refs


def _names_alive(refs):
    # `ref()` results are temporaries, so this never keeps the objects alive.
    return {name for name, ref in refs.items() if ref() is not None}


def _wait_until_released(refs, timeout=5.0):
    deadline = time.monotonic() + timeout
    alive = _names_alive(refs)
    while alive and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.01)
        alive = _names_alive(refs)
    return {name: name in alive for name in refs}


@pytest.mark.parametrize("mode", ["success", "raise", "error_item"])
@pytest.mark.parametrize("serialize", [True, False])
def test_worker_releases_finished_request(monkeypatch, mode, serialize):
    monkeypatch.setattr(app, "SERVING_SERIAL_PIPELINE_CALLS", serialize)

    async def main():
        wrapper = app.PipelineWrapper(_Pipeline(mode))
        try:
            refs = await _send(wrapper, mode)
            # Let the loop deliver the result and park the worker on the queue.
            await asyncio.sleep(0.05)
            return _wait_until_released(refs)
        finally:
            await wrapper.close()

    still_alive = asyncio.run(main())
    assert still_alive == {name: False for name in still_alive}
