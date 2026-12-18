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
import threading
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
        if self._mode == "partial_raise":
            page = _Tag()
            self.partial_ref = weakref.ref(page)
            yield {"page": page}
            raise _Boom("boom")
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
        expected = (
            _Boom if mode in ("raise", "partial_raise") else app.fastapi.HTTPException
        )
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


@pytest.mark.parametrize("mode", ["raise", "error_item", "partial_raise"])
@pytest.mark.parametrize("serialize", [True, False])
def test_failure_releases_request_without_cyclic_gc(monkeypatch, mode, serialize):
    monkeypatch.setattr(app, "SERVING_SERIAL_PIPELINE_CALLS", serialize)
    print(f"production module: {app.__file__}")

    async def main():
        wrapper = app.PipelineWrapper(_Pipeline(mode))
        try:
            refs = await _send(wrapper, mode)
            if mode == "partial_raise":
                refs["partial_output"] = wrapper.pipeline.partial_ref
            for _ in range(100):
                await asyncio.sleep(0.01)
                if not _names_alive(refs):
                    break
            return _names_alive(refs)
        finally:
            await wrapper.close()

    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        alive = asyncio.run(main())
        assert not alive, f"retained before cyclic GC: {alive}"
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()


@pytest.mark.parametrize("serialize", [True, False])
def test_direct_call_releases_failure_without_cyclic_gc(monkeypatch, serialize):
    monkeypatch.setattr(app, "SERVING_SERIAL_PIPELINE_CALLS", serialize)

    def fail(payload):
        raise _Boom("direct failure")

    async def send(wrapper):
        payload = _Payload()
        ref = weakref.ref(payload.marker)
        try:
            await wrapper.call(fail, payload)
        except _Boom:
            pass
        else:
            pytest.fail("direct call did not fail")
        return ref

    async def main():
        wrapper = app.PipelineWrapper(_Pipeline("success"))
        try:
            ref = await send(wrapper)
            for _ in range(100):
                await asyncio.sleep(0.01)
                if ref() is None:
                    break
            return ref() is not None
        finally:
            await wrapper.close()

    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        assert not asyncio.run(main())
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()


@pytest.mark.parametrize("serialize", [True, False])
def test_call_result_and_exception_traceback(monkeypatch, serialize):
    monkeypatch.setattr(app, "SERVING_SERIAL_PIPELINE_CALLS", serialize)

    def fail():
        raise _Boom("direct call")

    async def main():
        wrapper = app.PipelineWrapper(_Pipeline("success"))
        try:
            assert await wrapper.call(lambda x, *, y: x + y, 2, y=3) == 5
            try:
                await wrapper.call(fail)
            except _Boom as exc:
                assert str(exc) == "direct call"
                frames = []
                tb = exc.__traceback__
                while tb:
                    frames.append(tb.tb_frame.f_code.co_name)
                    tb = tb.tb_next
                assert "call" in frames
                assert "fail" in frames
            else:
                pytest.fail("direct call did not propagate the exception")
        finally:
            await wrapper.close()

    asyncio.run(main())


@pytest.mark.parametrize("serialize", [True, False])
def test_cancelled_call_does_not_stop_following_call(monkeypatch, serialize):
    monkeypatch.setattr(app, "SERVING_SERIAL_PIPELINE_CALLS", serialize)
    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def blocking():
        started.set()
        try:
            assert release.wait(5)
            return 1
        finally:
            completed.set()

    async def main():
        wrapper = app.PipelineWrapper(_Pipeline("success"))
        task = asyncio.create_task(wrapper.call(blocking))
        try:
            for _ in range(500):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert started.is_set(), "worker never started"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            for _ in range(500):
                if completed.is_set():
                    break
                await asyncio.sleep(0.01)
            assert completed.is_set(), "worker never completed"
            assert await wrapper.call(lambda: 2) == 2
        finally:
            release.set()
            await wrapper.close()

    asyncio.run(main())
