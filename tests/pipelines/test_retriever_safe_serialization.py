# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from paddlex.inference.pipelines.components.retriever import base as retriever_base


class _DummyRetriever(retriever_base.BaseRetriever):
    def __init__(self):
        self.model_name = "dummy"
        self.embedding = object()

    def generate_vector_database(self):
        pass

    def similarity_retrieval(self):
        pass


def test_decode_vector_store_rejects_pickle_payload():
    executed = []

    class _Exploit:
        def __reduce__(self):
            return (executed.append, ("pwned",))

    malicious = _DummyRetriever.VECTOR_STORE_PREFIX + base64.b64encode(
        pickle.dumps(_Exploit())
    ).decode("ascii")
    retriever = _DummyRetriever()

    with pytest.raises(ValueError, match="Invalid or unsupported vectorstore payload"):
        retriever.decode_vector_store_from_bytes(malicious)
    assert executed == []


def test_encode_decode_vector_store_roundtrip_without_pickle():
    class _FakeDoc:
        def __init__(self, page_content, metadata=None):
            self.page_content = page_content
            self.metadata = metadata or {}

    class _FakeDocstore:
        def __init__(self, d):
            self._dict = d

    class _FakeFAISS:
        def __init__(self, embedding_function, index, docstore, index_to_docstore_id):
            self.embedding_function = embedding_function
            self.index = index
            self.docstore = docstore
            self.index_to_docstore_id = index_to_docstore_id

    fake_faiss_mod = SimpleNamespace(
        serialize_index=lambda idx: np.frombuffer(idx, dtype=np.uint8),
        deserialize_index=lambda arr: bytes(arr),
    )
    fake_vectorstores = SimpleNamespace(FAISS=_FakeFAISS)

    retriever = _DummyRetriever()
    orig = _FakeFAISS(
        embedding_function=retriever.embedding,
        index=b"fake-faiss-index-bytes",
        docstore=_FakeDocstore({"id0": _FakeDoc("hello world", {"page": 1})}),
        index_to_docstore_id={0: "id0"},
    )

    with (
        patch.dict(sys.modules, {"faiss": fake_faiss_mod}),
        patch.object(retriever_base, "Document", _FakeDoc, create=True),
        patch.object(retriever_base, "InMemoryDocstore", _FakeDocstore, create=True),
        patch.object(retriever_base, "vectorstores", fake_vectorstores, create=True),
    ):
        encoded = retriever.encode_vector_store_to_bytes(orig)
        assert encoded.startswith(_DummyRetriever.VECTOR_STORE_PREFIX)

        restored = retriever.decode_vector_store_from_bytes(encoded)
        assert restored.index == b"fake-faiss-index-bytes"
        assert restored.index_to_docstore_id == {0: "id0"}
        assert restored.docstore._dict["id0"].page_content == "hello world"
        assert restored.docstore._dict["id0"].metadata == {"page": 1}


def test_decode_vector_store_empty_and_invalid_prefix():
    retriever = _DummyRetriever()
    assert (
        retriever.decode_vector_store_from_bytes(_DummyRetriever.VECTOR_STORE_PREFIX)
        is None
    )
    with pytest.raises(ValueError, match="not for PaddleX"):
        retriever.decode_vector_store_from_bytes("invalid-prefix")
