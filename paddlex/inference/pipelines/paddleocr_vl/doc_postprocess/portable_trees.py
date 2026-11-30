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

"""Safe, pickle-free loading and evaluation for pre-exported tree classifiers.

Evaluates ``ExtraTreesClassifier``, ``HistGradientBoostingClassifier``, and
``LGBMClassifier`` bundles exported as ``.safetensors`` + ``.json`` pairs using
pure NumPy on CPU so runtime inference does not depend on ``pickle``/``joblib``
or pinned ``scikit-learn``/``lightgbm`` versions.
"""

import json
import math
import pathlib

import numpy as np

_KZERO = float(np.float32(1e-35))
FORMAT_VERSION = 1


def _sigmoid_list(values, scale=1.0):
    out = []
    exp = math.exp
    for r in values:
        try:
            out.append(1.0 / (1.0 + exp(-scale * r)))
        except OverflowError:
            out.append(0.0)
    return np.asarray(out, dtype=np.float64)


def _softmax_rows(raw):
    out = []
    exp = math.exp
    for row in raw:
        wmax = row[0]
        for v in row[1:]:
            if v > wmax:
                wmax = v
        exps = [exp(v - wmax) for v in row]
        wsum = 0.0
        for v in exps:
            wsum += v
        out.append([v / wsum for v in exps])
    return np.asarray(out, dtype=np.float64).reshape(len(raw), len(raw[0]))


class _PortableBoosterAdapter:
    """Minimal ``.booster_.predict(x, num_threads=1)`` adapter for LightGBM callers."""

    def __init__(self, classifier):
        self._classifier = classifier

    def predict(self, x, **kwargs):
        del kwargs
        return self._classifier._lgbm_predict(x)


class PortableTreeClassifier:
    """Pickle-free tree ensemble classifier with pure-NumPy CPU evaluation."""

    def __init__(self, meta, tensors):
        self.kind = meta["kind"]
        self.classes_ = np.asarray(meta["classes"])
        if self.kind in ("extra", "hgb"):
            self.outputs = int(meta["outputs"])
            self.roots = tensors["roots"]
            self.left = tensors["left"]
            self.right = tensors["right"]
            self.feature = tensors["feature"]
            self.threshold = tensors["threshold"]
            self.missing_left = tensors["missing_left"]
            self.leaf_values = tensors["leaf_values"]
            self.base = tensors["base"]
            self.trees = len(self.roots)
            self._init_sklearn()
        else:
            self.k = int(meta["k"])
            self.n_features = int(meta["n_features"])
            self.sigmoid = float(meta["sigmoid"])
            self.nleaf = tensors["nleaf"]
            self.base = tensors["base"]
            self.leafoff = tensors["leafoff"]
            self.feature = tensors["feature"]
            self.threshold = tensors["threshold"]
            self.decision_type = tensors["decision_type"]
            self.left = tensors["left"]
            self.right = tensors["right"]
            self.leaf_values = tensors["leaf_values"]
            self.trees = len(self.base)
            self.booster_ = _PortableBoosterAdapter(self)
            self._init_lgbm()

    def _init_sklearn(self):
        self._missing_left_bool = self.missing_left != 0
        self._base_plus_const = self.base.astype(np.float64, copy=True)
        if self.trees == 0:
            self._active_roots = np.empty(0, dtype=np.int32)
            return
        root_is_leaf = self.feature[self.roots] < 0
        if np.any(root_is_leaf):
            self._base_plus_const += self.leaf_values[self.roots[root_is_leaf]].sum(
                axis=0
            )
        self._active_roots = self.roots[~root_is_leaf].astype(np.int32, copy=False)

    def _init_lgbm(self):
        self._const_bias = np.zeros(self.k, dtype=np.float64)
        if self.trees == 0:
            self._active_roots = np.empty(0, dtype=np.int32)
            self._class_slices = ()
            return

        single = self.nleaf <= 1
        if np.any(single):
            t_single = np.flatnonzero(single)
            np.add.at(
                self._const_bias,
                t_single % self.k,
                self.leaf_values[self.leafoff[t_single]],
            )

        active_t = np.flatnonzero(~single)
        if active_t.size == 0:
            self._active_roots = np.empty(0, dtype=np.int32)
            self._class_slices = ()
            return

        counts = np.maximum(self.nleaf - 1, 0)
        node_base = np.repeat(self.base, counts)
        node_leafoff = np.repeat(self.leafoff, counts)
        self._g_left = np.where(
            self.left >= 0, node_base + self.left, ~(node_leafoff + (~self.left))
        ).astype(np.int32, copy=False)
        self._g_right = np.where(
            self.right >= 0, node_base + self.right, ~(node_leafoff + (~self.right))
        ).astype(np.int32, copy=False)

        dt = self.decision_type
        mt = (dt >> 2) & 3
        self._default_left = (dt & 2) != 0
        self._mt_is_zero = mt == 1
        self._mt_is_nan = mt == 2
        self._has_mt_zero = bool(np.any(self._mt_is_zero))

        roots_parts = []
        slices = []
        offset = 0
        cls_mod = active_t % self.k
        for c in range(self.k):
            cls_trees = active_t[cls_mod == c]
            if cls_trees.size:
                roots_parts.append(self.base[cls_trees])
                end = offset + int(cls_trees.size)
                slices.append((c, offset, end))
                offset = end
        self._active_roots = np.concatenate(roots_parts).astype(np.int32, copy=False)
        self._class_slices = tuple(slices)

    def _predict_sklearn(self, x):
        if self.kind == "extra":
            x_arr = np.asarray(x, dtype=np.float32).astype(np.float64, copy=False)
        else:
            x_arr = np.asarray(x, dtype=np.float64)
        n = x_arr.shape[0]
        if n == 0:
            return np.empty((0, len(self.classes_)), dtype=np.float64)

        t_act = len(self._active_roots)
        if t_act == 0:
            acc = np.broadcast_to(self._base_plus_const, (n, self.outputs)).astype(
                np.float64, copy=True
            )
        else:
            acc = np.empty((n, self.outputs), dtype=np.float64)
            feature = self.feature
            left = self.left
            right = self.right
            threshold = self.threshold
            missing_left_bool = self._missing_left_bool
            leaf_values = self.leaf_values
            active_roots = self._active_roots
            const_base = self._base_plus_const
            chunk = max(1, 65536 // t_act)

            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                sub_x = x_arr[s:e]
                m = e - s
                has_nan = bool(np.isnan(sub_x).any())
                row_idx = np.repeat(np.arange(m, dtype=np.int32), t_act)
                cur_nodes = np.tile(active_roots, m)
                pos = np.arange(m * t_act, dtype=np.int32)
                leaf_out = np.empty(m * t_act, dtype=np.int32)

                while cur_nodes.size:
                    vals = sub_x[row_idx, feature[cur_nodes]]
                    if has_nan:
                        go_left = np.where(
                            np.isnan(vals),
                            missing_left_bool[cur_nodes],
                            vals <= threshold[cur_nodes],
                        )
                    else:
                        go_left = vals <= threshold[cur_nodes]
                    nxt = np.where(go_left, left[cur_nodes], right[cur_nodes])
                    is_leaf = feature[nxt] < 0
                    if np.any(is_leaf):
                        leaf_out[pos[is_leaf]] = nxt[is_leaf]
                        keep = ~is_leaf
                        if not np.any(keep):
                            break
                        cur_nodes = nxt[keep]
                        row_idx = row_idx[keep]
                        pos = pos[keep]
                    else:
                        cur_nodes = nxt

                acc[s:e] = const_base + leaf_values[leaf_out].reshape(
                    m, t_act, self.outputs
                ).sum(axis=1)

        if self.kind == "extra":
            return acc / self.trees
        if self.outputs == 1:
            p = _sigmoid_list(acc[:, 0].tolist(), scale=1.0)
            return np.column_stack([1.0 - p, p])
        return _softmax_rows(acc.tolist())

    def _lgbm_raw(self, x):
        x_arr = np.asarray(x, dtype=np.float64)
        n = x_arr.shape[0]
        if n == 0:
            return np.empty((0, self.k), dtype=np.float64)
        raw = np.broadcast_to(self._const_bias, (n, self.k)).astype(
            np.float64, copy=True
        )
        t_act = len(self._active_roots)
        if t_act == 0:
            return raw

        x_arr = np.where(np.abs(x_arr) <= _KZERO, 0.0, x_arr)
        feature = self.feature
        threshold = self.threshold
        g_left = self._g_left
        g_right = self._g_right
        default_left = self._default_left
        mt_is_zero = self._mt_is_zero
        mt_is_nan = self._mt_is_nan
        has_mt_zero = self._has_mt_zero
        leaf_values = self.leaf_values
        active_roots = self._active_roots
        chunk = max(1, 65536 // t_act)

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            sub_x = x_arr[s:e]
            m = e - s
            has_nan = bool(np.isnan(sub_x).any())
            row_idx = np.repeat(np.arange(m, dtype=np.int32), t_act)
            cur_nodes = np.tile(active_roots, m)
            pos = np.arange(m * t_act, dtype=np.int32)
            leaf_out = np.empty(m * t_act, dtype=np.int32)

            while cur_nodes.size:
                vals = sub_x[row_idx, feature[cur_nodes]]
                if has_nan:
                    mt_z = mt_is_zero[cur_nodes]
                    mt_n = mt_is_nan[cur_nodes]
                    isnan = np.isnan(vals)
                    vals_clean = np.where(isnan & (~mt_n), 0.0, vals)
                    use_default = (mt_z & (vals_clean == 0.0)) | (mt_n & isnan)
                    go_left = np.where(
                        use_default,
                        default_left[cur_nodes],
                        vals_clean <= threshold[cur_nodes],
                    )
                elif has_mt_zero:
                    use_default = mt_is_zero[cur_nodes] & (vals == 0.0)
                    go_left = np.where(
                        use_default,
                        default_left[cur_nodes],
                        vals <= threshold[cur_nodes],
                    )
                else:
                    go_left = vals <= threshold[cur_nodes]

                nxt = np.where(go_left, g_left[cur_nodes], g_right[cur_nodes])
                done = nxt < 0
                if np.any(done):
                    leaf_out[pos[done]] = ~nxt[done]
                    keep = ~done
                    if not np.any(keep):
                        break
                    cur_nodes = nxt[keep]
                    row_idx = row_idx[keep]
                    pos = pos[keep]
                else:
                    cur_nodes = nxt

            vals_2d = leaf_values[leaf_out].reshape(m, t_act)
            for c, cs, ce in self._class_slices:
                raw[s:e, c] += vals_2d[:, cs:ce].sum(axis=1)
        return raw

    def _lgbm_predict(self, x):
        raw = self._lgbm_raw(x)
        if len(raw) == 0:
            if self.kind == "lgbm_binary":
                return np.empty((0,), dtype=np.float64)
            return np.empty((0, self.k), dtype=np.float64)
        if self.kind == "lgbm_binary":
            return _sigmoid_list(raw[:, 0].tolist(), scale=self.sigmoid)
        return _softmax_rows(raw.tolist())

    def predict_proba(self, x):
        if self.kind in ("extra", "hgb"):
            return self._predict_sklearn(x)
        pred = self._lgbm_predict(x)
        if self.kind == "lgbm_binary":
            if len(pred) == 0:
                return np.empty((0, 2), dtype=np.float64)
            return np.column_stack([1.0 - pred, pred])
        return pred


def load_portable_package(safetensors_path):
    """Load a portable ``.safetensors`` + ``.json`` model package without pickle."""
    from safetensors.numpy import load_file

    sf_path = pathlib.Path(safetensors_path)
    if sf_path.suffix != ".safetensors":
        raise ValueError(f"Expected a .safetensors model file: {sf_path}")
    js_path = sf_path.with_suffix(".json")
    if not js_path.is_file():
        raise FileNotFoundError(f"Missing portable model metadata: {js_path}")
    meta_doc = json.loads(js_path.read_text(encoding="utf-8"))
    all_tensors = load_file(str(sf_path))

    package = dict(meta_doc.get("extras", {}))
    for key, m_meta in meta_doc.get("models", {}).items():
        prefix = f"{key}."
        m_tensors = {
            tkey[len(prefix) :]: tval
            for tkey, tval in all_tensors.items()
            if tkey.startswith(prefix)
        }
        package[key] = PortableTreeClassifier(m_meta, m_tensors)
    return package
