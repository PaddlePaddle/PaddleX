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
"""Verify ruled, sparsely populated tables before amending their first recognition result."""
from dataclasses import dataclass
from itertools import groupby
import math
import logging
import re
import unicodedata
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Plan:
    before: int
    after: int
    count: int
    columns: int
    lo: int
    hi: int
    original_height: int
    resumed: tuple = ()
    band_top: int = 0
    band_bottom: int = 0
    anchor_bottom: int = 0


def _centres(projection, threshold, gap=3):
    hits = np.flatnonzero(projection > threshold)
    return [
        int(np.average(c, weights=projection[c]))
        for c in np.split(hits, np.flatnonzero(np.diff(hits) > gap) + 1)
        if len(c)
    ]


def _physical_edges(hor):
    """Vote for a physical ruling across multiple x slices, including partial header rules."""
    h, w = hor.shape
    votes = []
    for i, x in enumerate(np.linspace(0.035 * w, 0.965 * w, 28).astype(int)):
        proj = np.mean(hor[:, x - 12 : x + 13] != 0, axis=1)
        votes.extend((y, i) for y in _centres(proj, 0.60, 3))
    groups = []
    radius = max(7, min(22, int(h * 0.017)))
    for y, i in sorted(votes):
        if not groups or y - groups[-1][0][0] > radius:
            groups.append([])
        groups[-1].append((y, i))
    # The bowed outer border may straddle two y clusters. Join only a single
    # continuous stroke witnessed across the width, with no second vote in any lane.
    if len(groups) >= 2:
        for left, right in ((0, 1), (-2, -1)):
            combined = sorted(groups[left] + groups[right], key=lambda p: p[1])
            lanes = [i for _, i in combined]
            if (
                len(lanes) >= 25
                and len(set(lanes)) == len(lanes)
                and max(np.diff(lanes), default=0) == 1
                and max(
                    (abs(v - u) for (u, _), (v, _) in zip(combined, combined[1:])),
                    default=0,
                )
                <= 3
                and (
                    max(y for y, _ in combined) < 0.04 * h
                    or min(y for y, _ in combined) > 0.96 * h
                )
            ):
                groups[left] = combined
                del groups[right]
    edges = []
    for g in groups:
        xs = {i for _, i in g}
        if len(xs) >= 8:
            edges.append(int(np.median([y for y, _ in g])))
    return edges


def _work_view(img):
    h, w = img.shape[:2]
    width = min(1600, w)
    height = round(h * width / w)
    if (
        min(w, h) < 400
        or width < 640
        or height < 260
        or height > 2400
        or width / w < 0.25
    ):
        return None
    thumb = Image.fromarray(img).resize((width, height), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.asarray(thumb), cv2.COLOR_BGR2RGB)


def _mask(gray, threshold):
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, threshold
    )


def _rule_masks(bw, kx, ky):
    return (
        cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, kx), np.uint8)),
        cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((ky, 1), np.uint8)),
    )


def _blank_candidates(gray):
    h, w = gray.shape
    bw = _mask(gray, 12)
    hor, vert = _rule_masks(bw, max(30, w // 22), 19)
    fine = bw & ~cv2.dilate(hor | vert, np.ones((3, 3), np.uint8))
    bounds = sorted(
        {0, h, *_centres((hor > 0).sum(1), 0.12 * w, max(3, int(0.006 * h)))}
    )
    bounds = [y for i, y in enumerate(bounds) if i == 0 or y - bounds[i - 1] >= 5]
    bands = []
    for a, b in zip(bounds, bounds[1:]):
        m = max(3, int((b - a) * 0.2))
        if b - a <= 2 * m:
            continue
        st = cv2.connectedComponentsWithStats(fine[a + m : b - m, 4:-4])[2][1:]
        count = sum(
            1
            for _, _, cw, ch, area in st
            if 2 <= cw <= 50
            and 4 <= ch <= 55
            and 9 <= area <= 1300
            and 0.17 < cw / ch < 5
        )
        bands.append((a, b, count))
    runs = [list(g) for empty, g in groupby(bands, key=lambda r: r[2] == 0) if empty]
    interior = [
        r
        for r in runs
        if len(r) >= 3
        and any(k[2] and k[1] <= r[0][0] for k in bands)
        and any(k[2] and k[0] >= r[-1][1] for k in bands)
    ]
    if len(interior) != 1 or len(interior[0]) < 4:
        return None
    rs = interior[0]
    if not all(t[1] == u[0] for t, u in zip(rs, rs[1:])):
        return None
    return rs, hor, vert


def _grid_evidence(hor, vert, rs, expected_columns=None):
    h, w = hor.shape
    edges = _physical_edges(hor)
    if len(edges) < len(rs) + 3:
        return None
    # A row may slope a few pixels. Match all candidate boundaries, in order,
    # to independent rulings and require a divider in every cell of the band.
    source = [r[0] for r in rs] + [rs[-1][1]]
    near = [min(range(len(edges)), key=lambda i: abs(edges[i] - y)) for y in source]
    if near != list(range(near[0], near[0] + len(near))) or any(
        abs(edges[i] - y) > max(10, 0.012 * h) for i, y in zip(near, source)
    ):
        return None
    pref, suff = near[0], len(edges) - 1 - near[-1]
    if pref < 1 or suff < 1:
        return None
    if edges[0] > 0.065 * h or edges[-1] < 0.935 * h:
        return None
    prev = None
    tracks = []
    for a, b, _ in rs:
        y = (a + b) // 2
        points = _centres(np.mean(vert[y - 7 : y + 8] != 0, axis=0), 0.44, 5)
        inner = [v for v in points if 0.018 * w < v < 0.982 * w]
        if expected_columns and len(inner) >= expected_columns:
            # A slanted outer rule can sit inside the page margin. Discount only
            # an edge which coincides with the actual endpoints of both rulings.
            for side, idx in ((0, 0), (-1, -1)):
                if len(inner) < expected_columns:
                    break
                x = inner[idx]
                if min(x, w - 1 - x) > 0.04 * w:
                    continue
                ends = []
                for yline in (a, b):
                    xs = np.flatnonzero(hor[max(0, yline - 7) : yline + 8].any(axis=0))
                    if len(xs):
                        ends.append(int(xs[side]))
                if len(ends) == 2 and max(abs(e - x) for e in ends) < max(
                    12, 0.011 * w
                ):
                    inner.pop(idx)
        if expected_columns and len(inner) + 1 != expected_columns:
            return None
        if not 2 <= len(inner) <= 48:
            return None
        xx = [0, *inner, w - 1]
        if min(np.diff(xx)) < 0.014 * w:
            return None
        if prev is not None and (
            len(xx) != len(prev)
            or max(abs(t - u) for t, u in zip(xx, prev)) > 0.021 * w
        ):
            return None
        for yline in (a, b):
            radius = max(5, min(20, round(0.32 * (b - a))))
            for l, r in zip(xx, xx[1:]):
                mid = (l + r) // 2
                half = max(4, min(32, int(0.20 * (r - l))))
                sub = hor[
                    max(0, yline - radius) : min(h, yline + radius + 1),
                    mid - half : mid + half + 1,
                ]
                if not sub.size or (sub > 0).mean(axis=1).max() < 0.62:
                    return None
        prev = xx
        tracks.append(inner)
    return pref, suff, len(prev) - 1, edges, tracks


def _has_extra_ink(rgb, gray, lo, hi):
    # Inspect the complete splice, not just the centres of the nominal cells.
    # Both luminance and colour must be consistent with empty, ruled paper.
    w = gray.shape[1]
    weak = _mask(gray, 8)
    hh, vv = _rule_masks(weak, max(36, w // 30), 29)
    remainder = weak & ~cv2.dilate(hh | vv, np.ones((5, 5), np.uint8))
    stats = cv2.connectedComponentsWithStats(remainder[lo:hi, 3:-3])[2][1:]
    if any(
        (a >= 16 and ch >= 4 and cw >= 2) or (a >= 38 and max(ch, cw) >= 7)
        for _, _, cw, ch, a in stats
    ):
        return True
    # The weak-paper mask tolerates small specks but its dilation can also
    # swallow digits attached to a rule. Use a narrower grid mask independently.
    strong = _mask(gray, 15)
    sh, sv = _rule_masks(strong, max(36, w // 30), 29)
    attached = strong & ~cv2.dilate(sh | sv, np.ones((3, 3), np.uint8))
    children = cv2.connectedComponentsWithStats(attached[lo:hi, 3:-3])[2][1:]
    if any(a >= 8 and cw >= 3 and ch >= 4 for _, _, cw, ch, a in children):
        return True
    lab = cv2.cvtColor(rgb[lo:hi], cv2.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)
    diff = np.max(np.abs(lab - cv2.blur(lab, (31, 31))), axis=2)
    colour = (diff > 13).astype(np.uint8)
    return any(
        a >= 8 for _, _, _, _, a in cv2.connectedComponentsWithStats(colour)[2][1:]
    )


def _faint_ink_on_flat_paper(image, top, bottom):
    gray = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2GRAY)
    if not gray.size:
        return True
    hist = np.bincount(gray[::3, ::3].ravel(), minlength=256)
    paper = int(hist.argmax())
    if hist[max(0, paper - 1) : paper + 2].sum() < 0.88 * hist.sum():
        return False
    mask = np.uint8(gray.astype(np.int16) < paper - 2) * 255
    h, w = mask.shape
    hor, vert = _rule_masks(mask, max(35, w // 24), max(17, h // 10))
    residual = mask & ~cv2.dilate(hor | vert, np.ones((3, 3), np.uint8))
    return any(
        a >= 5 and cw >= 2 and ch >= 3 and a < 0.8 * cw * ch
        for _, _, cw, ch, a in cv2.connectedComponentsWithStats(residual)[2][1:]
    )


def _cell_ink(ink):
    """Text, blank/ruled diagonal, or unknown; no OCR text or price heuristics."""
    yy, xx = np.nonzero(ink)
    if len(xx) == 0:
        return False
    if len(xx) < 8:
        return None
    height, width = ink.shape
    if np.ptp(xx) >= 0.56 * width and np.ptp(yy) >= 0.70 * height:
        points = np.column_stack((xx, yy))
        _, axes = np.linalg.eigh(np.cov(points.T))
        residual = np.abs((points - points.mean(axis=0)) @ axes[:, 0])
        if (
            np.percentile(residual, 98) < 2.8
            and min(abs(axes[0, 1]), abs(axes[1, 1])) > 0.08
        ):
            stray = np.zeros_like(ink)
            stray[yy[residual > 3.6], xx[residual > 3.6]] = 1
            if not any(
                a >= 5
                for _, _, _, _, a in cv2.connectedComponentsWithStats(stray)[2][1:]
            ):
                return False
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    glyphs = sum(1 for _, _, w, h, a in stats if w >= 2 and h >= 4 and a >= 8)
    return True if glyphs >= 2 else None


def _resumed_row(gray, hor, vert, rs, edges, row_no, columns, tracks):
    """Fit columns on the blank grid; independently check their continuation into the next row."""
    _, w = gray.shape
    top, bottom = edges[row_no : row_no + 2]
    height = bottom - top
    if height < 15:
        return None
    ys = [(a + b) // 2 for a, b, _ in rs]
    m = max(3, round(0.15 * height))
    xa = np.asarray(tracks)
    fitted = [
        int(round(np.polyval(np.polyfit(ys, col, 1), (top + bottom) / 2)))
        for col in xa.T
    ]
    if len(fitted) != columns - 1:
        return None
    bounds = [0, *fitted, w]
    if min(np.diff(bounds)) < 0.014 * w:
        return None
    present = [0]
    for i, x in enumerate(fitted, 1):
        strip = vert[top + m : bottom - m, x - 6 : x + 7]
        support = np.mean((strip != 0).any(axis=1))
        if support > 0.80:
            present.append(i)
        elif support > 0.15:
            return None
    present.append(columns)
    ink = _mask(gray, 10)
    cells = []
    for l, r in zip(present, present[1:]):
        x0, x1 = bounds[l], bounds[r]
        mid = (x0 + x1) // 2
        # Missing horizontal dividers may signal a rowspan crossing this row.
        for y in (top, bottom):
            rad = max(5, min(20, round(0.32 * height)))
            sub = hor[max(0, y - rad) : y + rad + 1, mid - 14 : mid + 15]
            if not sub.size or (sub > 0).mean(axis=1).max() < 0.62:
                return None
        margin = max(4, min(9, (x1 - x0) // 8))
        cells.append(
            (l, r - l, _cell_ink(ink[top + m : bottom - m, x0 + margin : x1 - margin]))
        )
    return tuple(cells)


def propose(img, expected_columns=None):
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return None
    rgb = _work_view(img)
    if rgb is None:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    evidence = _blank_candidates(gray)
    if evidence is None:
        return None
    rs, hor, vert = evidence
    verified = _grid_evidence(hor, vert, rs, expected_columns)
    if verified is None:
        return None
    before, after, columns, edges, tracks = verified
    lo = (rs[0][0] + rs[0][1]) / 2
    hi = (rs[-1][0] + rs[-1][1]) / 2
    if hi - lo < 0.17 * gray.shape[0] or _has_extra_ink(
        rgb, gray, math.floor(lo), math.ceil(hi)
    ):
        return None
    scale = rgb.shape[1] / img.shape[1]
    lo, hi = round(lo / scale), round(hi / scale)
    top, bottom, anchor_end = [
        int(np.clip(round(y / scale), 0, img.shape[0]))
        for y in (rs[0][0], rs[-1][1], edges[before + len(rs) + 1])
    ]
    if _faint_ink_on_flat_paper(img, top, bottom):
        return None
    resumed = _resumed_row(
        gray, hor, vert, rs, edges, before + len(rs), columns, tracks
    )
    if not resumed:
        return None
    plan = Plan(
        before,
        after,
        len(rs),
        columns,
        lo,
        hi,
        img.shape[0],
        resumed,
        top,
        bottom,
        anchor_end,
    )
    return np.concatenate((img[:lo], img[hi:]), axis=0), plan


def _html_rows(root, width):
    if root.tag != "table" or any(x.tag != "tr" for x in root):
        return None
    rows = list(root)
    if not 1 <= len(rows) <= 512:
        return None
    used = [0] * width
    facts = []
    for i, row in enumerate(rows):
        j = 0
        items = []
        for cell in row:
            if cell.tag not in ("td", "th") or len(cell):
                return None
            w = int(cell.get("colspan", "1"))
            h = int(cell.get("rowspan", "1"))
            while j < width and used[j] > i:
                j += 1
            if (
                min(w, h) < 1
                or i + h > len(rows)
                or j + w > width
                or any(v > i for v in used[j : j + w])
            ):
                return None
            used[j : j + w] = [i + h] * w
            items.append((j, w, h, (cell.text or "").strip()))
            j += w
        if any(v <= i for v in used):
            return None
        facts.append(items)
    return facts


def restore_info(html, plan):
    """Replace only the image-proven band; never synthesize text or infer a rank."""
    try:
        root = ET.fromstring(html)
        facts = _html_rows(root, plan.columns)
    except (ValueError, ET.ParseError):
        return None
    if facts is None:
        return None
    first = plan.before
    last = len(facts) - plan.after
    if first > last or first < 1 or last >= len(facts) or last - first > plan.count:
        return None
    if not any(x[3] for x in facts[first - 1]) or not any(x[3] for x in facts[last]):
        return None
    if any(i + cell[2] > first for i, row in enumerate(facts[:first]) for cell in row):
        return None
    for row in facts[first:last]:
        if len(row) != plan.columns or any(
            w != 1 or h != 1 or text for _, w, h, text in row
        ):
            return None
    adjusted = False
    resumed = plan.resumed
    row = facts[last]
    if resumed and [(a, w, 1) for a, w, _ in resumed] != [
        (a, w, h) for a, w, h, _ in row
    ]:
        if any(h != 1 for _, _, h, _ in row) or any(
            ink is None for _, _, ink in resumed
        ):
            return None
        # The model may span a printed number over the following ruled-off
        # empty cell. Transfer its unchanged text only on a unique overlap
        # with one independently ink-bearing source cell, preserving order.
        assigned = {}
        row_node = list(root)[last]
        for (a, w, _, text), td in zip(row, list(row_node)):
            if not text:
                continue
            matches = [
                j
                for j, (x, width, ink) in enumerate(resumed)
                if ink and max(a, x) < min(a + w, x + width)
            ]
            if len(matches) != 1 or matches[0] in assigned:
                return None
            assigned[matches[0]] = (td.tag, td.text)
        wanted = [j for j, (_, _, ink) in enumerate(resumed) if ink]
        if list(assigned) != wanted:
            return None
        for td in list(row_node):
            row_node.remove(td)
        for j, (_, width, _) in enumerate(resumed):
            tag, text = assigned.get(j, ("td", None))
            td = ET.SubElement(
                row_node, tag, {"colspan": str(width)} if width != 1 else {}
            )
            td.text = text
        updated = _html_rows(root, plan.columns)
        if updated is None or [s for _, _, _, s in updated[last] if s] != [
            s for _, _, _, s in row if s
        ]:
            return None
        if updated[:last] != facts[:last] or updated[last + 1 :] != facts[last + 1 :]:
            return None
        facts = updated
        adjusted = True
    if resumed and any(
        (ink is True and not text) or (ink is False and text)
        for (_, _, ink), (_, _, _, text) in zip(resumed, facts[last])
    ):
        return None
    for row in list(root)[first:last]:
        root.remove(row)
    for i in range(plan.count):
        row = ET.Element("tr")
        for _ in range(plan.columns):
            ET.SubElement(row, "td")
        root.insert(first + i, row)
    rebuilt = _html_rows(root, plan.columns)
    if rebuilt is None or len(rebuilt) != first + plan.count + plan.after:
        return None
    if (
        rebuilt[:first] != facts[:first]
        or rebuilt[first + plan.count :] != facts[last:]
    ):
        return None
    return ET.tostring(root, encoding="unicode", short_empty_elements=False), adjusted


def restore(html, plan):
    checked = restore_info(html, plan)
    return checked[0] if checked is not None else None


def _has_math_delimiters(raw):
    return ("\\(" in raw and "\\)" in raw) or ("\\[" in raw and "\\]" in raw)


def repetitive_truncation(raw, reason):
    if reason != "length" or raw.count("<nl>") < 8:
        return False
    t = raw.split("<nl>")[-9:-1]
    return len(t) == 8 and all(
        re.fullmatch(r"(?:\s*<(?:ecel|lcel|ucel|xcel)>\s*)+", row) for row in t
    )


def allowed(block, others):
    l, t, r, b = block["box"]
    for other in others:
        if other is block or other["label"] not in {
            "image",
            "chart",
            "seal",
            "stamp",
            "signature",
            "figure",
        }:
            continue
        x, y, xx, yy = other["box"]
        if min(r, xx) > max(l, x) and min(b, yy) > max(t, y):
            return False
    for key in ("polygon_points", "quad"):
        contour = block.get(key)
        if contour is not None:
            pts = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
            if (
                len(pts) != 4
                or not np.isfinite(pts).all()
                or cv2.contourArea(pts) < 0.98 * max(1, (r - l) * (b - t))
            ):
                return False
    return True


def _check_band(image, plan, fixed, predict, kwargs, prep, decode):
    """Read all omitted pixels plus the next row; require a located, matching reference row."""
    band = image[plan.band_top : plan.anchor_bottom]
    if not band.size or not 0 < plan.band_bottom - plan.band_top < band.shape[0]:
        return False
    grey = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(12, 6)).apply(grey)
    req = {
        "image": prep(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)),
        "query": "Spotting:",
    }
    options = {
        **kwargs,
        "min_pixels": 112896,
        "max_pixels": 1605632,
        "max_new_tokens": min(1536, kwargs.get("max_new_tokens") or 1536),
    }
    (response,) = predict([req], skip_special_tokens=False, **options)
    raw = response.get("result") or ""
    if response.get("_table_finish") != "stop" or not raw:
        return False
    _, positions = decode(raw, band.shape[1], band.shape[0])
    texts, polys = positions.get("rec_texts", []), positions.get("rec_polys", [])
    if not texts or len(texts) != len(polys):
        return False
    ordered = []
    cursor = 0
    wrapped = raw.lstrip().startswith("<|TEXT_START|>")
    locations = r"(?:<\|LOC_\d{1,4}\|>\s*){8}"
    for text, poly in zip(texts, polys):
        if not text.strip() or "<|" in text:
            return False
        literal = re.escape(text.strip())
        syntax = (
            r"<\|TEXT_START\|>\s*"
            + literal
            + r"\s*<\|TEXT_END\|>\s*<\|LOC_BEGIN\|>\s*"
            + locations
            + r"<\|LOC_END\|>"
            if wrapped
            else literal + r"\s*" + locations
        )
        record = re.compile(r"\s*" + syntax).match(raw, cursor)
        if record is None:
            return False
        cursor = record.end()
        pts = np.asarray(poly, dtype=np.float32)
        if (
            pts.shape != (4, 2)
            or not np.isfinite(pts).all()
            or pts[:, 0].min() < 0
            or pts[:, 0].max() > band.shape[1]
            or pts[:, 1].max() > band.shape[0]
            or pts[:, 1].min() < plan.band_bottom - plan.band_top
            or not cv2.isContourConvex(pts)
            or cv2.contourArea(pts) < 1
        ):
            return False
        ordered.append((float(np.mean(pts[:, 0])), text))
    if raw[cursor:].strip():
        return False
    rows = _html_rows(ET.fromstring(fixed), plan.columns)
    expected = [txt for *_, txt in rows[plan.before + plan.count] if txt]
    normalize = lambda v: "".join(unicodedata.normalize("NFKC", v).split())
    return [normalize(s) for _, s in sorted(ordered)] == [
        normalize(s) for s in expected
    ]


def repair(blocks, results, model, kwargs, to_html, prep, decode):
    """Keep the unmodified first read; retry only a truncated run of empty OTSL rows."""
    if (kwargs.get("max_new_tokens") or 4096) < 256:
        return
    checked_tables = 0
    for block, result in zip(blocks, results):
        if checked_tables >= 4:
            break
        if not block.pop("_grid_allowed", False):
            continue
        raw = result.get("result") or ""
        reason = result.pop("_table_finish", None)
        if (
            reason not in ("length", "stop")
            or raw.count("<ecel>") < 8
            or _has_math_delimiters(raw)
        ):
            continue
        truncated = repetitive_truncation(raw, reason)
        if not truncated and (
            reason != "stop" or not re.search(r"(?:(?:\s*<ecel>){2,}\s*<nl>){3}", raw)
        ):
            continue
        original = to_html(raw)
        if not original:
            continue
        try:
            root = ET.fromstring(original)
        except ET.ParseError:
            continue
        if not len(root) or not len(root[0]):
            continue
        columns = sum(int(cell.get("colspan", "1")) for cell in root[0])
        candidate = propose(block["img"], columns)
        if candidate is None:
            continue
        compact, plan = candidate
        if not truncated:
            if original.count("<tr>") == plan.before + plan.count + plan.after:
                continue
            verified = restore_info(original, plan)
            fixed = verified[0] if verified and not verified[1] else None
        else:
            checked_tables += 1
            try:
                (retry,) = model.predict(
                    [{"image": compact, "query": "Table Recognition:"}],
                    skip_special_tokens=False,
                    **kwargs
                )
            except Exception as exc:
                _LOG.warning(
                    "Optional sparse table retry unavailable (%s)", type(exc).__name__
                )
                continue
            if retry.get("_table_finish") != "stop" or _has_math_delimiters(
                retry.get("result") or ""
            ):
                continue
            fixed = restore(to_html(retry.get("result") or ""), plan)
            if fixed:
                # A second read cannot silently replace any text the first read already located.
                old = _html_rows(root, plan.columns)
                new = _html_rows(ET.fromstring(fixed), plan.columns)
                if (
                    not old
                    or not new
                    or not any(v for row in old for *_, v in row)
                    or any(
                        i >= len(new) or cell not in new[i]
                        for i, row in enumerate(old)
                        for cell in row
                        if cell[-1]
                    )
                ):
                    fixed = None
        if fixed:
            if not truncated:
                checked_tables += 1
            try:
                if not _check_band(
                    block["img"], plan, fixed, model.predict, kwargs, prep, decode
                ):
                    continue
            except Exception as exc:
                _LOG.warning(
                    "Optional table band check unavailable (%s)", type(exc).__name__
                )
                continue
            block["_grid_html"] = fixed
