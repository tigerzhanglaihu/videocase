#!/usr/bin/env python3
"""Align OCR observations from scrolling chat-video frames into global Y coordinates.

Input: JSONL, one frame per line:
  {"t": 0.0, "w": 1080, "h": 2400,
   "lines": [{"s": "hello", "x0": 100, "y0": 500,
              "x1": 400, "y1": 550, "confidence": 0.93}]}

Output: JSON with per-frame cumulative scroll offsets and OCR observations.
No OCR engine or image-processing dependency is required here.
"""
from __future__ import annotations

import argparse
import difflib
import glob
import json
import math
import os
from utils.frame_sort import frame_file_sort_key
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class Match:
    ai: int
    bi: int
    shift: float
    score: float


def _center_y(line: dict) -> float:
    return (float(line['y0']) + float(line['y1'])) / 2.0


def _width(line: dict) -> float:
    return float(line['x1']) - float(line['x0'])


def _text(line: dict) -> str:
    return str(line.get('s', '')).strip()


def load_frames(paths: Iterable[str]) -> list[dict]:
    """Load JSONL frame files and deduplicate overlap frames by timestamp."""
    frames: dict[float, dict] = {}
    for path in paths:
        with open(path, 'r', encoding='utf-8') as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                frame = json.loads(raw)
                _validate_frame(frame, path)
                key = round(float(frame['t']), 3)
                old = frames.get(key)
                if old is None or len(frame['lines']) > len(old['lines']):
                    frames[key] = frame
    return [frames[k] for k in sorted(frames)]


def _validate_frame(frame: dict, source: str = '<memory>') -> None:
    for key in ('t', 'w', 'h', 'lines'):
        if key not in frame:
            raise ValueError(f'{source}: frame missing required field {key!r}')
    if not isinstance(frame['lines'], list):
        raise ValueError(f'{source}: frame.lines must be a list')
    for idx, line in enumerate(frame['lines']):
        for key in ('s', 'x0', 'y0', 'x1', 'y1'):
            if key not in line:
                raise ValueError(f'{source}: line {idx} missing {key!r}')
        if float(line['x1']) < float(line['x0']) or float(line['y1']) < float(line['y0']):
            raise ValueError(f'{source}: line {idx} has inverted bbox')


def _text_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _candidate_matches(a: list[dict], b: list[dict], fuzzy: bool,
                       max_shift: float) -> list[Match]:
    """Build candidate edges. A later consensus pass enforces one-to-one matching."""
    out: list[Match] = []
    for ai, la in enumerate(a):
        sa = _text(la)
        if not sa:
            continue
        wa = _width(la)
        for bi, lb in enumerate(b):
            sb = _text(lb)
            if not sb:
                continue
            dx = abs(float(la['x0']) - float(lb['x0']))
            wb = _width(lb)
            dw = abs(wa - wb)
            if fuzzy:
                if dx > 45 or dw > max(60.0, 0.18 * max(wa, wb)):
                    continue
                if abs(len(sa) - len(sb)) > 5:
                    continue
                sim = _text_similarity(sa, sb)
                if sim < 0.55:
                    continue
            else:
                if sa != sb or dx > 30 or dw > 30:
                    continue
                sim = 1.0
            shift = _center_y(lb) - _center_y(la)
            if abs(shift) > max_shift:
                continue
            # Lower score is better: text mismatch and geometry mismatch are penalized.
            score = (1.0 - sim) * 100.0 + dx * 0.35 + dw * 0.12
            out.append(Match(ai, bi, shift, score))
    return out


def _best_consensus(candidates: list[Match], tolerance: float = 12.0
                    ) -> tuple[Optional[float], int, list[Match]]:
    """Find the strongest displacement cluster after one-to-one assignment.

    Score clusters only after assignment so repeated identical strings cannot
    inflate a cluster through N×M candidate edges.
    """
    if not candidates:
        return None, 0, []
    best_selected: list[Match] = []
    best_key = None
    for anchor in candidates:
        group = [m for m in candidates if abs(m.shift - anchor.shift) <= tolerance]
        ranked = sorted(group, key=lambda m: (m.score, abs(m.shift - anchor.shift)))
        used_a: set[int] = set()
        used_b: set[int] = set()
        selected: list[Match] = []
        for match in ranked:
            if match.ai in used_a or match.bi in used_b:
                continue
            used_a.add(match.ai)
            used_b.add(match.bi)
            selected.append(match)
        if not selected:
            continue
        center = _median([m.shift for m in selected])
        spread = sum(abs(m.shift - center) for m in selected)
        key = (len(selected), -sum(m.score for m in selected), -spread)
        if best_key is None or key > best_key:
            best_key, best_selected = key, selected
    if not best_selected:
        return None, 0, []
    return _median([m.shift for m in best_selected]), len(best_selected), best_selected


def _median(values: list[float]) -> float:
    values = sorted(values)
    n = len(values)
    if not n:
        return 0.0
    mid = n // 2
    return values[mid] if n % 2 else (values[mid - 1] + values[mid]) / 2.0


def estimate_shift(a: list[dict], b: list[dict], max_shift: float = 2400.0,
                   fuzzy: bool = False) -> tuple[Optional[float], int]:
    candidates = _candidate_matches(a, b, fuzzy, max_shift)
    shift, support, _ = _best_consensus(candidates)
    return shift, support


def find_static_bands(frames: list[dict], threshold: float = 0.35,
                      band_px: int = 12) -> set[int]:
    """Detect recurring y bands; used as a weak UI hint, not a hard classifier."""
    if not frames:
        return set()
    counts = Counter()
    for frame in frames:
        seen = {round(float(line['y0']) / band_px) for line in frame['lines']}
        counts.update(seen)
    return {band for band, count in counts.items() if count / len(frames) >= threshold}


def _is_ui(line: dict, static_bands: set[int], height: int,
           top_ratio: float, bottom_ratio: float, band_px: int = 12) -> bool:
    cy = _center_y(line)
    # Ratios replace source project's fixed 300px / 250px crop assumptions.
    if cy < height * top_ratio or cy > height * (1.0 - bottom_ratio):
        return True
    return round(float(line['y0']) / band_px) in static_bands


def align_frames(frames: list[dict], *, min_support: int = 2,
                 bridge_max_frames: int = 4, max_shift: float = 2400.0,
                 top_ratio: float = 0.08, bottom_ratio: float = 0.08,
                 detect_static_ui: bool = False) -> dict:
    """Compute global coordinates. Uncertain gaps are explicitly reported."""
    if not frames:
        raise ValueError('no frames to align')
    for frame in frames:
        _validate_frame(frame)
    width, height = int(frames[0]['w']), int(frames[0]['h'])
    if width <= 0 or height <= 0:
        raise ValueError('frame width and height must be positive')
    if any(int(f['w']) != width or int(f['h']) != height for f in frames):
        raise ValueError('mixed frame dimensions; normalize video orientation/size before alignment')

    static_bands = find_static_bands(frames) if detect_static_ui else set()
    content = []
    for frame in frames:
        lines = frame['lines']
        if detect_static_ui:
            lines = [line for line in lines if not _is_ui(
                line, static_bands, height, top_ratio, bottom_ratio)]
        content.append(lines)

    offsets = [0.0] * len(frames)
    states = [{'index': 0, 'status': 'origin', 'support': 0, 'confidence': 1.0,
               'position_known': True, 'relative_known': False, 'anchor_frame_index': 0,
               'direction': 'stationary'}]
    gaps = []
    uncertainty = 0.0
    view_height = height * (1.0 - top_ratio - bottom_ratio)
    physical_step = max(1.0, view_height - 70.0)

    for i in range(1, len(frames)):
        shift, support = estimate_shift(content[i - 1], content[i], max_shift, False)
        method = 'exact'
        if shift is None or support < min_support:
            shift, support = estimate_shift(content[i - 1], content[i], max_shift, True)
            method = 'fuzzy'

        accepted = shift is not None and support >= min_support and abs(shift) <= physical_step
        if accepted:
            offsets[i] = offsets[i - 1] + shift
            uncertainty = max(0.0, uncertainty * 0.5)
            position_known = bool(states[i - 1].get('position_known', False))
            states.append({'index': i, 'status': method, 'support': support,
                           'confidence': min(1.0, support / 5.0), 'uncertainty_px': round(uncertainty, 2),
                           'position_known': position_known, 'relative_known': True,
                           'anchor_frame_index': i - 1,
                           'direction': 'content_up' if shift < -2 else
                           'content_down' if shift > 2 else 'stationary'})
            continue

        bridge_result = None
        for distance in range(2, bridge_max_frames + 1):
            j = i - distance
            if j < 0:
                break
            bridge_shift, bridge_support = estimate_shift(
                content[j], content[i], max_shift * distance, False)
            bridge_method = 'bridge-exact'
            if bridge_shift is None or bridge_support < max(3, min_support + 1):
                bridge_shift, bridge_support = estimate_shift(
                    content[j], content[i], max_shift * distance, True)
                bridge_method = 'bridge-fuzzy'
            if (bridge_shift is not None and bridge_support >= max(3, min_support + 1)
                    and abs(bridge_shift) <= physical_step * distance):
                candidate = (j, bridge_shift, bridge_support, bridge_method)
                if bridge_result is None or states[j].get('position_known', False):
                    bridge_result = candidate
                if states[j].get('position_known', False):
                    break
        if bridge_result is not None:
            j, bridge_shift, bridge_support, bridge_method = bridge_result
            offsets[i] = offsets[j] + bridge_shift
            uncertainty += physical_step * 0.05
            position_known = bool(states[j].get('position_known', False))
            states.append({'index': i, 'status': bridge_method, 'support': bridge_support,
                           'confidence': min(0.85, bridge_support / 6.0),
                           'uncertainty_px': round(uncertainty, 2),
                           'position_known': position_known, 'relative_known': True,
                           'anchor_frame_index': j,
                           'direction': 'content_up' if bridge_shift < -2 else
                           'content_down' if bridge_shift > 2 else 'stationary'})
            gaps.append({'index': i, 'status': bridge_method, 'from_index': j})
            continue

        # A failed match has no position. Keep a local placeholder only so the
        # result arrays remain index-aligned; downstream code must honor the
        # explicit unknown state and never use this value as a global offset.
        offsets[i] = offsets[i - 1]
        uncertainty += max(35.0, physical_step * 0.35)
        state = {'index': i, 'status': 'unresolved', 'support': 0, 'confidence': 0.0,
                 'uncertainty_px': round(uncertainty, 2), 'position_known': False,
                 'relative_known': False, 'anchor_frame_index': None, 'direction': 'unknown'}
        states.append(state)
        gaps.append({'index': i, 'status': state['status'], 'uncertainty_px': round(uncertainty, 2)})

    observations = []
    for frame_index, (frame, lines) in enumerate(zip(frames, content)):
        for line in lines:
            item = dict(line)
            item.update({
                'gy': (round(_center_y(line) - offsets[frame_index], 3)
                       if states[frame_index].get('position_known', False) else None),
                't': float(frame['t']),
                'fi': frame_index,
                'alignment_status': states[frame_index]['status'],
                'position_known': bool(states[frame_index].get('position_known', False)),
                'alignment_uncertainty_px': states[frame_index].get('uncertainty_px', 0.0),
            })
            observations.append(item)

    steps = [
        abs(offsets[i] - offsets[i - 1])
        if states[i].get('position_known', False) and states[i - 1].get('position_known', False)
        else None
        for i in range(1, len(offsets))
    ]
    coverage_limit = max(0.0, view_height - 70.0)
    coverage_violations = [
        {'index': i, 't': float(frames[i]['t']), 'step_px': round(steps[i - 1], 2)}
        for i in range(1, len(offsets))
        if steps[i - 1] is not None and steps[i - 1] > coverage_limit
    ]
    return {
        'version': 1,
        'W': width,
        'H': height,
        'S': [round(offsets[i], 3) if states[i].get('position_known', False) else None
              for i in range(len(offsets))],
        '_local_S': [round(x, 3) for x in offsets],
        'times': [float(f['t']) for f in frames],
        'obs': observations,
        'alignment': states,
        'gaps': gaps,
        'coverage': {
            'view_height_px': round(view_height, 2),
            'max_allowed_step_px': round(coverage_limit, 2),
            'max_observed_step_px': round(max((step for step in steps if step is not None), default=0.0), 2),
            'violations': coverage_violations,
            # This is deliberately not called a proof: offsets can be uncertain.
            'verified': not coverage_violations and all(
                bool(s.get('position_known', False)) for s in states),
        },
        'config': {
            'min_support': min_support,
            'bridge_max_frames': bridge_max_frames,
            'top_ratio': top_ratio,
            'bottom_ratio': bottom_ratio,
            'static_bands': sorted(static_bands),
        },
    }


def align_chat_observations(observations: list[dict], **options) -> dict:
    """Adapt this module's OCR-line aligner to the CHAT pipeline observations.

    Pipeline message boxes use ``[x, y, width, height]``.  The adapter keeps
    frame/message indexes so aligned global Y values can be mapped back without
    relying on text uniqueness.
    """
    ordered = sorted(observations, key=lambda item: int(item.get('frame_index', 0)))
    frames = []
    original_indexes = []
    for observation in ordered:
        size = observation.get('frame_size') or {}
        width = int(size.get('width') or 0)
        height = int(size.get('height') or 0)
        if width <= 0 or height <= 0:
            raise ValueError('CHAT observation is missing a valid frame_size')
        frame_index = int(observation.get('frame_index', 0))
        original_indexes.append(frame_index)
        lines = []
        for message_index, message in enumerate(observation.get('messages', [])):
            box = message.get('bbox') or []
            if len(box) != 4:
                continue
            x, y, box_width, box_height = (float(value) for value in box)
            if box_width <= 0 or box_height <= 0:
                continue
            lines.append({
                's': str(message.get('text') or ''),
                'x0': x, 'y0': y, 'x1': x + box_width, 'y1': y + box_height,
                'confidence': message.get('confidence'),
                '_message_index': message_index,
            })
        frames.append({
            't': float(observation.get('timestamp') or 0.0),
            'w': width, 'h': height, 'lines': lines,
        })

    result = align_frames(frames, **options)
    frame_states = {}
    for frame_pos, frame_index in enumerate(original_indexes):
        state = dict(result['alignment'][frame_pos])
        state['frame_index'] = frame_index
        anchor_pos = state.get('anchor_frame_index')
        if anchor_pos is not None and 0 <= int(anchor_pos) < len(original_indexes):
            state['anchor_frame_index'] = original_indexes[int(anchor_pos)]
        frame_states[frame_index] = {
            'offset': result['S'][frame_pos],
            'local_offset': result['_local_S'][frame_pos],
            'state': state,
            'position_known': bool(state.get('position_known',
                                             state['status'] not in {'unresolved', 'extrapolated'})),
        }

    global_y = {}
    for item in result['obs']:
        if item.get('gy') is None:
            continue
        frame_index = original_indexes[int(item['fi'])]
        global_y[(frame_index, int(item['_message_index']))] = item['gy']
    return {
        'version': result['version'], 'frames': frame_states,
        'global_y': global_y, 'gaps': result['gaps'],
        'coverage': result['coverage'], 'config': result['config'],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Align OCR JSONL frames to global Y coordinates')
    parser.add_argument('input_glob', help='input JSONL glob, e.g. "work/frames/*.jsonl"')
    parser.add_argument('output_json', help='output alignment JSON path')
    parser.add_argument('--min-support', type=int, default=2)
    parser.add_argument('--bridge-max-frames', type=int, default=4)
    parser.add_argument('--top-ratio', type=float, default=0.08)
    parser.add_argument('--bottom-ratio', type=float, default=0.08)
    parser.add_argument('--detect-static-ui', action='store_true', help='opt in to recurring-y-band UI filtering')
    args = parser.parse_args()
    if args.min_support < 1 or args.bridge_max_frames < 1:
        parser.error('--min-support and --bridge-max-frames must be >= 1')
    if not (0 <= args.top_ratio < 0.4 and 0 <= args.bottom_ratio < 0.4
            and args.top_ratio + args.bottom_ratio < 0.8):
        parser.error('top/bottom ratios must be in [0, 0.4) and sum to < 0.8')

    paths = sorted(glob.glob(args.input_glob), key=frame_file_sort_key)
    if not paths:
        parser.error(f'no input files matched: {args.input_glob}')
    frames = load_frames(paths)
    if not frames:
        parser.error('input files contain no frames')
    result = align_frames(frames, min_support=args.min_support,
                          bridge_max_frames=args.bridge_max_frames,
                          top_ratio=args.top_ratio, bottom_ratio=args.bottom_ratio,
                          detect_static_ui=args.detect_static_ui)
    result.pop('_local_S', None)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"frames={len(frames)} observations={len(result['obs'])} "
          f"gaps={len(result['gaps'])} coverage_verified={result['coverage']['verified']}",
          file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
