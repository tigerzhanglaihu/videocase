"""A 长图确定顺序，B 截图补时间并核对分段重叠。Python 3.10+，仅用标准库。

python merge_chat_json.py A B -o result.json
按从早到晚传入 A。每次只处理同一段录屏、同一个会话的原始 OCR 结果。
"""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
from dataclasses import dataclass
from datetime import date, datetime
from itertools import groupby
import json
from pathlib import Path
import re
import unicodedata

UNKNOWN = "未找到上下文时间"
MISSING = {"", UNKNOWN, "unknown", "none", "null", "未知", "未识别", "未识别到时间", "未知时间"}
WEAK_SENDER = MISSING | {"未知发送人", "未识别发送人"}


def clean(value):
    # 只生成比较用的副本。保留大小写、标点、数字和词间空格。
    s = unicodedata.normalize("NFC", str(value or ""))
    return " ".join(s.replace("\u200b", "").replace("\n", "").replace("\r", "").split())


def clock(raw):
    s = clean(raw)
    if not re.fullmatch(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d(:\d\d)?", s):
        return None
    try:
        return datetime.fromisoformat(s).isoformat(" ")
    except ValueError:
        return None


def y_pos(m):
    p = m.get("position")
    if isinstance(p, (list, tuple)) and len(p) >= 2 and isinstance(p[1], (int, float)):
        return p[1]
    return None


def nearest_separator(record, msg):
    y = y_pos(msg)
    if y is None:
        return None
    prev = [s for s in record.get("time_separators") or []
            if y_pos(s) is not None and y_pos(s) < y]
    return max(prev, key=y_pos) if prev else None


def stamp_evidence(ts, sep):
    """核对能明确读出的日期和时分。绝不从录屏秒数或后面的分隔符构造时间。"""
    if not ts:
        return "no_full_time"
    if not sep:
        return "ocr_only"
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(sep.get("text", ""))))
    # 兼容 Oct22,202510:42 和 2025-10-22 10:42。
    parts = re.fullmatch(r"([A-Za-z]{3})(\d{1,2}),?(\d{4})(\d{1,2}):(\d\d)(?::\d\d)?", s)
    months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    if parts and parts[1].lower() in months:
        mo, d, yr, h, mi = parts.groups()
        data = (int(yr), months.index(mo.lower()) + 1, int(d), int(h), int(mi))
    else:
        parts = re.fullmatch(r"(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})日?T?(\d\d):(\d\d)(?::\d\d)?", s)
        if not parts:
            # 如 10/910:01。只核对可见部分，不得据此声称年份已证实。
            short = re.fullmatch(r"(\d{1,2})[/月.-](\d{1,2})日?(\d\d):(\d\d)", s)
            if short:
                dt = datetime.fromisoformat(ts)
                if tuple(map(int, short.groups())) != (dt.month, dt.day, dt.hour, dt.minute):
                    return "separator_conflict"
                return "year_not_shown"
            hm = re.fullmatch(r"(\d{1,2}):(\d\d)", s)
            if hm:
                dt = datetime.fromisoformat(ts)
                return "date_not_shown" if (int(hm[1]), int(hm[2])) == (dt.hour, dt.minute) else "separator_conflict"
            return "separator_unverified"
        data = tuple(map(int, parts.groups()))
    dt = datetime.fromisoformat(ts)
    return "separator_confirmed" if data == (dt.year, dt.month, dt.day, dt.hour, dt.minute) else "separator_conflict"


@dataclass
class Row:
    raw: dict
    key: tuple | None
    length: int
    time: str | None
    refs: list
    separator: dict | None


def rows(record, file_id):
    src = record["source"]
    data = list(enumerate(record["messages"], 1))
    if all(y_pos(m) is not None for _, m in data):
        data.sort(key=lambda item: y_pos(item[1]))
    out = []
    for n, m in data:
        sender, body = clean(m.get("sender")), clean(m.get("content"))
        kind = clean(m.get("msg_type") or "text").lower()
        key = (sender, kind, body) if sender.lower() not in WEAK_SENDER and body else None
        is_text = kind == "text" and not re.fullmatch(r"\[.{1,30}\]", body)
        chars = [c for c in body if c.isalnum()] if is_text and key else []
        size = len(chars) if len(set(chars)) >= 3 else min(3, len(chars))
        ref = {"file_id": file_id, "file_name": src["file_name"], "message_no": n,
               "position": m.get("position"), "timestamp": m.get("timestamp")}
        if m.get("source_file"):
            ref["source_file"] = m["source_file"]
        out.append(Row(m, key, size, clock(m.get("timestamp")), [ref], nearest_separator(record, m)))
    return out


def reconcile_short_years(sequence):
    """按阅读顺序校正旧 OCR 与跨长图的短日期，保留原始 OCR 和明确写出的年份。"""
    upper = date.today().isoformat()
    limits = {}
    for i in reversed(range(len(sequence))):
        row = sequence[i]
        evidence = stamp_evidence(row.time, row.separator)
        if evidence == "separator_confirmed":
            upper = min(upper, row.time[:10])
        elif evidence == "year_not_shown":
            limits[i] = upper

    previous = None
    for i, row in enumerate(sequence):
        if not row.time:
            continue
        if previous and i in limits and row.time[:10] < previous[:10]:
            # 只修复日期回退。同一天的时分倒序不能被解释为跨年。
            year = int(previous[:4]) + int(row.time[5:10] < previous[5:10])
            candidate = clock(f"{year:04d}{row.time[4:]}")
            if candidate and previous <= candidate and candidate[:10] <= limits[i]:
                row.time = candidate
        previous = row.time


def overlap(prev, cur, confirmed_pairs=()):
    """仅折叠相邻 A 的尾首重叠。时间或源帧相同提供额外佐证。"""
    p, q = [m.key for m in prev], [m.key for m in cur]
    for k in range(min(len(p), len(q)), 1, -1):
        if p[-k] != q[0] or p[-k:] != q[:k] or None in q[:k]:
            continue
        if max(m.length for m in cur[:k]) < 8:
            continue
        if any(sum(xs[i:i+k] == q[:k] for i in range(len(xs)-k+1)) != 1 for xs in (p, q)):
            continue
        pairs = list(zip(prev[-k:], cur[:k]))
        if any(a.time and b.time and a.time != b.time for a, b in pairs):
            continue
        if any((a.time and a.time == b.time) or
               (a.raw.get("source_file") and a.raw["source_file"] == b.raw.get("source_file"))
               for a, b in pairs):
            return k
    # 单条短文本仅在 B 同时证实该条和下一条的顺序、内容及时间时折叠。
    if prev and len(cur) >= 2 and prev[-1].length >= 4 and p[-1] == q[0]:
        last, first, following = prev[-1], cur[0], cur[1]
        if (p.count(last.key) == q.count(last.key) == 1
                and clean(first.raw.get("timestamp")).lower() in MISSING and not first.separator
                and (last.key, last.time, following.key, following.time) in confirmed_pairs):
            return 1
    return 0


def make_mainline(files, confirmed_pairs=()):
    a, groups, file_spans, prev = [], [], {}, []
    for file_id, record in files:
        cur = rows(record, file_id)
        k = overlap(prev, cur, confirmed_pairs)
        start = len(a)-k
        if not k:
            groups.append(start)
        for j in range(k):
            old, new = a[start+j], cur[j]
            use_new = not old.time and new.time and clean(old.raw.get("timestamp")).lower() in MISSING
            keep = new if use_new else old
            a[start+j] = Row(keep.raw, keep.key, keep.length, keep.time, old.refs + new.refs, keep.separator)
        a.extend(cur[k:])
        file_spans[file_id] = range(start, len(a))
        prev = cur
    groups.append(len(a))
    return a, list(zip(groups, groups[1:])), file_spans


def build_index(a, groups):
    lookup, bounds = defaultdict(list), {}
    for lo, hi in groups:
        for i in range(lo, hi):
            bounds[i] = lo, hi
            if a[i].length >= 4:
                lookup[a[i].key].append(i)
    return lookup, bounds


def align(a, b, lookup, bounds):
    """按发送人、类型、内容生成连续的同序片段，再做双向唯一选择。"""
    covered = {}
    left, right = defaultdict(dict), defaultdict(dict)
    for j, seed in enumerate(b):
        if seed.length < 4:
            continue
        for i in lookup.get(seed.key, ()):
            diag = i-j
            if j < covered.get(diag, 0):
                continue
            lo, hi = bounds[i]
            start, end = j, j+1
            while start > 0 and diag+start > lo and b[start-1].key and a[diag+start-1].key == b[start-1].key:
                start -= 1
            while end < len(b) and diag+end < hi and b[end].key and a[diag+end].key == b[end].key:
                end += 1
            covered[diag] = end
            sizes = [r.length for r in b[start:end]]
            strong = max(sizes) >= 8
            if not strong and not (sum(x >= 4 for x in sizes) >= 2):
                continue
            # 文本仍按整段对齐，任一侧出现新时间分隔符时，独立判断该区间的时间冲突。
            conflicts = set()
            for _, indices in groupby(range(start, end), key=lambda k: (a[diag+k].separator, b[k].separator)):
                section = list(indices)
                if any(a[diag+k].time and b[k].time and a[diag+k].time != b[k].time for k in section):
                    conflicts.update(section)
            score = (sum(x >= 8 for x in sizes), sum(x >= 4 for x in sizes), end-start)
            for v in range(start, end):
                u = diag+v
                if b[v].length == 0:
                    # 通用占位符要有两侧可辨认的文字。
                    if not (any(m.length >= 4 for m in b[start:v]) and
                            any(m.length >= 4 for m in b[v+1:end])):
                        continue
                left[u][v] = right[v][u] = (*score, v not in conflicts)

    def unique_best(choices):
        top = max(choices.values())
        winners = [k for k, score in choices.items() if score == top]
        return winners[0] if len(winners) == 1 else None

    best_r = {v: unique_best(opts) for v, opts in right.items()}
    pairs = []
    for u, opts in left.items():
        v = unique_best(opts)
        if v is not None and best_r[v] == u:
            pairs.append((u, v, opts[v][2], not opts[v][3]))
    pairs.sort()
    # 同一张截图中的有效映射不能交叉。
    crossed = {idx for i, (u, v, _, _) in enumerate(pairs) for w, z, _, _ in pairs[i+1:]
               if z <= v for idx in (u, w)}
    good = [p for p in pairs if p[0] not in crossed]
    return good, set(left) - {p[0] for p in good}


def resolve(row, hits, ambiguous, require_separator):
    times = {h["time"] for h in hits if h["time"]}
    if row.time:
        return ("original_conflict" if times - {row.time} else "original"), None
    if clean(row.raw.get("timestamp")).lower() not in MISSING:
        return "partial_or_invalid_A", None
    if not hits:
        return ("ambiguous" if ambiguous else "unmatched"), None
    if not times:
        return "matched_no_time", None
    if len(times) != 1 or any(h["evidence"] == "separator_conflict" for h in hits):
        return "time_conflict", None
    if any(h["context_conflict"] and h["time"] for h in hits):
        return "context_conflict", None
    if require_separator and not any(h["evidence"] == "separator_confirmed" for h in hits):
        return "unverified_time", None
    return "filled_from_B", next(iter(times))


def check_order(a, statuses, proposals):
    # 检查同一段空缺内的候选以及两端最近的 A 原始时间，允许跨文件。
    # 原始 A 的倒序另行报告，不能让远处的错误年份影响其余区间。
    bad = set()
    for indices, pick in ((range(len(a)), max), (reversed(range(len(a))), min)):
        bound = None
        for i in indices:
            if a[i].time:
                bound = a[i].time
            elif proposals[i]:
                t = proposals[i]
                if bound and pick(bound, t) != t:
                    bad.add(i)
                bound = pick(bound or t, t)
    for i in bad:
        statuses[i], proposals[i] = "order_conflict", None


def context_bridge(anchor, first, candidates, secondary):
    """允许上一段末句被截短、下一段首句末尾有 OCR 差异，仍须有连续精确匹配。"""
    for offset, matches in enumerate(candidates):
        for hit in matches:
            if hit["context_conflict"] or hit["matched_run"] < 2 or hit["separator"]:
                continue
            b = secondary[hit["file_id"]]
            j = next(k for k, row in enumerate(b) if row.refs[0]["message_no"] == hit["message_no"])
            if offset:
                if j == 0 or first.length < 8 or not b[j-1].key:
                    continue
                if first.key[:2] != b[j-1].key[:2] or first.key[2][:8] != b[j-1].key[2][:8]:
                    continue
            indices = [k for k, row in enumerate(b) if row.key and row.key[:2] == anchor.key[:2]
                       and row.key[2].startswith(anchor.key[2])]
            if len(indices) != 1 or indices[0] >= j-offset:
                continue
            if all(not row.separator and row.time in (None, anchor.time) for row in b[indices[0]:j]):
                return hit["file_id"]
    return None


def inherit_context(a, groups, hits, secondary, statuses, proposals):
    """仅在同一张 B 截图跨过两段 A 的接缝时，延续上一段的上下文时间。"""
    sources = {}
    for lo, hi in groups:
        if not lo or lo == hi or statuses[lo] != "matched_no_time":
            continue
        anchor = a[lo-1]
        if (statuses[lo-1] != "original" or anchor.length < 8
                or stamp_evidence(anchor.time, anchor.separator) == "separator_conflict"):
            continue
        bridge = context_bridge(anchor, a[lo], hits[lo:min(lo+2, hi)], secondary)
        if not bridge:
            continue
        for i in range(lo, hi):
            if (statuses[i] != "matched_no_time" or a[i].separator
                    or any(h["separator"] or h["context_conflict"] for h in hits[i])):
                break
            statuses[i], proposals[i] = "inherited_context", anchor.time
            sources[i] = {"message_no": lo, "bridge_file_id": bridge}
    return sources


def reconcile_chat_messages(primary_records, secondary_records, *, names_a=None, names_b=None,
                            require_separator=False):
    """每个参数是按文件排列的 OCR 字典列表。单次调用对应同一会话。"""
    def files(records, names, folder):
        return [(f"{folder}/{names[i]}" if names else f"{folder}/{i+1}:{r['source']['file_name']}", r)
                for i, r in enumerate(records)]
    prim = files(primary_records, names_a, "A")
    sec = files(secondary_records, names_b, "B")
    if not prim:
        raise ValueError("A 中没有 OCR 文件")
    contacts = {clean(r["source"].get("recipient")) for _, r in prim+sec} - {""}
    if len(contacts) > 1:
        raise ValueError("存在多个不同的 recipient，请按会话分别传入，或先核对 OCR 联系人。")
    secondary = {file_id: rows(record, file_id) for file_id, record in sec}
    confirmed_pairs = set()
    for b in secondary.values():
        reconcile_short_years(b)
        counts = Counter(row.key for row in b)
        for left, right in zip(b, b[1:]):
            if (left.key and right.key and counts[left.key] == 1 and left.time and right.time
                    and stamp_evidence(left.time, left.separator) != "separator_conflict"
                    and stamp_evidence(right.time, right.separator) != "separator_conflict"):
                confirmed_pairs.add((left.key, left.time, right.key, right.time))
    a, groups, spans = make_mainline(prim, confirmed_pairs)
    reconcile_short_years(a)
    lookup, bounds = build_index(a, groups)
    hits, ambiguous = [[] for _ in a], set()
    independent, partial = [], []
    for file_id, record in sec:
        b = secondary[file_id]
        pairs, ties = align(a, b, lookup, bounds)
        ambiguous.update(ties)
        if not pairs:
            independent.append({"file_id": file_id, "record": record})
            continue
        used = set()
        for i, j, span, conflict in pairs:
            m = b[j]
            used.add(j)
            hits[i].append({**m.refs[0], "time": m.time, "matched_run": span, "context_conflict": conflict,
                            "separator": m.separator, "evidence": stamp_evidence(m.time, m.separator)})
        rest = [{"message_no": m.refs[0]["message_no"], "message": m.raw}
                for j, m in enumerate(b) if j not in used]
        if rest:
            partial.append({"file_id": file_id, "source": record["source"], "unplaced": rest})

    # 汇总全部 B 的证据后再补缺失时间，原始 OCR 始终保留。
    decisions = [resolve(m, hits[i], i in ambiguous, require_separator) for i, m in enumerate(a)]
    statuses, proposals = [d[0] for d in decisions], [d[1] for d in decisions]
    contexts = {} if require_separator else inherit_context(a, groups, hits, secondary, statuses, proposals)
    check_order(a, statuses, proposals)
    messages, audit, reversals = [], [], []
    prev = None
    for i, m in enumerate(a):
        msg = dict(m.raw)
        msg.setdefault("source_file", m.refs[0]["file_name"])
        msg.setdefault("timestamp", UNKNOWN)
        t = m.time or proposals[i]
        corrected_year = m.time and m.time != clock(msg["timestamp"])
        if t:
            if prev and t < prev[1]:
                reversals.append([prev[0], i+1])
                # 不移动消息，冲突的原时间保留在 a_sources 或 b_hits 供核对。
                msg["timestamp"] = UNKNOWN
                statuses[i], proposals[i] = "order_conflict", None
            else:
                if corrected_year or proposals[i]:
                    msg["timestamp"] = t
                prev = i+1, t
        messages.append(msg)
        audit.append({"message_no": i+1, "status": statuses[i], "a_sources": m.refs,
                      "ambiguous_in_some_B": i in ambiguous, "b_hits": hits[i]})
        if statuses[i] == "inherited_context":
            audit[-1]["context_from"] = contexts[i]
        if corrected_year and statuses[i] != "order_conflict":
            audit[-1]["year_correction"] = {"original": m.raw["timestamp"], "corrected": m.time}
    unlinked_a = [{"file_id": fid, "message_nos": [i+1 for i in indices]}
                  for fid, indices in spans.items() if not any(hits[i] for i in indices)]
    confirmed = sum(bool(t) and any(h["evidence"] == "separator_confirmed" for h in hits[i])
                    for i, t in enumerate(proposals))
    summary = {"a_files": len(prim), "b_files": len(sec), "a_input": sum(len(ids) for ids in spans.values()),
               "message_count": len(a), "missing_before": sum(not m.time for m in a),
               "filled": sum(t is not None for t in proposals),
               "filled_with_full_separator": confirmed,
               "year_corrections": sum("year_correction" in entry for entry in audit),
               "missing_after": sum(not clock(msg["timestamp"]) for msg in messages),
               "a_without_match": len(unlinked_a), "b_without_match": len(independent),
               "status_counts": dict(Counter(statuses)), "order_reversals": reversals}
    return {"source": {"recipient": next(iter(contacts), None),
                       "time_semantics": "OCR 上下文时间，非逐条精确发送时间"},
            "summary": summary, "messages": messages, "audit": audit,
            "independent": {"a_references": unlinked_a, "b_records": independent},
            "partial_b": partial}


def read_folder(path, reverse=False):
    root = Path(path)
    if not root.is_dir():
        raise ValueError(f"目录不存在 {root}")
    def natural(p):
        return [int(s) if s.isdecimal() else s.casefold() for s in re.split(r"(\d+)", p.as_posix())]
    paths = sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".json"),
                   key=natural, reverse=reverse)
    data, names = [], []
    for p in paths:
        try:
            r = json.loads(p.read_text(encoding="utf-8-sig"))
            if not (isinstance(r, dict) and isinstance(r.get("source"), dict) and r["source"].get("file_name")
                    and isinstance(r.get("messages"), list) and all(isinstance(m, dict) for m in r["messages"])
                    and isinstance(r.get("time_separators") or [], list)
                    and all(isinstance(m, dict) for m in r.get("time_separators") or [])):
                raise ValueError("期望一个含 source.file_name、messages 的 OCR 对象")
        except (ValueError, OSError) as exc:
            raise ValueError(f"{p} 读取失败，{exc}") from exc
        data.append(r)
        names.append(p.relative_to(root).as_posix())
    return data, names


def merge_folders(a_dir, b_dir, reverse_a=False, require_separator=False):
    a, an = read_folder(a_dir, reverse_a)
    b, bn = read_folder(b_dir)
    return reconcile_chat_messages(a, b, names_a=an, names_b=bn, require_separator=require_separator)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("A", type=Path)
    cli.add_argument("B", type=Path)
    cli.add_argument("-o", "--output", type=Path, default=Path("result.json"))
    cli.add_argument("--reverse-a", action="store_true", help="长图文件名从新到旧时按逆序读取")
    cli.add_argument("--require-separator", action="store_true", help="仅用有完整日期和时分的分隔符佐证的时间")
    args = cli.parse_args()
    a, b, dest = args.A.resolve(), args.B.resolve(), args.output.resolve()
    if a.is_relative_to(b) or b.is_relative_to(a):
        cli.error("A 和 B 需要是两个互不包含的目录")
    if dest.is_relative_to(a) or dest.is_relative_to(b):
        cli.error("输出文件请放在 A、B 目录外")
    try:
        result = merge_folders(a, b, args.reverse_a, args.require_separator)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
