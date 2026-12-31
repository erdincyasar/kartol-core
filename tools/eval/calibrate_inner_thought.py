#!/usr/bin/env python3
"""Reproducible calibration & evaluation harness for Phase 22 Step 1 (`inner_thought.rs`).

Evaluates the exact pure-Rust 384D signed feature-hash + lead-overlap hybrid formula
used in `src/cognition/inner_thought.rs` (`ClaimFingerprint::hybrid_similarity`):
    score = 0.55 * cos384(lead_260) + 0.30 * cos384(full) + 0.15 * overlap(lead_stems)

Usage:
    python3 tools/eval/calibrate_inner_thought.py \
        --input /home/kartol/.local/state/kartol/insights.jsonl \
        --threshold 0.40

Explicit methodology disclosure:
  1. Development/selection set (in-sample): 30 consecutive real utterances (`[-30:]`,
     6 manually labeled semantic clusters: A/B/D share topic PHYSICS, E/F share topic
     ENDOGENOUS_BUG, C is NEW_YEAR; 24 repeat turns + 6 first-time turns; 84 positive
     repeat pairs + 100 hard same-topic different-claim negative pairs). Threshold
     `0.40` was chosen on this set to achieve 0.0% hard same-topic false suppression.
  2. Broader cross-domain evaluation set: last 150 real utterances (`[-150:]`), tagged
     into 6 domains (`BIST`, `PHYSICS`, `ENDOGENOUS_BUG`, `CRYPTO`, `SYSTEM`, `OTHER`)
     to measure cross-domain false-positive rate across thousands of negative pairs.
  3. This pure-stdlib script is separate from the small deterministic Rust unit test
     (`5` positive + `3` hard-negative pairs in `src/cognition/inner_thought.rs`).
"""

import argparse
import json
import math
import sys
from collections import Counter

STOPWORDS = {
    "bir", "bu", "ve", "ile", "icin", "daha", "cok", "ama", "degil", "gibi", "olan", "olarak",
    "olara", "kadar", "sonra", "once", "senin", "benim", "beni", "erdin", "gerce", "sadec",
    "ancak", "cunku", "yine", "hala", "var", "yok", "oldu", "olur", "oluyo", "sey", "ben", "sen",
    "biz", "hem", "burad", "bunun", "bunu", "boyle", "sekli", "kendi", "uzeri", "hakli", "bence",
    "simdi", "zaten", "aslin", "tamam",
}
TR_MAP = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def fnv1a64(b: bytes) -> int:
    h = 0xCBF29CE484222325
    for x in b:
        h ^= x
        h = (h * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def splitmix64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def norm_stem(w: str) -> str:
    w = w.lower().replace("\u0307", "").translate(TR_MAP)
    return w[:5] if len(w) > 5 else w


def tokenize_stems(s: str, max_chars: int = None):
    if max_chars is not None:
        s = s[:max_chars]
    out, cur = [], []
    for ch in s.lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                raw = "".join(cur)
                if len(raw) >= 3:
                    st = norm_stem(raw)
                    if len(st) >= 3 and st not in STOPWORDS:
                        out.append(st)
                cur = []
    if cur:
        raw = "".join(cur)
        if len(raw) >= 3:
            st = norm_stem(raw)
            if len(st) >= 3 and st not in STOPWORDS:
                out.append(st)
    return out


def vec384(stems):
    v = [0.0] * 384
    seen = {}
    for w in stems:
        c = seen.get(w, 0) + 1
        seen[w] = c
        if c > 3:
            continue
        h = splitmix64(fnv1a64(w.encode("utf-8")))
        v[(h >> 32) % 384] += 1.0 if (h & 1) else -1.0
        v[(h >> 16) % 384] += 1.0 if (h & 2) else -1.0
    for i in range(len(stems) - 1):
        bg = (stems[i] + "_" + stems[i + 1]).encode("utf-8")
        h = splitmix64(fnv1a64(bg) ^ 0x123456789ABCDEF0)
        v[(h >> 32) % 384] += 1.8 if (h & 1) else -1.8
        v[(h >> 16) % 384] += 1.8 if (h & 2) else -1.8
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm > 1e-6 else v


def fingerprint(text: str):
    st_full = tokenize_stems(text)
    st_lead = tokenize_stems(text, 260)
    uniq_lead = sorted(set(fnv1a64(w.encode("utf-8")) for w in st_lead))[:32]
    return (set(uniq_lead), vec384(st_full), vec384(st_lead))


def hybrid_sim(fa, fb) -> float:
    sa, vfa, vla = fa
    sb, vfb, vlb = fb
    cos_l = sum(x * y for x, y in zip(vla, vlb))
    cos_f = sum(x * y for x, y in zip(vfa, vfb))
    min_len = min(len(sa), len(sb))
    ov = (len(sa & sb) / min_len) if min_len > 0 else 0.0
    return 0.55 * cos_l + 0.30 * cos_f + 0.15 * ov


def domain_of(txt: str) -> str:
    tl = txt.lower()
    if any(k in tl for k in ["btcusdt", "btc ", "bitcoin", "futures", "preflight", "trading-core"]):
        return "CRYPTO"
    if any(k in tl for k in ["bist", "asels", "tuprs", "garan", "thyao", "taner", "xu100"]):
        return "BIST"
    if any(k in tl for k in ["dekoherans", "üst üste binme", "deterministik", "ışık hızı", "zaman"]):
        return "PHYSICS"
    if any(k in tl for k in ["endojen", "turn_state", "sıra yok", "human_in_room", "coala"]):
        return "ENDOGENOUS_BUG"
    if any(k in tl for k in ["nvme", "kernelstub", "disk", "vram", "gpu", "cpu"]):
        return "SYSTEM"
    return "OTHER"


def main():
    ap = argparse.ArgumentParser(description="Reproducible Phase 22 Step 1 similarity calibration")
    ap.add_argument("--input", default="/home/kartol/.local/state/kartol/insights.jsonl")
    ap.add_argument("--threshold", type=float, default=0.40)
    args = ap.parse_args()

    msgs = []
    with open(args.input, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("from") == "kartol" and d.get("text"):
                msgs.append((d.get("t_ms", 0), d["text"].strip()))

    print(f"Source file: {args.input}")
    print(f"Total real Kartol utterances: {len(msgs)}")
    print(f"Threshold evaluated: {args.threshold:.2f} (in-sample selected on 30-msg dev set)")

    # 1. Broad cross-domain negative evaluation on last 150 utterances
    window = msgs[-150:]
    feats_w = [fingerprint(t) for _, t in window]
    doms_w = [domain_of(t) for _, t in window]
    print(f"\n[1] Broad Cross-Domain Negative Set (last {len(window)} utterances)")
    print("    Domain counts:", dict(Counter(doms_w)))
    cross_total = 0
    cross_fp = 0
    for i in range(len(window)):
        for j in range(i + 1, len(window)):
            if doms_w[i] != doms_w[j] and doms_w[i] != "OTHER" and doms_w[j] != "OTHER":
                cross_total += 1
                if hybrid_sim(feats_w[i], feats_w[j]) >= args.threshold:
                    cross_fp += 1
    print(f"    Cross-domain negative pairs: {cross_total}")
    print(f"    False Positives (FP): {cross_fp}/{cross_total} ({100.0 * cross_fp / max(1, cross_total):.3f}%)")

    # 2. Labeled 30-message development set (indices 725..754 when available)
    if len(msgs) >= 755:
        clusters = {
            "A": [725, 726, 727, 728, 729, 730, 731, 733, 734, 736, 737],
            "B": [732, 735, 740],
            "C": [738, 739, 741],
            "D": [742, 743, 744],
            "E": [745, 746, 747, 748, 749],
            "F": [750, 751, 752, 753, 754],
        }
        idx_to_c = {i: c for c, idxs in clusters.items() for i in idxs}
        first_of = {min(idxs) for idxs in clusters.values()}
        same_topic_groups = [{"A", "B", "D"}, {"E", "F"}]
        idxs = sorted(idx_to_c.keys())
        f30 = {i: fingerprint(msgs[i][1]) for i in idxs}

        # Pairwise metrics
        tp = fn = fp = tn = h_total = h_fp = 0
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i, j = idxs[a], idxs[b]
                sim = hybrid_sim(f30[i], f30[j])
                pred = sim >= args.threshold
                if idx_to_c[i] == idx_to_c[j]:
                    if pred: tp += 1
                    else: fn += 1
                else:
                    if pred: fp += 1
                    else: tn += 1
                    if any(idx_to_c[i] in g and idx_to_c[j] in g for g in same_topic_groups):
                        h_total += 1
                        if pred: h_fp += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print("\n[2] Labeled 30-Message Pairwise Set (indices 725..754, 6 clusters, IN-SAMPLE)")
        print(f"    Positive repeat pairs: {tp + fn} | Negative pairs: {fp + tn} (Hard same-topic neg: {h_total})")
        print(f"    TP={tp} FN={fn} (FN rate={100.0*fn/(tp+fn):.1f}%) | FP={fp} TN={tn} (FP rate={100.0*fp/(fp+tn):.2f}%)")
        print(f"    Hard same-topic different-claim FP: {h_fp}/{h_total} ({100.0*h_fp/max(1,h_total):.2f}%)")
        print(f"    Precision={prec:.3f} | Recall={rec:.3f} | F1={f1:.3f}")

        # Chronological streaming replay
        expressed = []
        s_tp = s_fn = s_fp = s_tn = 0
        for i in idxs:
            is_rep = i not in first_of
            best = max((hybrid_sim(f30[i], e) for e in expressed), default=0.0)
            blocked = best >= args.threshold
            if is_rep:
                if blocked: s_tp += 1
                else: s_fn += 1; expressed.append(f30[i])
            else:
                if blocked: s_fp += 1
                else: s_tn += 1; expressed.append(f30[i])
        s_prec = s_tp / (s_tp + s_fp) if (s_tp + s_fp) else 0.0
        s_rec = s_tp / (s_tp + s_fn) if (s_tp + s_fn) else 0.0
        print("\n[3] Chronological 30-Message Stream Replay (24 repeats + 6 new claims, IN-SAMPLE)")
        print(f"    TP={s_tp}/24 FN={s_fn}/24 ({100.0*s_fn/24:.1f}%) | FP={s_fp}/6 TN={s_tn}/6 ({100.0*s_fp/6:.1f}%)")
        print(f"    Precision={s_prec:.3f} | Recall={s_rec:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
