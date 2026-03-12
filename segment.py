"""
Frequent Substring Segmentation

Given a long string, partition it into segments where each segment is chosen
to be a frequently occurring substring, maximizing coverage and segment quality.

Algorithm:
  1. Count substring frequencies using pruned sliding window
  2. Build a Trie from frequent substrings for efficient matching
  3. Use DP to find optimal segmentation maximizing Σ(freq * length^α)
  4. Reconstruct and analyze the result

The scoring function `freq * length^α` (α=2 by default) quadratically rewards
longer matches, so a length-8 pattern appearing 10 times (score=640) beats
a length-2 pattern appearing 30 times (score=120), producing more meaningful
and structurally informative segments.

Complexity: O(n * L) time for DP, O(n * L) for counting (with pruning)
  where n = string length, L = effective max repeated substring length
"""

from collections import Counter, defaultdict
import argparse
import sys
import time


# ---------------------------------------------------------------------------
# Trie for efficient DP matching
# ---------------------------------------------------------------------------

class TrieNode:
    __slots__ = ['children', 'freq', 'is_end']

    def __init__(self):
        self.children = {}
        self.freq = 0
        self.is_end = False


def build_trie(freq_dict):
    """Build a trie from a {substring: frequency} dictionary."""
    root = TrieNode()
    for substr, freq in freq_dict.items():
        node = root
        for ch in substr:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True
        node.freq = freq
    return root


# ---------------------------------------------------------------------------
# Substring frequency counting (with pruning)
# ---------------------------------------------------------------------------

def count_substring_frequencies(s, min_len=2, max_len=50, min_freq=2):
    """
    Count occurrences of all substrings in [min_len, max_len] that appear
    at least min_freq times.

    Pruning: once no frequent substrings exist at length L, all longer
    substrings are guaranteed infrequent too, so we stop early.
    """
    n = len(s)
    freq = {}

    for length in range(min_len, min(max_len, n) + 1):
        count = Counter()
        for i in range(n - length + 1):
            count[s[i:i + length]] += 1

        current = {k: v for k, v in count.items() if v >= min_freq}
        freq.update(current)

        if not current:
            break

    return freq


# ---------------------------------------------------------------------------
# DP-based optimal segmentation
# ---------------------------------------------------------------------------

def optimal_segmentation(s, min_len=2, max_len=50, min_freq=2, alpha=2.0):
    """
    Partition *s* into segments that maximize total score.

    Score for a multi-char frequent segment: freq * length^α
    Score for a single-char fallback segment:  1

    The α exponent (default 2.0) controls how strongly the algorithm favors
    longer substrings over shorter but more frequent ones:
      α=1.0  — linear: many short high-freq segments may dominate
      α=2.0  — quadratic: strongly prefers longer meaningful patterns
      α>2.0  — even more aggressive preference for long patterns

    Returns (segments, freq_dict).
    """
    n = len(s)
    if n == 0:
        return [], {}

    freq = count_substring_frequencies(s, min_len, max_len, min_freq)
    trie = build_trie(freq)

    # DP arrays
    dp = [0.0] * (n + 1)
    back = list(range(-1, n))

    for i in range(1, n + 1):
        dp[i] = dp[i - 1] + 1
        back[i] = i - 1

    # Forward trie walk: for each start position j, walk the trie to find
    # all frequent substrings starting at j and update dp at their end.
    for j in range(n):
        node = trie
        for k in range(j, min(j + max_len, n)):
            ch = s[k]
            if ch not in node.children:
                break
            node = node.children[ch]
            length = k - j + 1
            if node.is_end and length >= min_len:
                end = k + 1
                score = node.freq * (length ** alpha)
                if dp[j] + score > dp[end]:
                    dp[end] = dp[j] + score
                    back[end] = j

    # Reconstruct
    segments = []
    pos = n
    while pos > 0:
        start = back[pos]
        segments.append(s[start:pos])
        pos = start
    segments.reverse()

    return segments, freq


# ---------------------------------------------------------------------------
# Analysis and formatting
# ---------------------------------------------------------------------------

def analyze(s, segments, freq):
    """Compute statistics about the segmentation."""
    n = len(s)

    group_positions = defaultdict(list)
    for idx, seg in enumerate(segments):
        group_positions[seg].append(idx)

    groups = []
    for seg, positions in group_positions.items():
        f = freq.get(seg, 1)
        coverage = len(seg) * len(positions)
        groups.append({
            'segment': seg,
            'length': len(seg),
            'count_in_partition': len(positions),
            'global_freq': f,
            'coverage': coverage,
            'coverage_pct': coverage / n * 100,
        })

    groups.sort(key=lambda g: g['coverage'], reverse=True)

    total_chars = sum(len(seg) for seg in segments)
    multi_chars = sum(len(seg) for seg in segments if len(seg) > 1)

    return {
        'groups': groups,
        'total_segments': len(segments),
        'unique_segments': len(group_positions),
        'total_coverage': total_chars / n * 100 if n else 0,
        'multi_char_coverage': multi_chars / n * 100 if n else 0,
        'string_length': n,
    }


def print_report(s, segments, freq, top_k=15):
    """Pretty-print the segmentation report."""
    stats = analyze(s, segments, freq)
    W = 72

    print("=" * W)
    print("  FREQUENT SUBSTRING SEGMENTATION REPORT")
    print("=" * W)

    print(f"\n  Original string length: {stats['string_length']}")
    preview = s if len(s) <= 80 else s[:77] + "..."
    print(f"  Preview: {preview}")

    # --- Top frequent substrings in the whole string (ranked by freq*len) ---
    if freq:
        ranked = sorted(freq.items(), key=lambda kv: kv[1] * len(kv[0]), reverse=True)
        print(f"\n{'─' * W}")
        print("  Top frequent substrings (by freq × length):")
        print(f"  {'Substring':<36} {'Len':>4} {'Freq':>5} {'f×L':>7}")
        print(f"  {'─' * 56}")
        for sub, f in ranked[:top_k]:
            d = repr(sub) if len(repr(sub)) <= 34 else repr(sub)[:31] + "..."
            print(f"  {d:<36} {len(sub):>4} {f:>5} {f * len(sub):>7}")

    # --- Segmentation groups table ---
    print(f"\n{'─' * W}")
    print("  Segmentation groups (how the string is partitioned):")
    header = f"  {'Segment':<32} {'Len':>4} {'#Seg':>5} {'Freq':>6} {'Cover%':>8}"
    print(header)
    print(f"  {'─' * 59}")

    for g in stats['groups']:
        seg_display = repr(g['segment'])
        if len(seg_display) > 30:
            seg_display = seg_display[:27] + "..."
        print(
            f"  {seg_display:<32} {g['length']:>4} "
            f"{g['count_in_partition']:>5} {g['global_freq']:>6} "
            f"{g['coverage_pct']:>7.1f}%"
        )

    # Summary
    print(f"{'─' * W}")
    print(f"  Total segments :  {stats['total_segments']}")
    print(f"  Unique segments:  {stats['unique_segments']}")
    print(f"  Full coverage  :  {stats['total_coverage']:.1f}%")
    print(f"  Multi-char cov.:  {stats['multi_char_coverage']:.1f}%")

    # Segmented view (truncated for long strings)
    print(f"\n{'─' * W}")
    print("  Segmented view:")
    seg_view = " | ".join(segments)
    if len(seg_view) > 500:
        parts_head = " | ".join(segments[:15])
        parts_tail = " | ".join(segments[-10:])
        print(f"  {parts_head}")
        print(f"  ... ({stats['total_segments'] - 25} more segments) ...")
        print(f"  {parts_tail}")
    else:
        print(f"  {seg_view}")

    print("=" * W)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Segment a string into frequently occurring substrings."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument('-s', '--string', type=str, help='Input string')
    group.add_argument('-f', '--file', type=str, help='Read string from file')

    parser.add_argument('--min-len', type=int, default=2,
                        help='Minimum segment length (default: 2)')
    parser.add_argument('--max-len', type=int, default=50,
                        help='Maximum segment length (default: 50)')
    parser.add_argument('--min-freq', type=int, default=2,
                        help='Minimum substring frequency (default: 2)')
    parser.add_argument('--alpha', type=float, default=2.0,
                        help='Length exponent in scoring: freq*len^α '
                             '(default: 2.0, higher=prefer longer patterns)')
    parser.add_argument('--demo', action='store_true',
                        help='Run built-in demo examples')

    args = parser.parse_args()

    if args.demo:
        run_demos()
        return

    if args.file:
        with open(args.file, 'r', encoding='utf-8') as fh:
            s = fh.read().strip()
    elif args.string:
        s = args.string
    else:
        print("Reading from stdin (Ctrl+D / Ctrl+Z to end)...")
        s = sys.stdin.read().strip()

    if not s:
        print("Error: empty input.")
        sys.exit(1)

    t0 = time.perf_counter()
    segments, freq = optimal_segmentation(
        s, min_len=args.min_len, max_len=args.max_len,
        min_freq=args.min_freq, alpha=args.alpha,
    )
    elapsed = time.perf_counter() - t0

    print_report(s, segments, freq)
    print(f"\n  Completed in {elapsed:.3f}s\n")


def run_demos():
    """Run built-in demo examples to showcase the algorithm."""

    demos = [
        (
            "Simple repeating pattern",
            "abcabcdefabcghiabcdefabcjklabcdef",
            {},
        ),
        (
            "DNA motifs",
            "ATCGATCGCCATCGATCGAAATCGATCGCCATCG"
            "TTGCAATCGATCGCCATCGATCGAATTGCAATCG"
            "ATCGCCATCGATCGAAATCGATCGCC",
            {},
        ),
        (
            "Log-like repeated tokens",
            "[INFO] request /api/user 200 "
            "[ERROR] request /api/data 500 "
            "[INFO] request /api/user 200 "
            "[WARN] timeout /api/user 408 "
            "[INFO] request /api/data 200 "
            "[ERROR] request /api/user 500 "
            "[INFO] request /api/data 200 "
            "[WARN] timeout /api/data 408 ",
            {},
        ),
        (
            "Binary with mixed periods",
            "01101001011010010110100101101001"
            "1100110011001100"
            "01101001011010010110100101101001",
            {'max_len': 20},
        ),
        (
            "Natural language repetition",
            "the cat sat on the mat and the dog sat on the log "
            "while the cat sat on the mat and the bird sat on "
            "the mat near the dog sat on the log",
            {},
        ),
    ]

    for title, s, kwargs in demos:
        print(f"\n{'#' * 72}")
        print(f"  DEMO: {title}")
        print(f"{'#' * 72}")
        segments, freq = optimal_segmentation(s, **kwargs)
        print_report(s, segments, freq)
        print()


if __name__ == "__main__":
    main()
