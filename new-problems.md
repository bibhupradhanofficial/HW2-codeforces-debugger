# New Codeforces Test Problems

Ready-to-paste snippets for the **"Run Your Own Codeforces Problem (Live LLM)"** cell in [`hw2_debugger.ipynb`](hw2_debugger.ipynb) (each uses a distinct `thread_id` so SQLite checkpoints do not collide).

---

## 1. Greedy Interval Scheduling Trap *(Passes Samples, Hidden Bug Caught by Stress-Test)*

The buggy code sorts intervals by **length** instead of **end time**. Both samples pass, so the agent must build the generator + brute-force oracle to uncover the counterexample.

```python
custom_problem = """
You are given n intervals [l_i, r_i] (1 <= n <= 10^5, 0 <= l_i < r_i <= 10^9).
Two intervals [l_a, r_a] and [l_b, r_b] are compatible if r_a <= l_b or r_b <= l_a.
Print the maximum number of pairwise compatible intervals you can select.

Input:
Line 1: integer n
Next n lines: two integers l_i and r_i

Output:
Single integer: maximum number of non-overlapping intervals.
""".strip()

custom_code = """
n = int(input())
intervals = [tuple(map(int, input().split())) for _ in range(n)]
intervals.sort(key=lambda x: (x[1] - x[0], x[0]))
count = 0
last_end = -1
for l, r in intervals:
    if l >= last_end:
        count += 1
        last_end = r
print(count)
""".strip()

custom_samples = [
    {"name": "sample_1", "stdin": "3\n1 3\n2 4\n3 5\n", "expected": "2\n"},
    {"name": "sample_2", "stdin": "4\n1 2\n2 3\n3 4\n1 4\n", "expected": "3\n"},
]

custom_graph = build_debugger_graph(llm=get_llm())
custom_cfg = {"configurable": {"thread_id": "custom-cf-001"}, "recursion_limit": 65}
custom_state = make_initial_state(custom_problem, custom_code, "python", custom_samples)
for chunk in custom_graph.stream(custom_state, custom_cfg, stream_mode="updates"):
    for node, upd in chunk.items():
        _print_stream_update(node, upd)
display(Markdown(custom_graph.get_state(custom_cfg).values["final_report_markdown"]))
```

---

## 2. Minimum Coin Change *(No Samples Provided — Autonomous Stress-Test + Repair)*

`custom_samples = []`, so the agent skips sample testing, extracts constraints, generates edge + random coin sets, and uses a brute-force oracle to expose why greedy fails (e.g., coins `[1, 3, 4]` for `S = 6`, or `[2, 5]` for `S = 6`).

```python
custom_problem = """
You are given n distinct coin denominations c_1, c_2, ..., c_n and a target sum S
(1 <= n <= 20, 1 <= c_i <= 1000, 0 <= S <= 1000).
Each denomination can be used an unlimited number of times.
Print the minimum number of coins required to form sum S, or -1 if impossible.

Input:
Line 1: two integers n and S
Line 2: n space-separated distinct integers c_1 .. c_n

Output:
Single integer: minimum number of coins, or -1.
""".strip()

custom_code = """
n, s = map(int, input().split())
coins = sorted(map(int, input().split()), reverse=True)
count = 0
for c in coins:
    if s >= c:
        take = s // c
        count += take
        s -= take * c
print(count if s == 0 else -1)
""".strip()

custom_samples = []

custom_graph = build_debugger_graph(llm=get_llm())
custom_cfg = {"configurable": {"thread_id": "custom-cf-002"}, "recursion_limit": 65}
custom_state = make_initial_state(custom_problem, custom_code, "python", custom_samples)
for chunk in custom_graph.stream(custom_state, custom_cfg, stream_mode="updates"):
    for node, upd in chunk.items():
        _print_stream_update(node, upd)
display(Markdown(custom_graph.get_state(custom_cfg).values["final_report_markdown"]))
```

---

## 3. Maximum Non-Empty Subarray Sum *(Fails Sample #2 — All-Negative Kadane Bug)*

Sample 1 passes, while Sample 2 exposes `best = 0` returning `0` instead of `-2` when every array element is negative.

```python
custom_problem = """
You are given an integer n (1 <= n <= 10^5) and an array of n integers a_1, ..., a_n
(-10^9 <= a_i <= 10^9).
Find the maximum possible sum of a non-empty contiguous subarray.

Input:
Line 1: integer n
Line 2: n space-separated integers a_1 .. a_n

Output:
Single integer: maximum sum of a non-empty contiguous subarray.
""".strip()

custom_code = """
n = int(input())
arr = list(map(int, input().split()))
cur = 0
best = 0
for x in arr:
    cur = max(0, cur + x)
    best = max(best, cur)
print(best)
""".strip()

custom_samples = [
    {"name": "sample_1", "stdin": "5\n-2 1 -3 4 -1\n", "expected": "4\n"},
    {"name": "sample_2_all_negative", "stdin": "3\n-5 -2 -8\n", "expected": "-2\n"},
]

custom_graph = build_debugger_graph(llm=get_llm())
custom_cfg = {"configurable": {"thread_id": "custom-cf-003"}, "recursion_limit": 65}
custom_state = make_initial_state(custom_problem, custom_code, "python", custom_samples)
for chunk in custom_graph.stream(custom_state, custom_cfg, stream_mode="updates"):
    for node, upd in chunk.items():
        _print_stream_update(node, upd)
display(Markdown(custom_graph.get_state(custom_cfg).values["final_report_markdown"]))
```

---

## 4. Longest Strictly Increasing Subsequence *(Passes Samples, Contiguous-Reset Bug Caught by Stress-Test)*

The buggy code only tracks **contiguous** increasing segments and resets on any drop. Both samples happen to achieve their optimal LIS contiguously, so only stress testing catches the bug.

```python
custom_problem = """
You are given an integer n (1 <= n <= 1000) and an array of n integers a_1, ..., a_n
(-10^9 <= a_i <= 10^9).
Print the length of the longest strictly increasing subsequence (elements do not have to be contiguous).

Input:
Line 1: integer n
Line 2: n space-separated integers a_1 .. a_n

Output:
Single integer: length of the longest strictly increasing subsequence.
""".strip()

custom_code = """
n = int(input())
arr = list(map(int, input().split()))
best = 1
cur = 1
for i in range(1, n):
    if arr[i] > arr[i - 1]:
        cur += 1
    else:
        cur = 1
    best = max(best, cur)
print(best)
""".strip()

custom_samples = [
    {"name": "sample_1", "stdin": "4\n1 2 3 2\n", "expected": "3\n"},
    {"name": "sample_2", "stdin": "5\n5 1 2 3 4\n", "expected": "4\n"},
]

custom_graph = build_debugger_graph(llm=get_llm())
custom_cfg = {"configurable": {"thread_id": "custom-cf-004"}, "recursion_limit": 65}
custom_state = make_initial_state(custom_problem, custom_code, "python", custom_samples)
for chunk in custom_graph.stream(custom_state, custom_cfg, stream_mode="updates"):
    for node, upd in chunk.items():
        _print_stream_update(node, upd)
display(Markdown(custom_graph.get_state(custom_cfg).values["final_report_markdown"]))
```

---

## 5. Lower Bound Index *(No Samples Provided — Missing Not-Found Check)*

`custom_samples = []`. The binary search always prints `lo` even when every element in the array is strictly smaller than `x`, instead of printing `-1`.

```python
custom_problem = """
You are given an integer n (1 <= n <= 10^5), an integer target x, and a non-decreasing
array of n integers a_0, a_1, ..., a_{n-1} (-10^9 <= a_i, x <= 10^9).
Print the smallest 0-based index i such that a_i >= x, or -1 if no such index exists.

Input:
Line 1: two integers n and x
Line 2: n space-separated integers in non-decreasing order

Output:
Single integer: smallest 0-based index i with a_i >= x, or -1.
""".strip()

custom_code = """
n, x = map(int, input().split())
arr = list(map(int, input().split()))
lo, hi = 0, n - 1
while lo < hi:
    mid = (lo + hi) // 2
    if arr[mid] >= x:
        hi = mid
    else:
        lo = mid + 1
print(lo)
""".strip()

custom_samples = []

custom_graph = build_debugger_graph(llm=get_llm())
custom_cfg = {"configurable": {"thread_id": "custom-cf-005"}, "recursion_limit": 65}
custom_state = make_initial_state(custom_problem, custom_code, "python", custom_samples)
for chunk in custom_graph.stream(custom_state, custom_cfg, stream_mode="updates"):
    for node, upd in chunk.items():
        _print_stream_update(node, upd)
display(Markdown(custom_graph.get_state(custom_cfg).values["final_report_markdown"]))
```

---

## 6. Minimum Train Platforms *(Passes Samples, Sweep-Line Tie-Breaking Bug)*

Closed intervals `[l_i, r_i]` share a conflict if one arrives at the exact time another departs (`l_b == r_a`). The samples have distinct endpoints and pass, while the stress test exposes the wrong event sort order `(-1 before +1)`.

```python
custom_problem = """
You are given n trains (1 <= n <= 10^5). Train i occupies a platform during the closed
interval [l_i, r_i] (0 <= l_i < r_i <= 10^9).
Two trains conflict if their closed intervals share at least one point in time (including endpoints).
Print the minimum number of platforms required so no two conflicting trains share a platform.

Input:
Line 1: integer n
Next n lines: two integers l_i and r_i

Output:
Single integer: minimum number of platforms needed.
""".strip()

custom_code = """
n = int(input())
events = []
for _ in range(n):
    l, r = map(int, input().split())
    events.append((l, 1))
    events.append((r, -1))
events.sort()
cur = 0
best = 0
for _, delta in events:
    cur += delta
    best = max(best, cur)
print(best)
""".strip()

custom_samples = [
    {"name": "sample_1", "stdin": "3\n1 4\n2 5\n6 8\n", "expected": "2\n"},
    {"name": "sample_2", "stdin": "2\n1 3\n4 6\n", "expected": "1\n"},
]

custom_graph = build_debugger_graph(llm=get_llm())
custom_cfg = {"configurable": {"thread_id": "custom-cf-006"}, "recursion_limit": 65}
custom_state = make_initial_state(custom_problem, custom_code, "python", custom_samples)
for chunk in custom_graph.stream(custom_state, custom_cfg, stream_mode="updates"):
    for node, upd in chunk.items():
        _print_stream_update(node, upd)
display(Markdown(custom_graph.get_state(custom_cfg).values["final_report_markdown"]))
```

---

## 7. Count Subarrays With Sum K *(Fails Sample #2 — Sliding Window With Negatives)*

The sliding window assumes adding elements only increases the sum and shrinking only decreases it, which fails as soon as negative numbers or zeros appear.

```python
custom_problem = """
You are given an integer n (1 <= n <= 10^5), an integer target k (-10^9 <= k <= 10^9),
and an array of n integers a_1, ..., a_n (-10^4 <= a_i <= 10^4).
Print the total number of non-empty contiguous subarrays whose sum equals k.

Input:
Line 1: two integers n and k
Line 2: n space-separated integers a_1 .. a_n

Output:
Single integer: number of contiguous subarrays with sum equal to k.
""".strip()

custom_code = """
n, k = map(int, input().split())
arr = list(map(int, input().split()))
l = 0
cur = 0
ans = 0
for r, x in enumerate(arr):
    cur += x
    while l <= r and cur > k:
        cur -= arr[l]
        l += 1
    if l <= r and cur == k:
        ans += 1
print(ans)
""".strip()

custom_samples = [
    {"name": "sample_1", "stdin": "3 2\n1 1 1\n", "expected": "2\n"},
    {"name": "sample_2_negatives", "stdin": "3 0\n1 -1 0\n", "expected": "3\n"},
]

custom_graph = build_debugger_graph(llm=get_llm())
custom_cfg = {"configurable": {"thread_id": "custom-cf-007"}, "recursion_limit": 65}
custom_state = make_initial_state(custom_problem, custom_code, "python", custom_samples)
for chunk in custom_graph.stream(custom_state, custom_cfg, stream_mode="updates"):
    for node, upd in chunk.items():
        _print_stream_update(node, upd)
display(Markdown(custom_graph.get_state(custom_cfg).values["final_report_markdown"]))
```

---

## 8. Two-Sum With Distinct Indices *(No Samples Provided — Self-Pairing Hash Set Bug)*

`custom_samples = []`. Inserting `x` into `seen` before checking `(target - x) in seen` causes an element to pair with itself when `2 * x == target`.

```python
custom_problem = """
You are given an integer n (1 <= n <= 10^5), a target integer T (-10^9 <= T <= 10^9),
and an array of n integers a_1, ..., a_n (-10^9 <= a_i <= 10^9).
Print YES if there exist two distinct indices i != j (1 <= i, j <= n) such that
a_i + a_j = T, and NO otherwise.

Input:
Line 1: two integers n and T
Line 2: n space-separated integers a_1 .. a_n

Output:
Single line: YES or NO.
""".strip()

custom_code = """
n, target = map(int, input().split())
arr = list(map(int, input().split()))
seen = set()
found = False
for x in arr:
    seen.add(x)
    if (target - x) in seen:
        found = True
        break
print("YES" if found else "NO")
""".strip()

custom_samples = []

custom_graph = build_debugger_graph(llm=get_llm())
custom_cfg = {"configurable": {"thread_id": "custom-cf-008"}, "recursion_limit": 65}
custom_state = make_initial_state(custom_problem, custom_code, "python", custom_samples)
for chunk in custom_graph.stream(custom_state, custom_cfg, stream_mode="updates"):
    for node, upd in chunk.items():
        _print_stream_update(node, upd)
display(Markdown(custom_graph.get_state(custom_cfg).values["final_report_markdown"]))
```
