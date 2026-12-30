"""Built-in Codeforces-style test scenarios for the HW2 Debugger Agent."""

from __future__ import annotations

SAMPLE_CASES: dict[str, dict] = {
    "failing_sample": {
        "title": "Codeforces-style: Max Non-Adjacent Sum (Fails Sample)",
        "language": "python",
        "problem_statement": (
            "Given an integer n (1 <= n <= 10^5) and an array a of n non-negative integers, "
            "print the maximum sum of elements you can pick such that no two picked elements are adjacent.\n\n"
            "Input:\n"
            "Line 1: integer n\n"
            "Line 2: n space-separated integers a_1 .. a_n\n\n"
            "Output:\n"
            "Single integer: maximum non-adjacent sum."
        ),
        "buggy_code": (
            "n = int(input())\n"
            "nums = list(map(int, input().split()))\n"
            "dp = [0] * n\n"
            "dp[0] = nums[0]\n"
            "dp[1] = max(nums[0], nums[1])\n"
            "for i in range(2, n):\n"
            "    dp[i] = max(dp[i - 1], dp[i - 2] + nums[i])\n"
            "print(dp[n - 1])\n"
        ),
        "sample_tests": [
            {"name": "sample_1", "stdin": "4\n1 2 3 1\n", "expected": "4\n"},
            {"name": "sample_2_single", "stdin": "1\n100\n", "expected": "100\n"},
        ],
    },
    "hidden_bug_passing_samples": {
        "title": "Codeforces-style: 0/1 Knapsack (Passes Samples, Hidden Bug Caught by Stress Test)",
        "language": "python",
        "problem_statement": (
            "You are given n items and a knapsack of capacity W. "
            "Each item i has weight w_i and value v_i, and can be selected at most once.\n"
            "Print the maximum total value whose total weight does not exceed W.\n\n"
            "Input:\n"
            "Line 1: two integers n and W (1 <= n <= 100, 1 <= W <= 1000)\n"
            "Next n lines: two integers w_i and v_i (1 <= w_i <= W, 1 <= v_i <= 10^6)\n\n"
            "Output:\n"
            "Single integer: maximum achievable value."
        ),
        "buggy_code": (
            "n, cap = map(int, input().split())\n"
            "items = [tuple(map(int, input().split())) for _ in range(n)]\n"
            "dp = [0] * (cap + 1)\n"
            "for w, v in items:\n"
            "    for c in range(w, cap + 1):\n"
            "        dp[c] = max(dp[c], dp[c - w] + v)\n"
            "print(dp[cap])\n"
        ),
        # All three samples happen to pass even with the upward-loop reuse bug!
        "sample_tests": [
            {"name": "sample_1", "stdin": "2 5\n2 4\n3 5\n", "expected": "9\n"},
            {"name": "sample_2", "stdin": "2 3\n2 4\n3 5\n", "expected": "5\n"},
        ],
    },
    "no_samples": {
        "title": "Codeforces-style: Rotated Sorted Search (No Samples Provided)",
        "language": "python",
        "problem_statement": (
            "You are given an integer n (1 <= n <= 10^5), a target integer x, and a strictly increasing "
            "array of n distinct integers that has been rotated at some unknown pivot.\n"
            "Print the 0-based index of x in the array, or -1 if x is not present.\n\n"
            "Input:\n"
            "Line 1: two integers n and x\n"
            "Line 2: n space-separated distinct integers\n\n"
            "Output:\n"
            "Single integer: 0-based index of x, or -1."
        ),
        "buggy_code": (
            "n, target = map(int, input().split())\n"
            "nums = list(map(int, input().split()))\n"
            "left, right = 0, n - 1\n"
            "ans = -1\n"
            "while left <= right:\n"
            "    mid = (left + right) // 2\n"
            "    if nums[mid] == target:\n"
            "        ans = mid\n"
            "        break\n"
            "    if nums[left] < nums[mid]:\n"
            "        if nums[left] <= target < nums[mid]:\n"
            "            right = mid - 1\n"
            "        else:\n"
            "            left = mid + 1\n"
            "    else:\n"
            "        if nums[mid] < target <= nums[right]:\n"
            "            left = mid + 1\n"
            "        else:\n"
            "            right = mid - 1\n"
            "print(ans)\n"
        ),
        "sample_tests": [],
    },
}
