import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


@dataclass
class EvalMetrics:
    m: int
    n: int
    value: Optional[int]
    calls: int
    max_depth: int
    elapsed_ms: float
    status: str
    trace: List[str] = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0


class CallLimitExceeded(Exception):
    pass


def ackermann_naive(
    m: int,
    n: int,
    max_calls: int = 250_000,
    record_trace: bool = False,
    trace_limit: int = 40,
) -> EvalMetrics:
    calls = 0
    max_depth = 0
    trace: List[str] = []

    def _rec(cm: int, cn: int, depth: int) -> int:
        nonlocal calls, max_depth
        calls += 1
        if depth > max_depth:
            max_depth = depth
        if calls > max_calls:
            raise CallLimitExceeded()
        if record_trace and len(trace) < trace_limit:
            indent = "  " * min(depth, 10)
            trace.append(f"{indent}A({cm}, {cn})")

        if cm == 0:
            return cn + 1
        elif cn == 0:
            return _rec(cm - 1, 1, depth + 1)
        else:
            inner = _rec(cm, cn - 1, depth + 1)
            return _rec(cm - 1, inner, depth + 1)

    start = time.perf_counter()
    try:
        val = _rec(m, n, 1)
        status = "Completed"
    except CallLimitExceeded:
        val = None
        status = f"Stopped (Exceeded {max_calls:,} calls)"
    except RecursionError:
        val = None
        status = f"RecursionError (Stack limit {sys.getrecursionlimit()} exceeded)"
    elapsed_ms = (time.perf_counter() - start) * 1000

    return EvalMetrics(
        m=m,
        n=n,
        value=val,
        calls=calls,
        max_depth=max_depth,
        elapsed_ms=elapsed_ms,
        status=status,
        trace=trace,
    )


def ackermann_memoized(m: int, n: int, max_calls: int = 250_000) -> EvalMetrics:
    memo: Dict[Tuple[int, int], int] = {}
    calls = 0
    max_depth = 0
    cache_hits = 0
    cache_misses = 0

    def _rec(cm: int, cn: int, depth: int) -> int:
        nonlocal calls, max_depth, cache_hits, cache_misses
        calls += 1
        if depth > max_depth:
            max_depth = depth
        if calls > max_calls:
            raise CallLimitExceeded()

        if (cm, cn) in memo:
            cache_hits += 1
            return memo[(cm, cn)]

        cache_misses += 1
        if cm == 0:
            res = cn + 1
        elif cn == 0:
            res = _rec(cm - 1, 1, depth + 1)
        else:
            res = _rec(cm - 1, _rec(cm, cn - 1, depth + 1), depth + 1)

        memo[(cm, cn)] = res
        return res

    start = time.perf_counter()
    try:
        val = _rec(m, n, 1)
        status = "Completed"
    except CallLimitExceeded:
        val = None
        status = f"Stopped (Exceeded {max_calls:,} calls)"
    except RecursionError:
        val = None
        status = f"RecursionError (Stack limit {sys.getrecursionlimit()} exceeded)"
    elapsed_ms = (time.perf_counter() - start) * 1000

    return EvalMetrics(
        m=m,
        n=n,
        value=val,
        calls=calls,
        max_depth=max_depth,
        elapsed_ms=elapsed_ms,
        status=status,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
    )


def ackermann_iterative(m: int, n: int, max_steps: int = 2_000_000) -> EvalMetrics:
    """Explicit heap-stack evaluator that bypasses Python's call-stack limit."""
    stack: List[int] = [m]
    val = n
    steps = 0
    max_depth = 1
    start = time.perf_counter()

    try:
        while stack:
            steps += 1
            if steps > max_steps:
                raise CallLimitExceeded()
            if len(stack) > max_depth:
                max_depth = len(stack)

            cm = stack.pop()
            if cm == 0:
                val += 1
            elif val == 0:
                stack.append(cm - 1)
                val = 1
            else:
                stack.append(cm - 1)
                stack.append(cm)
                val -= 1
        status = "Completed"
    except CallLimitExceeded:
        val = None
        status = f"Stopped (Exceeded {max_steps:,} steps)"

    elapsed_ms = (time.perf_counter() - start) * 1000
    return EvalMetrics(
        m=m,
        n=n,
        value=val,
        calls=steps,
        max_depth=max_depth,
        elapsed_ms=elapsed_ms,
        status=status,
    )


def ackermann_closed_form(m: int, n: int) -> str:
    """Returns exact mathematical value or symbolic hyper-operation form."""
    if m == 0:
        return str(n + 1)
    if m == 1:
        return str(n + 2)
    if m == 2:
        return str(2 * n + 3)
    if m == 3:
        if n <= 30:
            return str((1 << (n + 3)) - 3)
        return f"2^{n + 3} - 3"
    if m == 4:
        if n == 0:
            return "13"
        if n == 1:
            return "65533"
        if n == 2:
            return "2^65536 - 3 (19,729 decimal digits)"
        return f"2 ↑↑ {n + 3} - 3 (Astronomically large)"
    return f"2 ↑^{m - 2} ({n + 3}) - 3 (Non-elementary)"


# ==================== STREAMLIT UI ====================
st.set_page_config(page_title="Ackermann Computability Analyzer", page_icon="📈", layout="wide")
st.title("Ackermann Function & Computability Analyzer")
st.caption("PCC-DS-504 | Formal Language & Automata Theory (CO6)")

with st.sidebar:
    st.header("Execution Controls")
    max_calls = st.number_input(
        "Recursive Safety Call Limit:",
        min_value=1_000,
        max_value=2_000_000,
        value=250_000,
        step=50_000,
    )
    max_iter_steps = st.number_input(
        "Iterative Safety Step Limit:",
        min_value=10_000,
        max_value=10_000_000,
        value=2_000_000,
        step=250_000,
    )
    rec_limit = st.slider(
        "Python Recursion Limit (Safe Cap):",
        min_value=500,
        max_value=3000,
        value=1000,
        step=250,
    )
    sys.setrecursionlimit(rec_limit)
    st.markdown("---")
    st.markdown(
        "**Ackermann–Péter Definition**\n"
        "- $A(0, n) = n + 1$\n"
        "- $A(m, 0) = A(m-1, 1)$\n"
        "- $A(m, n) = A(m-1, A(m, n-1))$"
    )

tab1, tab2, tab3 = st.tabs(
    ["1. Single Evaluation & Trace", "2. Growth & Complexity Benchmark", "3. Closed-Form & Computability"]
)

# --- TAB 1: SINGLE EVALUATION ---
with tab1:
    c1, c2, c3 = st.columns([1, 1, 1.5])
    m_in = c1.number_input("Parameter m (non-negative integer):", min_value=0, max_value=5, value=3)
    n_in = c2.number_input("Parameter n (non-negative integer):", min_value=0, max_value=10, value=4)
    show_trace = c3.checkbox("Capture recursion trace (first 40 calls)", value=(m_in <= 2 and n_in <= 2))

    if st.button("Evaluate A(m, n)", type="primary"):
        naive_res = ackermann_naive(int(m_in), int(n_in), max_calls=int(max_calls), record_trace=show_trace)
        memo_res = ackermann_memoized(int(m_in), int(n_in), max_calls=int(max_calls))
        iter_res = ackermann_iterative(int(m_in), int(n_in), max_steps=int(max_iter_steps))
        exact_str = ackermann_closed_form(int(m_in), int(n_in))

        st.subheader(f"Results for A({m_in}, {n_in})")
        st.info(f"**Exact Mathematical Value (Closed-Form / Up-Arrow):** `{exact_str}`")

        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("#### Naive Recursion")
            if naive_res.status == "Completed":
                st.success(f"Status: {naive_res.status}")
            else:
                st.error(f"Status: {naive_res.status}")
            st.metric("Computed Value", str(naive_res.value) if naive_res.value is not None else "N/A")
            st.metric("Recursive Calls", f"{naive_res.calls:,}")
            st.metric("Max Call-Stack Depth", f"{naive_res.max_depth:,}")
            st.metric("Execution Time", f"{naive_res.elapsed_ms:.3f} ms")

        with col_b:
            st.markdown("#### Memoized Recursion")
            if memo_res.status == "Completed":
                st.success(f"Status: {memo_res.status}")
            else:
                st.error(f"Status: {memo_res.status}")
            st.metric("Computed Value", str(memo_res.value) if memo_res.value is not None else "N/A")
            st.metric("Recursive Calls", f"{memo_res.calls:,}")
            hit_rate = (memo_res.cache_hits / memo_res.calls * 100) if memo_res.calls else 0.0
            st.metric("Cache Hits / Misses", f"{memo_res.cache_hits:,} / {memo_res.cache_misses:,} ({hit_rate:.1f}%)")
            st.metric("Max Call-Stack Depth", f"{memo_res.max_depth:,}")
            st.metric("Execution Time", f"{memo_res.elapsed_ms:.3f} ms")

        with col_c:
            st.markdown("#### Iterative (Explicit Heap Stack)")
            if iter_res.status == "Completed":
                st.success(f"Status: {iter_res.status}")
            else:
                st.warning(f"Status: {iter_res.status}")
            st.metric("Computed Value", str(iter_res.value) if iter_res.value is not None else "N/A")
            st.metric("Loop Steps", f"{iter_res.calls:,}")
            st.metric("Max Heap-Stack Depth", f"{iter_res.max_depth:,}")
            st.metric("Execution Time", f"{iter_res.elapsed_ms:.3f} ms")

        if show_trace and naive_res.trace:
            st.markdown("#### Call Tree Trace (First 40 Invocations)")
            st.code("\n".join(naive_res.trace), language="text")

# --- TAB 2: BENCHMARK & PLOTS ---
with tab2:
    st.subheader("Empirical Growth Analysis (m = 0, 1, 2, 3)")
    max_n = st.slider("Max value of n for benchmark:", min_value=2, max_value=6, value=5)

    if st.button("Run Benchmark & Generate Plots", type="primary"):
        rows = []
        for m_val in range(4):
            for n_val in range(max_n + 1):
                naive_r = ackermann_naive(m_val, n_val, max_calls=int(max_calls))
                memo_r = ackermann_memoized(m_val, n_val, max_calls=int(max_calls))
                rows.append(
                    {
                        "m": m_val,
                        "n": n_val,
                        "A(m, n)": naive_r.value if naive_r.value is not None else "Overflow",
                        "Naive Calls": naive_r.calls,
                        "Memo Calls": memo_r.calls,
                        "Cache Hits": memo_r.cache_hits,
                        "Max Depth": naive_r.max_depth,
                        "Naive Time (ms)": round(naive_r.elapsed_ms, 4),
                        "Status": naive_r.status,
                    }
                )
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Benchmark Table (CSV)",
            data=csv_data,
            file_name="ackermann_benchmark.csv",
            mime="text/csv",
        )

        p1, p2 = st.columns(2)
        with p1:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            for m_val in range(4):
                sub = df[(df["m"] == m_val) & (df["Status"] == "Completed")]
                ax1.plot(sub["n"], sub["Naive Calls"], marker="o", label=f"m = {m_val}")
            ax1.set_yscale("log")
            ax1.set_title("Naive Recursive Calls vs. n (Log Scale)")
            ax1.set_xlabel("n")
            ax1.set_ylabel("Total Recursive Calls (log)")
            ax1.grid(True, linestyle="--", alpha=0.5)
            ax1.legend()
            st.pyplot(fig1)

        with p2:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            for m_val in range(4):
                sub = df[(df["m"] == m_val) & (df["Status"] == "Completed")]
                ax2.plot(sub["n"], sub["Max Depth"], marker="s", label=f"m = {m_val}")
            ax2.set_yscale("log")
            ax2.set_title("Max Call-Stack Depth vs. n (Log Scale)")
            ax2.set_xlabel("n")
            ax2.set_ylabel("Max Stack Depth (log)")
            ax2.grid(True, linestyle="--", alpha=0.5)
            ax2.legend()
            st.pyplot(fig2)

# --- TAB 3: COMPUTABILITY REFERENCE ---
with tab3:
    st.subheader("Ackermann Values & Hyper-Operation Hierarchy")
    ref_df = pd.DataFrame(
        [
            ["m = 0", "n + 1", "Successor", "1, 2, 3, 4, 5", "O(1)"],
            ["m = 1", "n + 2", "Addition", "2, 3, 4, 5, 6", "O(n)"],
            ["m = 2", "2n + 3", "Multiplication", "3, 5, 7, 9, 11", "O(n²)"],
            ["m = 3", "2^(n+3) - 3", "Exponentiation", "5, 13, 29, 61, 125", "O(4^n)"],
            ["m = 4", "2 ↑↑ (n+3) - 3", "Tetration", "13, 65533, 2^65536 - 3", "Non-Elementary"],
        ],
        columns=["m", "Closed Form", "Arithmetic Level", "Values (n = 0..4)", "Naive Call Growth"],
    )
    st.dataframe(ref_df, use_container_width=True, hide_index=True)