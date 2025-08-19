# ramsey_rk4_app.py — Streamlit app for the Ramsey model (RK4 integrator)
# All comments are in English, as requested.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# -----------------------------
# Streamlit page configuration
# -----------------------------
st.set_page_config(page_title="Ramsey Model — RK4 Simulator", layout="wide")

# -----------------------------
# Helper functions (model)
# -----------------------------
def f(k: float, alpha: float) -> float:
    '''Cobb-Douglas output per capita: y = k^alpha. Guard against negative k.'''
    k_eff = k if k > 0.0 else 0.0
    return k_eff ** alpha

def fprime(k: float, alpha: float) -> float:
    '''Marginal product of capital: f'(k) = alpha * k^(alpha-1). Guard at k <= 0.'''
    if k <= 0.0:
        return 0.0
    return alpha * (k ** (alpha - 1.0))

def rhs(k: float, c: float, alpha: float, delta: float, n: float, rho: float, theta: float):
    '''
    Right-hand side of the continuous-time Ramsey system with CRRA utility.
    Guards k with a nonnegative floor to avoid invalid fractional powers
    inside intermediate RK4 stages.
    '''
    k_eff = k if k > 0.0 else 0.0
    dk = f(k_eff, alpha) - c - (n + delta) * k_eff
    dc = (c / theta) * (fprime(k_eff, alpha) - delta - rho)
    return dk, dc

def rk4_step(k: float, c: float, h: float, alpha: float, delta: float, n: float, rho: float, theta: float):
    '''
    One Runge-Kutta 4 (classical) step for the 2D system (k, c).
    Uses tiny floors to keep k >= 0 and c > 0 during intermediate stages.
    '''
    c_floor = 1e-300
    k_floor = 0.0

    # Stage 1
    dk1, dc1 = rhs(k, c, alpha, delta, n, rho, theta)

    # Stage 2
    k2 = max(k + 0.5 * h * dk1, k_floor)
    c2 = max(c + 0.5 * h * dc1, c_floor)
    dk2, dc2 = rhs(k2, c2, alpha, delta, n, rho, theta)

    # Stage 3
    k3 = max(k + 0.5 * h * dk2, k_floor)
    c3 = max(c + 0.5 * h * dc2, c_floor)
    dk3, dc3 = rhs(k3, c3, alpha, delta, n, rho, theta)

    # Stage 4
    k4 = max(k + h * dk3, k_floor)
    c4 = max(c + h * dc3, c_floor)
    dk4, dc4 = rhs(k4, c4, alpha, delta, n, rho, theta)

    # Combine stages
    k_next = k + (h / 6.0) * (dk1 + 2.0 * dk2 + 2.0 * dk3 + dk4)
    c_next = c + (h / 6.0) * (dc1 + 2.0 * dc2 + 2.0 * dc3 + dc4)

    # Final feasibility
    k_next = max(k_next, k_floor)
    c_next = max(c_next, c_floor)
    return k_next, c_next

def rk4_path(k0: float, c0: float, h: float, T: float,
             alpha: float, delta: float, n: float, rho: float, theta: float):
    '''Integrate the Ramsey system over [0, T] using RK4 with constant step h.'''
    tgrid = np.arange(0.0, T + 1e-12, h)
    N = len(tgrid)
    k = np.empty(N)
    c = np.empty(N)
    k[0], c[0] = float(k0), float(c0)
    for i in range(N - 1):
        k[i+1], c[i+1] = rk4_step(k[i], c[i], h, alpha, delta, n, rho, theta)
    return tgrid, k, c

def steady_state(alpha: float, rho: float, delta: float, n: float):
    '''Closed-form steady state under Cobb-Douglas and CRRA: f'(k*) = rho + delta.'''
    k_star = (alpha / (rho + delta)) ** (1.0 / (1.0 - alpha))
    c_star = f(k_star, alpha) - (n + delta) * k_star
    return k_star, c_star

def tvc_series(k: np.ndarray, c: np.ndarray, tgrid: np.ndarray, n: float, rho: float, theta: float):
    '''
    Transversality condition diagnostic series:
      TVC(t) = c(t)^(-theta) * k(t) * exp((n - rho) * t).
    On the optimal path (continuous time), TVC(t) -> 0 as t -> infinity.
    '''
    # Guard against tiny/zero c to avoid overflow in c**(-theta)
    c_safe = np.maximum(c, 1e-300)
    return (c_safe ** (-theta)) * k * np.exp((n - rho) * tgrid)

def decimate_for_plot(t: np.ndarray, *series: np.ndarray, max_points: int = 5000):
    '''Return downsampled arrays for plotting to keep UI responsive.'''
    N = len(t)
    stride = max(1, N // max_points)
    out = [t[::stride]]
    for x in series:
        out.append(x[::stride])
    return out

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.header("Parameters")
alpha = st.sidebar.slider("alpha (Cobb-Douglas exponent)", 0.05, 0.95, 1/3, 0.01)
delta = st.sidebar.slider("delta (depreciation rate)", 0.00, 0.20, 0.05, 0.005)
n     = st.sidebar.slider("n (population growth)", -0.05, 0.10, 0.01, 0.001)
rho   = st.sidebar.slider("rho (discount rate)", 0.00, 0.20, 0.02, 0.005)
theta = st.sidebar.slider("theta (inverse IES)", 0.10, 5.00, 2.00, 0.10)

st.sidebar.header("Numerics")
h_req = st.sidebar.slider("Step h", 0.001, 0.5, 0.1, 0.001)
T     = st.sidebar.slider("Horizon T", 10.0, 5000.0, 2200.0, 10.0)
max_steps = st.sidebar.number_input("Max time steps (performance cap)", min_value=50_000, max_value=2_000_000, value=400_000, step=50_000, help="If T/h exceeds this cap, the app increases h to keep steps <= cap (unless you force exact h below).")
force_exact_h = st.sidebar.checkbox("Force exact h (may be very slow)", value=False, help="Disable the step cap and use the requested h even if steps are very large.")

st.sidebar.header("Initial conditions")
k0 = st.sidebar.number_input("k(0)", value=10.00, step=0.01, format="%.2f")
c0 = st.sidebar.number_input("c(0)", value=1.00, step=0.01, format="%.2f")

st.sidebar.header("Plot options")
log_tvc = st.sidebar.checkbox("Log scale for TVC", value=False)
show_table = st.sidebar.checkbox("Show table preview", value=False)
allow_csv = st.sidebar.checkbox("Enable CSV download (decimated)", value=False)

# -----------------------------
# Main content
# -----------------------------
st.title("Ramsey Model — RK4 Simulator")

# Compute steady state
k_star, c_star = steady_state(alpha, rho, delta, n)
colA, colB, colC = st.columns(3)
colA.metric("k* (steady-state capital)", f"{k_star:.6f}")
colB.metric("c* (steady-state consumption)", f"{c_star:.6f}")
colC.metric("Requested step h", f"{h_req:.6f}")

# Effective step size with performance guard
N_req = int(np.floor(T / h_req)) + 1
if (not force_exact_h) and (N_req > max_steps):
    h_eff = T / (max_steps - 1)
    st.warning(f"Requested grid would have {N_req:,} steps. Using effective step h = {h_eff:.6f} to cap steps at {max_steps:,}. Uncheck 'Force exact h' to override.")
else:
    h_eff = h_req

st.caption("Note: RK4 integrates the same Ramsey ODEs regardless of step size. If the initial point (k(0), c(0)) is off the stable manifold, the path will not converge to (k*, c*). This app does not perform shooting; it simulates exactly what you set.")

# Run simulation on button
run = st.button("Simulate", type="primary")
if run:
    with st.spinner("Integrating with RK4..."):
        t, k, c = rk4_path(k0, c0, h_eff, T, alpha, delta, n, rho, theta)
        tvc = tvc_series(k, c, t, n, rho, theta)

    # Decimate for plotting to keep UI responsive
    t_plot, k_plot, c_plot, tvc_plot = decimate_for_plot(t, k, c, tvc, max_points=5000)

    # Two plots side-by-side
    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(t_plot, k_plot, label="k(t)")
        ax1.axhline(k_star, ls="--", alpha=0.6, label="k*")
        ax1.set_title("Capital per capita k(t)")
        ax1.set_xlabel("t")
        ax1.legend()
        st.pyplot(fig1, clear_figure=True)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(t_plot, c_plot, label="c(t)")
        ax2.axhline(c_star, ls="--", alpha=0.6, label="c*")
        ax2.set_title("Consumption per capita c(t)")
        ax2.set_xlabel("t")
        ax2.legend()
        st.pyplot(fig2, clear_figure=True)

    # TVC figure
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    ax3.plot(t_plot, tvc_plot, label="TVC(t)")
    ax3.set_title("Transversality condition")
    ax3.set_xlabel("t")
    if log_tvc:
        ax3.set_yscale("log")
    ax3.legend()
    st.pyplot(fig3, clear_figure=True)

    # Optional table preview and CSV
    if show_table or allow_csv:
        df = pd.DataFrame({"t": t_plot, "k(t)": k_plot, "c(t)": c_plot, "TVC": tvc_plot})
        if show_table:
            st.dataframe(df.head(1000))
        if allow_csv:
            st.download_button("Download decimated CSV", df.to_csv(index=False), "ramsey_rk4_timeseries_decimated.csv", "text/csv")

    # Final values summary
    st.subheader("Final values at T")
    colf1, colf2, colf3 = st.columns(3)
    colf1.metric("k(T)", f"{k[-1]:.6f}")
    colf2.metric("c(T)", f"{c[-1]:.6f}")
    colf3.metric("TVC(T)", f"{tvc[-1]:.3e}")

# Footer note
st.caption(
    "RK4 is more accurate than Euler for a given step size, but the Ramsey system is saddle-path stable. "
    "Unless c(0) lies on the stable manifold for the chosen k(0), the trajectory will not converge to (k*, c*)."
)
