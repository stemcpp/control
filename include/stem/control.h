#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::control {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::c64;
using keel::Error;
using keel::f64;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::u8;
using keel::usize;

enum class GramType : u8 {
    Controllability = 0,
    Observability,
};

// All 2D matrix views (`MatRef<T>` / `MutMatRef<T>`) use column-major (`LayoutLeft`)
// storage: entry `(r, c)` of an `R x C` matrix sits at `mat(r, c)` = `mat.data()[c * R + r]`.

// ============================================================================
// State-Space Primitives
// ============================================================================

/// Characteristic polynomial `det(s*I - A) = s^n + c[1]*s^{n-1} + ... + c[n]`
/// via Faddeev-LeVerrier (`out.size() >= n + 1`, `out[0] == 1`).
[[nodiscard]] Error char_poly(MatRef<f64> a, MutArrayRef<f64> out, Allocator* alloc = nullptr);

/// Controllability matrix `Co = [B, A*B, ..., A^{n-1}*B]` (`n x (n*m)`, column-major).
[[nodiscard]] Error ctrb(MatRef<f64> a, MatRef<f64> b, MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error ctrb(MatRef<c64> a, MatRef<c64> b, MutMatRef<c64> out, Allocator* alloc = nullptr);

/// Observability matrix `Ob = [C; C*A; ...; C*A^{n-1}]` (`(n*p) x n`, column-major).
[[nodiscard]] Error obsv(MatRef<f64> a, MatRef<f64> c, MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error obsv(MatRef<c64> a, MatRef<c64> c, MutMatRef<c64> out, Allocator* alloc = nullptr);

// ============================================================================
// Lyapunov Equations, Gramians & Noise Covariance
// ============================================================================

/// Continuous Lyapunov equation: `A * X + X * A^T + Q = 0` (real) or `A * X + X * A^H + Q = 0` (complex).
[[nodiscard]] Error lyap(MatRef<f64> a, MatRef<f64> q, MutMatRef<f64> x, Allocator* alloc = nullptr);
[[nodiscard]] Error lyap(MatRef<c64> a, MatRef<c64> q, MutMatRef<c64> x, Allocator* alloc = nullptr);

/// Discrete Lyapunov equation: `A * X * A^T - X + Q = 0` (real) or `A * X * A^H - X + Q = 0` (complex).
[[nodiscard]] Error dlyap(MatRef<f64> a, MatRef<f64> q, MutMatRef<f64> x, Allocator* alloc = nullptr);
[[nodiscard]] Error dlyap(MatRef<c64> a, MatRef<c64> q, MutMatRef<c64> x, Allocator* alloc = nullptr);

/// Controllability or observability Gramian `W` (`n x n`).
/// For `GramType::Controllability`, `bc` is `B` (`n x m`); for `GramType::Observability`, `bc` is `C` (`p x n`).
[[nodiscard]] Error gram(
    MatRef<f64> a,
    MatRef<f64> bc,
    GramType type,
    bool discrete,
    MutMatRef<f64> w_out,
    Allocator* alloc = nullptr
);

/// Output (`P`: `p x p`) and state (`Q`: `n x n`) covariance for white-noise input with intensity matrix `W` (`m x m`).
[[nodiscard]] Error covar(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    MatRef<f64> w,
    bool discrete,
    MutMatRef<f64> p_out,
    MutMatRef<f64> q_out,
    Allocator* alloc = nullptr
);

/// Output and state covariance for isotropic white-noise input `W = w_scalar * I_m`.
[[nodiscard]] Error covar(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    f64 w_scalar,
    bool discrete,
    MutMatRef<f64> p_out,
    MutMatRef<f64> q_out,
    Allocator* alloc = nullptr
);

// ============================================================================
// Algebraic Riccati Equations (CARE / DARE)
// ============================================================================

/// Continuous Algebraic Riccati Equation:
///   `A^T * X + X * A - X * B * R^{-1} * B^T * X + Q = 0`.
/// Writes stabilizing `X` (`n x n`) into `x_out` and optional state-feedback gain
/// `G = R^{-1} * B^T * X` (`m x n`) into `g_out` (when non-empty).
[[nodiscard]] Error care(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> q,
    MatRef<f64> r,
    MutMatRef<f64> x_out,
    MutMatRef<f64> g_out = {},
    Allocator* alloc = nullptr
);

/// Discrete Algebraic Riccati Equation:
///   `A^T * X * A - X - A^T * X * B * (R + B^T * X * B)^{-1} * B^T * X * A + Q = 0`.
/// Writes stabilizing `X` (`n x n`) into `x_out` and optional gain
/// `G = (R + B^T * X * B)^{-1} * (B^T * X * A)` (`m x n`) into `g_out` (when non-empty).
[[nodiscard]] Error dare(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> q,
    MatRef<f64> r,
    MutMatRef<f64> x_out,
    MutMatRef<f64> g_out = {},
    Allocator* alloc = nullptr
);

/// Symplectically scaled CARE + closed-loop poles `eig(A - B*G)` (`l_out` length `n` when non-empty).
[[nodiscard]] Error care_with_poles(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> q,
    MatRef<f64> r,
    MutMatRef<f64> x_out,
    MutMatRef<f64> g_out,
    MutArrayRef<c64> l_out,
    Allocator* alloc = nullptr
);

/// DARE + closed-loop poles `eig(A - B*G)` (`l_out` length `n` when non-empty).
[[nodiscard]] Error dare_with_poles(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> q,
    MatRef<f64> r,
    MutMatRef<f64> x_out,
    MutMatRef<f64> g_out,
    MutArrayRef<c64> l_out,
    Allocator* alloc = nullptr
);

// ============================================================================
// Pole Placement (Ackermann SISO)
// ============================================================================

/// Ackermann gain `K` (length `n`) placing poles of `A - B*K` at the roots of
/// `char_poly_coeffs` (length `n + 1`, descending powers).
[[nodiscard]] Error acker_from_poly(
    MatRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<f64> char_poly_coeffs,
    MutArrayRef<f64> k_out,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error acker_from_poly(
    MatRef<c64> a,
    ArrayRef<c64> b,
    ArrayRef<f64> char_poly_coeffs,
    MutArrayRef<c64> k_out,
    Allocator* alloc = nullptr
);

/// Ackermann gain `K` (length `n`) from desired complex-conjugate poles (length `n`).
[[nodiscard]] Error acker(
    MatRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<c64> poles,
    MutArrayRef<f64> k_out,
    Allocator* alloc = nullptr
);

// ============================================================================
// Inter-Form Conversions & Minimal Realization
// ============================================================================

/// SISO state-space realization in column-major order (`A`: `n x n`, `B`: `n x 1`, `C`: `1 x n`, `D`: scalar).
struct StateSpace {
    usize n = 0;
    Array<f64> a;
    Array<f64> b;
    Array<f64> c;
    f64 d = 0.0;

    StateSpace() noexcept = default;
    explicit StateSpace(Allocator* alloc) noexcept : a(alloc), b(alloc), c(alloc) {}
    StateSpace(usize n_in, Array<f64> a_in, Array<f64> b_in, Array<f64> c_in, f64 d_in) noexcept
        : n(n_in), a(keel::move(a_in)), b(keel::move(b_in)), c(keel::move(c_in)), d(d_in) {}

    [[nodiscard]] MatRef<f64> a_view() const noexcept KEEL_LIFETIMEBOUND {
        return n > 0 ? MatRef<f64>(a.as_ref(), n, n) : MatRef<f64>{};
    }
    [[nodiscard]] MatRef<f64> b_view() const noexcept KEEL_LIFETIMEBOUND {
        return n > 0 ? MatRef<f64>(b.as_ref(), n, 1) : MatRef<f64>{};
    }
    [[nodiscard]] MatRef<f64> c_view() const noexcept KEEL_LIFETIMEBOUND {
        return n > 0 ? MatRef<f64>(c.as_ref(), 1, n) : MatRef<f64>{};
    }
    [[nodiscard]] MatRef<f64> d_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(ArrayRef<f64>(&d, 1), 1, 1);
    }
};

struct TransferFunction {
    Array<f64> num;
    Array<f64> den;

    TransferFunction() noexcept = default;
    explicit TransferFunction(Allocator* alloc) noexcept : num(alloc), den(alloc) {}
    TransferFunction(Array<f64> num_in, Array<f64> den_in) noexcept
        : num(keel::move(num_in)), den(keel::move(den_in)) {}
};

/// Transfer function `(num, den)` (descending powers) -> controllable canonical SISO state-space.
[[nodiscard]] Result<StateSpace> tf2ss(ArrayRef<f64> num, ArrayRef<f64> den, Allocator* alloc = nullptr);

/// Single-output state-space (`A`: `n x n`, `B`: `n x nu`, `C`: length `n`, `D`: scalar for input `iu`)
/// -> transfer function for 0-based input index `iu` via Faddeev-LeVerrier.
[[nodiscard]] Result<TransferFunction> ss2tf(
    MatRef<f64> a,
    MatRef<f64> b,
    ArrayRef<f64> c,
    f64 d_scalar,
    usize iu = 0,
    Allocator* alloc = nullptr
);

/// Pole/zero cancellation of a SISO transfer function (descending powers) within relative
/// tolerance `tol` (`tol <= 0` defaults to `sqrt(eps)`).
[[nodiscard]] Result<TransferFunction> minreal_tf(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    f64 tol = 0.0,
    Allocator* alloc = nullptr
);

/// SISO transfer-function interconnections (`series`, `parallel`, `feedback` with `sign` = -1 or +1).
[[nodiscard]] Result<TransferFunction> tf_series(
    ArrayRef<f64> num1,
    ArrayRef<f64> den1,
    ArrayRef<f64> num2,
    ArrayRef<f64> den2,
    Allocator* alloc = nullptr
);
[[nodiscard]] Result<TransferFunction> tf_parallel(
    ArrayRef<f64> num1,
    ArrayRef<f64> den1,
    ArrayRef<f64> num2,
    ArrayRef<f64> den2,
    Allocator* alloc = nullptr
);
[[nodiscard]] Result<TransferFunction> tf_feedback(
    ArrayRef<f64> num_g,
    ArrayRef<f64> den_g,
    ArrayRef<f64> num_h,
    ArrayRef<f64> den_h,
    f64 sign = -1.0,
    Allocator* alloc = nullptr
);

/// State-space similarity transformation: `A_new = T * A * T^{-1}`, `B_new = T * B`, `C_new = C * T^{-1}`.
[[nodiscard]] Error ss_similarity_transform(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> t,
    MutMatRef<f64> a_out,
    MutMatRef<f64> b_out,
    MutMatRef<f64> c_out,
    Allocator* alloc = nullptr
);
[[nodiscard]] Error ss_similarity_transform(
    MatRef<c64> a,
    MatRef<c64> b,
    MatRef<c64> c,
    MatRef<c64> t,
    MutMatRef<c64> a_out,
    MutMatRef<c64> b_out,
    MutMatRef<c64> c_out,
    Allocator* alloc = nullptr
);

/// Strip leading zeros from descending-power polynomial coefficients (preserves at least `[0.0]`).
[[nodiscard]] ArrayRef<f64> poly_strip_leading(ArrayRef<f64> p) noexcept;

/// Multiply polynomials `a * b` (descending powers) and strip leading zeros.
[[nodiscard]] Result<Array<f64>> poly_mul(
    ArrayRef<f64> a,
    ArrayRef<f64> b,
    Allocator* alloc = nullptr
);

/// Right-aligned polynomial linear combination `a + sign * b` (descending powers), stripped.
[[nodiscard]] Result<Array<f64>> poly_add_scaled(
    ArrayRef<f64> a,
    ArrayRef<f64> b,
    f64 sign,
    Allocator* alloc = nullptr
);

/// Integer power `(num / den)^k` of a rational polynomial pair.
[[nodiscard]] Result<TransferFunction> poly_pow_rational(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    keel::i32 k,
    Allocator* alloc = nullptr
);

struct ModredResult {
    usize nk = 0;
    Array<f64> a;
    Array<f64> b;
    Array<f64> c;
    Array<f64> d;

    ModredResult() noexcept = default;
    explicit ModredResult(Allocator* alloc) noexcept
        : a(alloc), b(alloc), c(alloc), d(alloc) {}
};

/// Truncate state-space model by removing 1-based state indices in `elim_1based`.
[[nodiscard]] Result<ModredResult> modred_truncate(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d_raw,
    usize ny,
    usize nu,
    ArrayRef<f64> elim_1based,
    Allocator* alloc = nullptr
);

// ============================================================================
// Discretization (c2d / d2c)
// ============================================================================

/// Zero-Order Hold discretization of continuous `(A: n x n, B: n x m)` at sample time `ts > 0`
/// via Van Loan augmented matrix exponential.
[[nodiscard]] Error c2d_zoh(
    MatRef<f64> a,
    MatRef<f64> b,
    f64 ts,
    MutMatRef<f64> ad_out,
    MutMatRef<f64> bd_out,
    Allocator* alloc = nullptr
);

/// First-Order Hold (triangle approximation) discretization of continuous `(A, B, C, D)` at `ts > 0`.
/// Optional `g_out` (`n x (n + m)`, when non-empty) receives the state map `G = [I_n, -G2/Ts]`.
[[nodiscard]] Error c2d_foh(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    f64 ts,
    MutMatRef<f64> ad_out,
    MutMatRef<f64> bd_out,
    MutMatRef<f64> cd_out,
    MutMatRef<f64> dd_out,
    MutMatRef<f64> g_out = {},
    Allocator* alloc = nullptr
);

/// Bilinear (Tustin) discretization of continuous `(A, B, C, D)` (`n x n`, `n x m`, `p x n`, `p x m`).
[[nodiscard]] Error c2d_tustin(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    f64 ts,
    MutMatRef<f64> ad_out,
    MutMatRef<f64> bd_out,
    MutMatRef<f64> cd_out,
    MutMatRef<f64> dd_out,
    Allocator* alloc = nullptr
);

/// Discrete-to-continuous ZOH conversion of SISO discrete `(Ad, Bd, Cd, Dd)` via matrix logarithm.
/// Automatically expands to a `2n` real realization when negative real poles yield complex `logm`.
[[nodiscard]] Result<StateSpace> d2c_zoh(
    MatRef<f64> ad,
    ArrayRef<f64> bd,
    ArrayRef<f64> cd,
    f64 dd,
    f64 ts,
    Allocator* alloc = nullptr
);

/// Inverse Tustin conversion of SISO discrete `(Ad, Bd, Cd, Dd)` at `ts > 0`.
[[nodiscard]] Result<StateSpace> d2c_tustin(
    MatRef<f64> ad,
    ArrayRef<f64> bd,
    ArrayRef<f64> cd,
    f64 dd,
    f64 ts,
    Allocator* alloc = nullptr
);

// ============================================================================
// Time-Domain Simulation & Step Metrics
// ============================================================================

/// Pick default simulation time grid from system poles (continuous-time).
/// If `t_final_override > 0`, tiles at the default `dt` up to `t_final_override`.
[[nodiscard]] Result<Array<f64>> pick_time_grid(
    ArrayRef<c64> poles,
    f64 t_final_override = 0.0,
    Allocator* alloc = nullptr
);

/// Simulate SISO state-space (continuous if `ts <= 0` via ZOH, discrete if `ts > 0`).
/// `x0` may be empty (defaults to zeros). Optional `x_traj_out` (`N x n` column-major).
[[nodiscard]] Error simulate_siso(
    MatRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<f64> c,
    f64 d,
    f64 ts,
    ArrayRef<f64> t,
    ArrayRef<f64> u,
    ArrayRef<f64> x0,
    MutArrayRef<f64> y_out,
    MutMatRef<f64> x_traj_out = {},
    Allocator* alloc = nullptr
);

/// Simulate MIMO state-space (`A`: `n x n`, `B`: `n x nu`, `C`: `ny x n`, `D`: `ny x nu`).
/// Continuous (`ts <= 0`) uses First-Order Hold; discrete (`ts > 0`) iterates directly.
/// `u` is `N x nu` column-major; `y_out` is `N x ny` column-major; optional `x_traj_out` is `N x n`.
[[nodiscard]] Error simulate_mimo(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    f64 ts,
    ArrayRef<f64> t,
    MatRef<f64> u,
    ArrayRef<f64> x0,
    MutMatRef<f64> y_out,
    MutMatRef<f64> x_traj_out = {},
    Allocator* alloc = nullptr
);

/// Simulate real SISO state-space driven by complex input `u` and optional complex `x0`.
[[nodiscard]] Error simulate_siso_complex(
    MatRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<f64> c,
    f64 d,
    f64 ts,
    ArrayRef<f64> t,
    ArrayRef<c64> u,
    ArrayRef<c64> x0,
    MutArrayRef<c64> y_out,
    MutMatRef<c64> x_traj_out = {},
    Allocator* alloc = nullptr
);

/// Cache-blocked 2-D matrix transpose (`dst = src^T`).
[[nodiscard]] Error transpose_2d(MatRef<f64> src, MutMatRef<f64> dst) noexcept;

struct StepInfo {
    f64 rise_time = 0.0;
    f64 transient_time = 0.0;
    f64 settling_time = 0.0;
    f64 settling_min = 0.0;
    f64 settling_max = 0.0;
    f64 overshoot = 0.0;
    f64 undershoot = 0.0;
    f64 peak = 0.0;
    f64 peak_time = 0.0;
};

/// Compute rise/transient/settling/overshoot/undershoot/peak metrics from step response `(t, y)`.
[[nodiscard]] Result<StepInfo> step_info(ArrayRef<f64> t, ArrayRef<f64> y) noexcept;

// ============================================================================
// Frequency-Domain, Damping, Margins & H-Infinity Norm
// ============================================================================

/// Natural frequency `wn` and damping ratio `zeta` of poles (`ts <= 0` continuous, `ts > 0` discrete).
[[nodiscard]] Error damp(
    ArrayRef<c64> poles,
    f64 ts,
    MutArrayRef<f64> wn_out,
    MutArrayRef<f64> zeta_out
) noexcept;

/// Evaluate SISO transfer function `H(s)` at `s = j*w` (`ts <= 0`) or `z = exp(j*w*ts)` (`ts > 0`).
[[nodiscard]] Result<c64> evalfr_tf(ArrayRef<f64> num, ArrayRef<f64> den, f64 w, f64 ts = 0.0) noexcept;

/// Batch frequency response `H(w[i])` for a SISO transfer function.
[[nodiscard]] Error freqresp_tf(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    ArrayRef<f64> w,
    f64 ts,
    MutArrayRef<c64> h_out
) noexcept;

/// Default log-spaced frequency grid spanning ~2 decades around pole/zero magnitudes
/// (clamped to Nyquist `pi/ts` when `ts > 0`).
[[nodiscard]] Error pick_freq_grid(
    ArrayRef<c64> poles,
    ArrayRef<c64> zeros,
    usize n_pts,
    f64 ts,
    MutArrayRef<f64> w_out
) noexcept;

/// Bode magnitude (linear) and unwrapped phase (degrees) for a SISO transfer function.
[[nodiscard]] Error bode_tf(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    ArrayRef<f64> w,
    f64 ts,
    MutArrayRef<f64> mag_out,
    MutArrayRef<f64> phase_deg_out,
    Allocator* alloc = nullptr
);

/// Nyquist real and imaginary parts for a SISO transfer function.
[[nodiscard]] Error nyquist_tf(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    ArrayRef<f64> w,
    f64 ts,
    MutArrayRef<f64> re_out,
    MutArrayRef<f64> im_out
) noexcept;

/// Evans root locus of `den(s) + k * num(s) = 0` for gains `k` (length `K`).
/// Writes `K x n` column-major roots into `roots_out` where `n = stripped_den.size() - 1`.
[[nodiscard]] Error rlocus_tf(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    ArrayRef<f64> gains,
    MutMatRef<c64> roots_out,
    Allocator* alloc = nullptr
);

/// Fills default 101-point root-locus gain grid (`0` followed by 100 log-spaced points in `[10^-2, 10^3]`).
void default_rlocus_gains(MutArrayRef<f64> gains_out) noexcept;

struct MarginResult {
    f64 gm = 0.0;
    f64 pm = 0.0;
    f64 wcg = 0.0;
    f64 wcp = 0.0;
};

/// Gain and phase margins from a Bode magnitude/phase-degrees grid.
[[nodiscard]] Result<MarginResult> margin_from_bode(
    ArrayRef<f64> w,
    ArrayRef<f64> mag,
    ArrayRef<f64> phase_deg,
    Allocator* alloc = nullptr
);

struct AllMarginResult {
    Array<f64> gain_margin;
    Array<f64> gm_frequency;
    Array<f64> phase_margin;
    Array<f64> pm_frequency;
    Array<f64> delay_margin;
    Array<f64> dm_frequency;
    bool stable = true;

    AllMarginResult() noexcept = default;
    explicit AllMarginResult(Allocator* alloc) noexcept
        : gain_margin(alloc),
          gm_frequency(alloc),
          phase_margin(alloc),
          pm_frequency(alloc),
          delay_margin(alloc),
          dm_frequency(alloc) {}
};

/// Exact bracket-and-bisect gain, phase, and delay margins + closed-loop stability of continuous SISO TF.
[[nodiscard]] Result<AllMarginResult> allmargin_tf(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    Allocator* alloc = nullptr
);

/// H-infinity norm `||G||_inf` via Bruinsma-Steinbuch Hamiltonian bisection (continuous or discrete).
[[nodiscard]] Result<f64> hinfnorm(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    bool discrete = false,
    Allocator* alloc = nullptr
);

/// Returns true iff all poles lie in the stability region (`|z| < 1` if discrete, `Re(s) < 0` otherwise).
[[nodiscard]] bool are_poles_stable(ArrayRef<c64> poles, bool discrete) noexcept;

} // namespace stem::control
