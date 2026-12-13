#include <stem/control.h>

#include "keel/core.h"
#include "keel/format.h"
#include "keel/linalg.h"
#include "keel/math.h"

namespace {

using namespace keel;
namespace ctl = stem::control;

i32 g_failures = 0;

void check_true(bool cond, const char* expr, i32 line) {
    if (!cond) {
        keel::eprintln("FAIL line %d: %s", line, expr);
        ++g_failures;
    }
}

void check_near(f64 actual, f64 expected, f64 tol, const char* expr, i32 line) {
    if (!(keel::abs(actual - expected) <= tol)) {
        keel::eprintln("FAIL line %d: %s (actual=%.15g, expected=%.15g, tol=%.15g)",
                       line, expr, actual, expected, tol);
        ++g_failures;
    }
}

#define CHECK(cond) check_true((cond), #cond, __LINE__)
#define CHECK_NEAR(a, e, t) check_near((a), (e), (t), #a " ~= " #e, __LINE__)

template <typename T, usize N>
[[nodiscard]] MatRef<T> mat(const T (&buf)[N], usize r, usize c) noexcept {
    return MatRef<T>(ArrayRef<T>(buf), r, c);
}

template <typename T, usize N>
[[nodiscard]] MutMatRef<T> mut_mat(T (&buf)[N], usize r, usize c) noexcept {
    return MutMatRef<T>(MutArrayRef<T>(buf), r, c);
}

void test_numerics() {
    // expm via keel::linalg::expm on rotation matrix [[0, -theta], [theta, 0]]
    const f64 th = 0.7;
    const f64 A[4] = {0.0, th, -th, 0.0};
    f64 E[4]{};
    CHECK(keel::linalg::expm(mat(A, 2, 2), mut_mat(E, 2, 2)).is_ok());
    CHECK_NEAR(E[0], keel::cos(th), 1e-13);
    CHECK_NEAR(E[1], keel::sin(th), 1e-13);
    CHECK_NEAR(E[2], -keel::sin(th), 1e-13);
    CHECK_NEAR(E[3], keel::cos(th), 1e-13);

    // char_poly of [[1, 2], [3, 4]] -> s^2 - 5s - 2
    const f64 M[4] = {1.0, 3.0, 2.0, 4.0};
    f64 cp[3]{};
    CHECK(ctl::char_poly(mat(M, 2, 2), cp).is_ok());
    CHECK_NEAR(cp[0], 1.0, 1e-14);
    CHECK_NEAR(cp[1], -5.0, 1e-14);
    CHECK_NEAR(cp[2], -2.0, 1e-14);

    // ctrb & obsv
    const f64 Ad[4] = {0.0, 0.0, 1.0, 0.0}; // [[0, 1], [0, 0]]
    const f64 Bd[2] = {0.0, 1.0};
    const f64 Cd[2] = {1.0, 0.0};
    f64 Co[4]{}, Ob[4]{};
    CHECK(ctl::ctrb(mat(Ad, 2, 2), mat(Bd, 2, 1), mut_mat(Co, 2, 2)).is_ok());
    CHECK_NEAR(Co[0], 0.0, 1e-15);
    CHECK_NEAR(Co[1], 1.0, 1e-15);
    CHECK_NEAR(Co[2], 1.0, 1e-15);
    CHECK_NEAR(Co[3], 0.0, 1e-15);

    CHECK(ctl::obsv(mat(Ad, 2, 2), mat(Cd, 1, 2), mut_mat(Ob, 2, 2)).is_ok());
    CHECK_NEAR(Ob[0], 1.0, 1e-15);
    CHECK_NEAR(Ob[1], 0.0, 1e-15);
    CHECK_NEAR(Ob[2], 0.0, 1e-15);
    CHECK_NEAR(Ob[3], 1.0, 1e-15);
}

void test_lyapunov() {
    // A = [[-1, 2], [0, -3]] (col-major: [-1, 0, 2, -3]), Q = I
    const f64 A[4] = {-1.0, 0.0, 2.0, -3.0};
    const f64 Q[4] = {1.0, 0.0, 0.0, 1.0};
    f64 X[4]{};
    CHECK(ctl::lyap(mat(A, 2, 2), mat(Q, 2, 2), mut_mat(X, 2, 2)).is_ok());

    // Verify residual A*X + X*A^T + Q == 0
    const f64 At[4] = {-1.0, 2.0, 0.0, -3.0};
    f64 AX[4]{}, XAt[4]{};
    CHECK(keel::linalg::matmul(mat(A, 2, 2), mat(X, 2, 2), mut_mat(AX, 2, 2)).is_ok());
    CHECK(keel::linalg::matmul(mat(X, 2, 2), mat(At, 2, 2), mut_mat(XAt, 2, 2)).is_ok());
    for (usize i = 0; i < 4; ++i) {
        CHECK_NEAR(AX[i] + XAt[i] + Q[i], 0.0, 1e-12);
    }

    // Discrete Lyapunov: A = [[0.5, 0.2], [0, 0.3]], Q = I
    const f64 Ad[4] = {0.5, 0.0, 0.2, 0.3};
    const f64 Adt[4] = {0.5, 0.2, 0.0, 0.3};
    f64 Xd[4]{};
    CHECK(ctl::dlyap(mat(Ad, 2, 2), mat(Q, 2, 2), mut_mat(Xd, 2, 2)).is_ok());
    f64 tmp[4]{}, AdXdAdt[4]{};
    CHECK(keel::linalg::matmul(mat(Ad, 2, 2), mat(Xd, 2, 2), mut_mat(tmp, 2, 2)).is_ok());
    CHECK(keel::linalg::matmul(mat(tmp, 2, 2), mat(Adt, 2, 2), mut_mat(AdXdAdt, 2, 2)).is_ok());
    for (usize i = 0; i < 4; ++i) {
        CHECK_NEAR(AdXdAdt[i] - Xd[i] + Q[i], 0.0, 1e-12);
    }
}

void test_riccati() {
    // Double integrator: A = [[0, 1], [0, 0]], B = [0; 1], Q = I, R = 1
    // Analytical CARE solution: X = [[sqrt(3), 1], [1, sqrt(3)]], G = [1, sqrt(3)]
    const f64 A[4] = {0.0, 0.0, 1.0, 0.0};
    const f64 B[2] = {0.0, 1.0};
    const f64 Q[4] = {1.0, 0.0, 0.0, 1.0};
    const f64 R[1] = {1.0};
    f64 X[4]{}, G[2]{};
    CHECK(ctl::care(mat(A, 2, 2), mat(B, 2, 1), mat(Q, 2, 2), mat(R, 1, 1), mut_mat(X, 2, 2),
                    mut_mat(G, 1, 2))
              .is_ok());
    const f64 s3 = keel::sqrt(3.0);
    CHECK_NEAR(X[0], s3, 1e-11);
    CHECK_NEAR(X[1], 1.0, 1e-11);
    CHECK_NEAR(X[2], 1.0, 1e-11);
    CHECK_NEAR(X[3], s3, 1e-11);
    CHECK_NEAR(G[0], 1.0, 1e-11);
    CHECK_NEAR(G[1], s3, 1e-11);

    // DARE on scalar system: a=1, b=1, q=1, r=1 -> x^2 - x - 1 = 0 -> x = (1 + sqrt(5))/2
    const f64 ad[1] = {1.0}, bd[1] = {1.0}, qd[1] = {1.0}, rd[1] = {1.0};
    f64 xd[1]{}, gd[1]{};
    CHECK(ctl::dare(mat(ad, 1, 1), mat(bd, 1, 1), mat(qd, 1, 1), mat(rd, 1, 1), mut_mat(xd, 1, 1),
                    mut_mat(gd, 1, 1))
              .is_ok());
    const f64 phi = 0.5 * (1.0 + keel::sqrt(5.0));
    CHECK_NEAR(xd[0], phi, 1e-11);
    CHECK_NEAR(gd[0], phi / (1.0 + phi), 1e-11);
}

void test_acker() {
    // Double integrator A = [[0, 1], [0, 0]], B = [0; 1], poles = {-2, -3}
    // Desired char poly: (s+2)(s+3) = s^2 + 5s + 6 -> K = [6, 5]
    const f64 A[4] = {0.0, 0.0, 1.0, 0.0};
    const f64 B[2] = {0.0, 1.0};
    const c64 poles[2] = {c64(-2.0, 0.0), c64(-3.0, 0.0)};
    f64 K[2]{};
    CHECK(ctl::acker(mat(A, 2, 2), B, poles, K).is_ok());
    CHECK_NEAR(K[0], 6.0, 1e-12);
    CHECK_NEAR(K[1], 5.0, 1e-12);
}

void test_state_gram_covar() {
    // Complex ctrb & obsv (overloaded on c64)
    const c64 Ac[4] = {c64(0.0, 1.0), c64(0.0, 0.0), c64(1.0, 0.0), c64(0.0, -1.0)};
    const c64 Bc[2] = {c64(0.0, 0.0), c64(1.0, 0.0)};
    c64 Co[4]{};
    CHECK(ctl::ctrb(mat(Ac, 2, 2), mat(Bc, 2, 1), mut_mat(Co, 2, 2)).is_ok());
    CHECK_NEAR(Co[1].real(), 1.0, 1e-12);
    CHECK_NEAR(Co[2].real(), 1.0, 1e-12);
    CHECK_NEAR(Co[3].imag(), -1.0, 1e-12);

    const c64 Cc[2] = {c64(1.0, 0.0), c64(0.0, 0.0)};
    c64 Ob[4]{};
    CHECK(ctl::obsv(mat(Ac, 2, 2), mat(Cc, 1, 2), mut_mat(Ob, 2, 2)).is_ok());
    CHECK_NEAR(Ob[0].real(), 1.0, 1e-12);
    CHECK_NEAR(Ob[1].imag(), 1.0, 1e-12);
    CHECK_NEAR(Ob[3].real(), 1.0, 1e-12);

    // 1st-order continuous Gramian: dx/dt = -2x + u, y = 3x => Wc = 1/4, Wo = 9/4
    const f64 A1[1] = {-2.0}, B1[1] = {1.0}, C1[1] = {3.0}, D1[1] = {0.0};
    f64 Wc[1]{}, Wo[1]{};
    CHECK(ctl::gram(mat(A1, 1, 1), mat(B1, 1, 1), ctl::GramType::Controllability, false,
                    mut_mat(Wc, 1, 1))
              .is_ok());
    CHECK(ctl::gram(mat(A1, 1, 1), mat(C1, 1, 1), ctl::GramType::Observability, false,
                    mut_mat(Wo, 1, 1))
              .is_ok());
    CHECK_NEAR(Wc[0], 0.25, 1e-12);
    CHECK_NEAR(Wo[0], 2.25, 1e-12);

    // Covariance: Q = W * Wc = 0.5, P = C * Q * C^T = 4.5
    f64 P[1]{}, Q[1]{};
    CHECK(ctl::covar(mat(A1, 1, 1), mat(B1, 1, 1), mat(C1, 1, 1), mat(D1, 1, 1), 2.0, false,
                     mut_mat(P, 1, 1), mut_mat(Q, 1, 1))
              .is_ok());
    CHECK_NEAR(Q[0], 0.5, 1e-12);
    CHECK_NEAR(P[0], 4.5, 1e-12);
}

void test_conversion_and_minreal() {
    // G(s) = (2s + 5) / (s^2 + 3s + 2) -> tf2ss -> ss2tf roundtrip
    const f64 num[2] = {2.0, 5.0};
    const f64 den[3] = {1.0, 3.0, 2.0};
    const Result<ctl::StateSpace> ss_res = ctl::tf2ss(num, den);
    CHECK(ss_res.is_ok());
    const ctl::StateSpace& ss = ss_res.value();
    CHECK(ss.n == 2);
    CHECK_NEAR(ss.d, 0.0, 1e-12);
    // Controllable canonical form: first row -a[1..n] = [-3, -2], subdiag 1, B = [1, 0]^T, C = [2, 5]
    CHECK_NEAR(ss.a_view()(0, 0), -3.0, 1e-12);
    CHECK_NEAR(ss.a_view()(0, 1), -2.0, 1e-12);
    CHECK_NEAR(ss.a_view()(1, 0), 1.0, 1e-12);
    CHECK_NEAR(ss.b_view()(0, 0), 1.0, 1e-12);
    CHECK_NEAR(ss.c_view()(0, 0), 2.0, 1e-12);
    CHECK_NEAR(ss.c_view()(0, 1), 5.0, 1e-12);

    const Result<ctl::TransferFunction> tf_res =
        ctl::ss2tf(ss.a_view(), ss.b_view(), ss.c.as_ref(), ss.d, 0);
    CHECK(tf_res.is_ok());
    const ctl::TransferFunction& tf2 = tf_res.value();
    CHECK(tf2.num.size() == 2 && tf2.den.size() == 3);
    CHECK_NEAR(tf2.num[0], 2.0, 1e-12);
    CHECK_NEAR(tf2.num[1], 5.0, 1e-12);
    CHECK_NEAR(tf2.den[0], 1.0, 1e-12);
    CHECK_NEAR(tf2.den[1], 3.0, 1e-12);
    CHECK_NEAR(tf2.den[2], 2.0, 1e-12);

    // minreal_tf: (s + 1)(s + 2) / ((s + 1)(s + 3)) -> (s + 2) / (s + 3)
    const f64 mn[3] = {1.0, 3.0, 2.0};
    const f64 md[3] = {1.0, 4.0, 3.0};
    const Result<ctl::TransferFunction> mr_res = ctl::minreal_tf(mn, md, 0.0);
    CHECK(mr_res.is_ok());
    const ctl::TransferFunction& mr = mr_res.value();
    CHECK(mr.num.size() == 2 && mr.den.size() == 2);
    CHECK_NEAR(mr.num[0], 1.0, 1e-10);
    CHECK_NEAR(mr.num[1], 2.0, 1e-10);
    CHECK_NEAR(mr.den[0], 1.0, 1e-10);
    CHECK_NEAR(mr.den[1], 3.0, 1e-10);
}

void test_discretize() {
    // 1st-order G(s) = 1 / (s + 2): ZOH & d2c_zoh roundtrip
    const f64 A[1] = {-2.0}, B[1] = {1.0}, C[1] = {1.0}, D[1] = {0.0};
    const f64 ts = 0.1;
    f64 Ad[1]{}, Bd[1]{}, Cd[1]{}, Dd[1]{};
    CHECK(ctl::c2d_zoh(mat(A, 1, 1), mat(B, 1, 1), ts, mut_mat(Ad, 1, 1), mut_mat(Bd, 1, 1))
              .is_ok());
    CHECK_NEAR(Ad[0], keel::exp(-0.2), 1e-12);
    CHECK_NEAR(Bd[0], (1.0 - keel::exp(-0.2)) / 2.0, 1e-12);

    const Result<ctl::StateSpace> back_res = ctl::d2c_zoh(mat(Ad, 1, 1), Bd, C, 0.0, ts);
    CHECK(back_res.is_ok());
    CHECK(back_res.value().n == 1);
    CHECK_NEAR(back_res.value().a[0], -2.0, 1e-11);
    CHECK_NEAR(back_res.value().b[0], 1.0, 1e-11);

    // Negative real discrete pole triggers 2n real expansion in d2c_zoh
    const f64 Ad_neg[1] = {-0.5}, Bd_neg[1] = {1.0};
    const Result<ctl::StateSpace> back2_res = ctl::d2c_zoh(mat(Ad_neg, 1, 1), Bd_neg, C, 0.0, ts);
    CHECK(back2_res.is_ok());
    CHECK(back2_res.value().n == 2);

    // Tustin roundtrip
    CHECK(ctl::c2d_tustin(mat(A, 1, 1), mat(B, 1, 1), mat(C, 1, 1), mat(D, 1, 1), ts,
                          mut_mat(Ad, 1, 1), mut_mat(Bd, 1, 1), mut_mat(Cd, 1, 1),
                          mut_mat(Dd, 1, 1))
              .is_ok());
    const Result<ctl::StateSpace> tus_back = ctl::d2c_tustin(mat(Ad, 1, 1), Bd, Cd, Dd[0], ts);
    CHECK(tus_back.is_ok());
    CHECK_NEAR(tus_back.value().a[0], -2.0, 1e-12);
    CHECK_NEAR(tus_back.value().b[0], 1.0, 1e-12);
    CHECK_NEAR(tus_back.value().c[0], 1.0, 1e-12);
    CHECK_NEAR(tus_back.value().d, 0.0, 1e-12);

    // FOH preserves DC gain = 0.5
    f64 Gmap[2]{};
    CHECK(ctl::c2d_foh(mat(A, 1, 1), mat(B, 1, 1), mat(C, 1, 1), mat(D, 1, 1), ts,
                       mut_mat(Ad, 1, 1), mut_mat(Bd, 1, 1), mut_mat(Cd, 1, 1), mut_mat(Dd, 1, 1),
                       mut_mat(Gmap, 1, 2))
              .is_ok());
    const f64 dc_foh = Dd[0] + Cd[0] * Bd[0] / (1.0 - Ad[0]);
    CHECK_NEAR(dc_foh, 0.5, 1e-11);
}

void test_response_and_stepinfo() {
    // 1st-order G(s) = 1 / (s + 1): y(t) = 1 - exp(-t)
    const f64 A[1] = {-1.0}, B[1] = {1.0}, C[1] = {1.0};
    const c64 poles[1] = {c64(-1.0, 0.0)};
    const Result<Array<f64>> t_res = ctl::pick_time_grid(poles, 10.0);
    CHECK(t_res.is_ok());
    const Array<f64>& t = t_res.value();
    CHECK(t.size() > 50);

    Array<f64> u(t.size(), 1.0);
    Array<f64> y(t.size(), 0.0);
    CHECK(ctl::simulate_siso(mat(A, 1, 1), B, C, 0.0, 0.0, t.as_ref(), u.as_ref(), {},
                             y.as_mut_ref())
              .is_ok());
    CHECK_NEAR(y[0], 0.0, 1e-12);
    CHECK_NEAR(y[t.size() - 1], 1.0 - keel::exp(-t[t.size() - 1]), 1e-10);

    const Result<ctl::StepInfo> info_res = ctl::step_info(t.as_ref(), y.as_ref());
    CHECK(info_res.is_ok());
    CHECK_NEAR(info_res.value().rise_time, keel::log(9.0), 0.02);
    CHECK_NEAR(info_res.value().overshoot, 0.0, 1e-9);
    CHECK(info_res.value().settling_time > 3.5 && info_res.value().settling_time < 4.2);

    // MIMO FOH ramp input u(t) = t on dx/dt = -x + u: exact y(t) = t - 1 + exp(-t)
    Array<f64> u_ramp(t.size(), 0.0);
    for (usize i = 0; i < t.size(); ++i) u_ramp[i] = t[i];
    const f64 D0[1] = {0.0};
    CHECK(ctl::simulate_mimo(mat(A, 1, 1), mat(B, 1, 1), mat(C, 1, 1), mat(D0, 1, 1), 0.0,
                             t.as_ref(), MatRef<f64>(u_ramp.as_ref(), t.size(), 1), {},
                             MutMatRef<f64>(y.as_mut_ref(), t.size(), 1))
              .is_ok());
    const f64 tf = t[t.size() - 1];
    CHECK_NEAR(y[t.size() - 1], tf - 1.0 + keel::exp(-tf), 1e-9);
}

void test_freq_margins_and_hinfnorm() {
    // G(s) = 1 / (s + 1)^3 = 1 / (s^3 + 3s^2 + 3s + 1):
    // Phase crosses -180 deg at w = sqrt(3), where |G(j*sqrt(3))| = 1/8 => Gm = 8.
    const f64 num[1] = {1.0};
    const f64 den[4] = {1.0, 3.0, 3.0, 1.0};

    const Result<c64> h0 = ctl::evalfr_tf(num, den, 0.0, 0.0);
    CHECK(h0.is_ok());
    CHECK_NEAR(h0.value().real(), 1.0, 1e-12);
    CHECK_NEAR(h0.value().imag(), 0.0, 1e-12);
    const f64 zero_den[1] = {0.0};
    CHECK(ctl::evalfr_tf(num, zero_den, 0.0, 0.0).error().code == ErrorCode::InvalidArgument);

    const Result<ctl::AllMarginResult> am_res = ctl::allmargin_tf(num, den);
    CHECK(am_res.is_ok());
    const ctl::AllMarginResult& am = am_res.value();
    CHECK(am.stable);
    CHECK(am.gain_margin.size() == 1);
    CHECK_NEAR(am.gain_margin[0], 8.0, 1e-8);
    CHECK_NEAR(am.gm_frequency[0], keel::sqrt(3.0), 1e-8);

    // Bode + margin_from_bode
    f64 w[200]{}, mag[200]{}, ph[200]{};
    const c64 poles[3] = {c64(-1.0, 0.0), c64(-1.0, 0.0), c64(-1.0, 0.0)};
    CHECK(ctl::pick_freq_grid(poles, {}, 200, 0.0, w).is_ok());
    CHECK(ctl::bode_tf(num, den, w, 0.0, mag, ph).is_ok());
    const Result<ctl::MarginResult> mr_res = ctl::margin_from_bode(w, mag, ph);
    CHECK(mr_res.is_ok());
    CHECK_NEAR(mr_res.value().gm, 8.0, 0.15);

    // Damp
    const c64 dp[2] = {c64(-1.0, 2.0), c64(-1.0, -2.0)};
    f64 wn[2]{}, zeta[2]{};
    CHECK(ctl::damp(dp, 0.0, wn, zeta).is_ok());
    CHECK_NEAR(wn[0], keel::sqrt(5.0), 1e-12);
    CHECK_NEAR(zeta[0], 1.0 / keel::sqrt(5.0), 1e-12);

    // Root locus for 1/(s+1) with k = {0, 1, 2} -> poles at {-1, -2, -3}
    const f64 n1[1] = {1.0}, d1[2] = {1.0, 1.0}, ks[3] = {0.0, 1.0, 2.0};
    c64 rts[3]{};
    CHECK(ctl::rlocus_tf(n1, d1, ks, mut_mat(rts, 3, 1)).is_ok());
    CHECK_NEAR(rts[0].real(), -1.0, 1e-10);
    CHECK_NEAR(rts[1].real(), -2.0, 1e-10);
    CHECK_NEAR(rts[2].real(), -3.0, 1e-10);

    // H-infinity norm of resonant 2nd-order system: G(s) = 1 / (s^2 + 2*z*s + 1), z = 0.25
    const f64 z = 0.25;
    const f64 n2[1] = {1.0};
    const f64 d2[3] = {1.0, 2.0 * z, 1.0};
    const Result<ctl::StateSpace> ss2_res = ctl::tf2ss(n2, d2);
    CHECK(ss2_res.is_ok());
    const ctl::StateSpace& ss2 = ss2_res.value();
    const Result<f64> hinf_res =
        ctl::hinfnorm(ss2.a_view(), ss2.b_view(), ss2.c_view(), ss2.d_view(), false);
    CHECK(hinf_res.is_ok());
    const f64 exact = 1.0 / (2.0 * z * keel::sqrt(1.0 - z * z));
    CHECK_NEAR(hinf_res.value(), exact, 1e-6);

    // Unstable system -> Inf
    const f64 Au[1] = {1.0}, Bu[1] = {1.0}, Cu[1] = {1.0}, Du[1] = {0.0};
    const Result<f64> hinf_u =
        ctl::hinfnorm(mat(Au, 1, 1), mat(Bu, 1, 1), mat(Cu, 1, 1), mat(Du, 1, 1), false);
    CHECK(hinf_u.is_ok());
    CHECK(!keel::is_finite(hinf_u.value()));
}

void test_hardening_regressions() {
    const f64 nan_v = Limits<f64>::quiet_nan();
    const f64 inf_v = Limits<f64>::infinity();

    // 1. Small well-conditioned Lyapunov & NaN guard
    {
        const f64 a_small[4] = {-1e-16, 0.0, 0.0, -2e-16};
        const f64 q_small[4] = {2e-16, 0.0, 0.0, 4e-16};
        f64 x_small[4]{};
        CHECK(ctl::lyap(mat(a_small, 2, 2), mat(q_small, 2, 2), mut_mat(x_small, 2, 2)).is_ok());
        CHECK_NEAR(x_small[0], 1.0, 1e-12);
        CHECK_NEAR(x_small[3], 1.0, 1e-12);

        const f64 a_nan[4] = {1.0, 0.0, 0.0, nan_v};
        CHECK(ctl::lyap(mat(a_nan, 2, 2), mat(q_small, 2, 2), mut_mat(x_small, 2, 2)).code ==
              ErrorCode::InvalidArgument);
    }

    // 2. DARE on singular A (shift register & zero A) + CARE non-convergent sign guard
    {
        const f64 a_shift[4] = {0.0, 0.0, 1.0, 0.0}; // [[0, 1], [0, 0]]
        const f64 b_shift[2] = {0.0, 1.0};
        const f64 q_eye[4] = {1.0, 0.0, 0.0, 1.0};
        const f64 r_one[1] = {1.0};
        f64 x_out[4]{}, g_out[2]{};
        CHECK(ctl::dare(mat(a_shift, 2, 2), mat(b_shift, 2, 1), mat(q_eye, 2, 2), mat(r_one, 1, 1),
                        mut_mat(x_out, 2, 2), mut_mat(g_out, 1, 2))
                  .is_ok());
        CHECK_NEAR(x_out[0], 1.0, 1e-11);
        CHECK_NEAR(x_out[1], 0.0, 1e-11);
        CHECK_NEAR(x_out[2], 0.0, 1e-11);
        CHECK_NEAR(x_out[3], 2.0, 1e-11);
        CHECK_NEAR(g_out[0], 0.0, 1e-11);
        CHECK_NEAR(g_out[1], 0.0, 1e-11);

        const f64 a_zero[4] = {0.0, 0.0, 0.0, 0.0};
        CHECK(ctl::dare(mat(a_zero, 2, 2), mat(b_shift, 2, 1), mat(q_eye, 2, 2), mat(r_one, 1, 1),
                        mut_mat(x_out, 2, 2), mut_mat(g_out, 1, 2))
                  .is_ok());
        CHECK_NEAR(x_out[0], 1.0, 1e-11);
        CHECK_NEAR(x_out[3], 1.0, 1e-11);

        // Imaginary-axis Hamiltonian eigenvalues (oscillator, B=0, Q=0) must fail matsign
        const f64 a_osc[4] = {0.0, -1.0, 1.0, 0.0};
        const f64 b_zero[2] = {0.0, 0.0};
        const f64 q_zero[4] = {0.0, 0.0, 0.0, 0.0};
        CHECK(!ctl::care(mat(a_osc, 2, 2), mat(b_zero, 2, 1), mat(q_zero, 2, 2), mat(r_one, 1, 1),
                         mut_mat(x_out, 2, 2))
                   .is_ok());
    }

    // 3. acker rejects non-conjugate complex poles
    {
        const f64 a[4] = {0.0, 0.0, 1.0, 0.0};
        const f64 b[2] = {0.0, 1.0};
        const c64 bad_poles[2] = {c64(-1.0, 2.0), c64(-3.0, 0.0)};
        f64 k[2]{};
        CHECK(ctl::acker(mat(a, 2, 2), b, bad_poles, k).code == ErrorCode::InvalidArgument);
    }

    // 4. covar continuous with D != 0 and W == 0 gives finite 0
    {
        const f64 a[1] = {-2.0}, b[1] = {1.0}, c[1] = {1.0}, d[1] = {3.0};
        f64 p[1]{}, q[1]{};
        CHECK(ctl::covar(mat(a, 1, 1), mat(b, 1, 1), mat(c, 1, 1), mat(d, 1, 1), 0.0, false,
                         mut_mat(p, 1, 1), mut_mat(q, 1, 1))
                  .is_ok());
        CHECK_NEAR(p[0], 0.0, 1e-14);
        CHECK_NEAR(q[0], 0.0, 1e-14);
    }

    // 5. tf2ss leading zeros in numerator & minreal NaN tol
    {
        const f64 num[3] = {0.0, 0.0, 5.0};
        const f64 den[2] = {1.0, 2.0};
        const Result<ctl::StateSpace> ss_res = ctl::tf2ss(num, den);
        CHECK(ss_res.is_ok());
        CHECK(ss_res.value().n == 1);
        CHECK_NEAR(ss_res.value().a[0], -2.0, 1e-14);
        CHECK_NEAR(ss_res.value().c[0], 5.0, 1e-14);

        CHECK(ctl::minreal_tf(num, den, nan_v).error().code == ErrorCode::InvalidArgument);
    }

    // 6. discretize NaN ts, in-place Tustin, singular d2c_zoh
    {
        f64 a[1] = {-2.0}, b[1] = {1.0}, c[1] = {1.0}, d[1] = {0.0};
        CHECK(ctl::c2d_zoh(mat(a, 1, 1), mat(b, 1, 1), nan_v, mut_mat(a, 1, 1), mut_mat(b, 1, 1))
                  .code == ErrorCode::InvalidArgument);
        CHECK(ctl::c2d_foh(mat(a, 1, 1), mat(b, 1, 1), mat(c, 1, 1), mat(d, 1, 1), inf_v,
                           mut_mat(a, 1, 1), mut_mat(b, 1, 1), mut_mat(c, 1, 1), mut_mat(d, 1, 1))
                  .code == ErrorCode::InvalidArgument);
        CHECK(ctl::c2d_tustin(mat(a, 1, 1), mat(b, 1, 1), mat(c, 1, 1), mat(d, 1, 1), 0.1,
                              mut_mat(a, 1, 1), mut_mat(b, 1, 1), mut_mat(c, 1, 1),
                              mut_mat(d, 1, 1))
                  .is_ok());
        const Result<ctl::StateSpace> tus = ctl::d2c_tustin(mat(a, 1, 1), b, c, d[0], 0.1);
        CHECK(tus.is_ok());
        CHECK_NEAR(tus.value().a[0], -2.0, 1e-12);
        CHECK_NEAR(tus.value().b[0], 1.0, 1e-12);
        CHECK_NEAR(tus.value().c[0], 1.0, 1e-12);
        CHECK_NEAR(tus.value().d, 0.0, 1e-12);

        const f64 ad0[1] = {0.0}, bd0[1] = {1.0}, cd0[1] = {1.0};
        CHECK(ctl::d2c_zoh(mat(ad0, 1, 1), bd0, cd0, 0.0, 0.1).error().code ==
              ErrorCode::Singular);
    }

    // 7. simulate_mimo rejects dt == 0 uniform grid; step_info negative yfinal undershoot
    {
        const f64 a[1] = {-1.0}, b[1] = {1.0}, c[1] = {1.0}, d[1] = {0.0};
        const f64 t_bad[2] = {0.0, 0.0};
        const f64 u[2] = {1.0, 1.0};
        f64 y[2]{};
        CHECK(ctl::simulate_mimo(mat(a, 1, 1), mat(b, 1, 1), mat(c, 1, 1), mat(d, 1, 1), 0.0,
                                 t_bad, mat(u, 2, 1), {}, mut_mat(y, 2, 1))
                  .code == ErrorCode::InvalidArgument);

        const f64 tn[6] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
        const f64 yn[6] = {0.0, 0.25, -0.5, -1.2, -1.01, -1.0};
        const Result<ctl::StepInfo> si = ctl::step_info(tn, yn);
        CHECK(si.is_ok());
        CHECK_NEAR(si.value().overshoot, 20.0, 1e-12);
        CHECK_NEAR(si.value().undershoot, 25.0, 1e-12);
    }

    // 8. damp discrete z == 0; bode_tf pole on jw axis
    {
        const c64 p0[1] = {c64(0.0, 0.0)};
        f64 wn[1]{}, zeta[1]{};
        CHECK(ctl::damp(p0, 0.1, wn, zeta).is_ok());
        CHECK(keel::is_inf(wn[0]) && wn[0] > 0.0);
        CHECK_NEAR(zeta[0], 1.0, 1e-14);

        const f64 num[1] = {1.0};
        const f64 den[3] = {1.0, 0.0, 1.0}; // poles at +-j
        const f64 w[3] = {0.5, 1.0, 2.0};
        f64 mag[3]{}, ph[3]{};
        CHECK(ctl::bode_tf(num, den, w, -1.0, mag, ph).is_ok());
        CHECK(keel::is_finite(ph[0]) && keel::is_nan(ph[1]) && keel::is_finite(ph[2]));
    }

    // 9. hinfnorm static D = [[1, -1], [-1, 1]] (n == 0) & 6th-order system
    {
        const f64 d_sym[4] = {1.0, -1.0, -1.0, 1.0};
        const Result<f64> h = ctl::hinfnorm({}, {}, {}, mat(d_sym, 2, 2), false);
        CHECK(h.is_ok());
        CHECK_NEAR(h.value(), 2.0, 1e-13);

        const f64 num6[1] = {1.0};
        const f64 den6[7] = {1.0, 1.2, 3.48, 2.464, 3.48, 1.2, 1.0};
        const Result<ctl::StateSpace> ss6_res = ctl::tf2ss(num6, den6);
        CHECK(ss6_res.is_ok());
        const ctl::StateSpace& ss6 = ss6_res.value();
        const Result<f64> h6 =
            ctl::hinfnorm(ss6.a_view(), ss6.b_view(), ss6.c_view(), ss6.d_view(), false);
        CHECK(h6.is_ok());
        const f64 peak1 = 1.0 / (0.4 * keel::sqrt(1.0 - 0.04));
        CHECK_NEAR(h6.value(), peak1 * peak1 * peak1, 1e-5);
    }
}

void print_f64_vec(const char* key, ArrayRef<f64> v) {
    keel::print("%s=", key);
    for (usize i = 0; i < v.size(); ++i) {
        if (i > 0) keel::print(",");
        keel::print("%.17g", v[i]);
    }
    keel::print("\n");
}

void print_c64_vec(const char* key, ArrayRef<c64> v) {
    keel::print("%s=", key);
    for (usize i = 0; i < v.size(); ++i) {
        if (i > 0) keel::print(",");
        keel::print("%.17g,%.17g", v[i].real(), v[i].imag());
    }
    keel::print("\n");
}

void dump_reference() {
    // 1. expm, char_poly, ctrb, obsv
    const f64 a3[9] = {-1.0, 2.0, 0.5, 0.3, -2.0, 1.0, -0.4, 0.2, -3.0}; // col-major
    f64 e3[9]{}, cp3[4]{};
    keel::discard(keel::linalg::expm(mat(a3, 3, 3), mut_mat(e3, 3, 3)));
    keel::discard(ctl::char_poly(mat(a3, 3, 3), cp3));
    print_f64_vec("EXPM_3", e3);
    print_f64_vec("CHARPOLY_3", cp3);

    const f64 b3[3] = {1.0, -0.5, 2.0};
    const f64 c3[3] = {0.5, 1.5, -1.0};
    f64 co3[9]{}, ob3[9]{};
    keel::discard(ctl::ctrb(mat(a3, 3, 3), mat(b3, 3, 1), mut_mat(co3, 3, 3)));
    keel::discard(ctl::obsv(mat(a3, 3, 3), mat(c3, 1, 3), mut_mat(ob3, 3, 3)));
    print_f64_vec("CTRB_3", co3);
    print_f64_vec("OBSV_3", ob3);

    // 2. lyap, dlyap (real & complex overloads)
    const f64 q3[9] = {2.0, 0.5, -0.2, 0.5, 3.0, 0.4, -0.2, 0.4, 1.5};
    f64 x_lyap[9]{};
    keel::discard(ctl::lyap(mat(a3, 3, 3), mat(q3, 3, 3), mut_mat(x_lyap, 3, 3)));
    print_f64_vec("LYAP_3", x_lyap);

    const f64 ad2[4] = {0.6, -0.2, 0.3, 0.4};
    const f64 q2[4] = {2.0, 0.5, 0.5, 1.5};
    f64 x_dlyap[4]{};
    keel::discard(ctl::dlyap(mat(ad2, 2, 2), mat(q2, 2, 2), mut_mat(x_dlyap, 2, 2)));
    print_f64_vec("DLYAP_2", x_dlyap);

    const c64 ac2[4] = {c64(-1.0, 0.5), c64(0.2, -0.3), c64(0.4, 0.1), c64(-2.0, -0.4)};
    const c64 qc2[4] = {c64(2.0, 0.0), c64(0.3, -0.5), c64(0.3, 0.5), c64(3.0, 0.0)};
    c64 xc_lyap[4]{};
    keel::discard(ctl::lyap(mat(ac2, 2, 2), mat(qc2, 2, 2), mut_mat(xc_lyap, 2, 2)));
    print_c64_vec("LYAP_C64_2", xc_lyap);

    // 3. gram & covar
    const f64 ag[4] = {-1.0, 0.5, -2.0, -3.0};
    const f64 bg[2] = {1.0, 0.5};
    const f64 cg[2] = {1.0, -0.5};
    const f64 dg[1] = {0.0};
    f64 wc[4]{}, wo[4]{}, wd_c[4]{}, pc[1]{}, qc_out[4]{}, pd[1]{}, qd_out[4]{};
    keel::discard(ctl::gram(mat(ag, 2, 2), mat(bg, 2, 1), ctl::GramType::Controllability, false,
                    mut_mat(wc, 2, 2)));
    keel::discard(ctl::gram(mat(ag, 2, 2), mat(cg, 1, 2), ctl::GramType::Observability, false,
                    mut_mat(wo, 2, 2)));
    keel::discard(ctl::gram(mat(ad2, 2, 2), mat(bg, 2, 1), ctl::GramType::Controllability, true,
                    mut_mat(wd_c, 2, 2)));
    const f64 dd_nz[1] = {0.4};
    keel::discard(ctl::covar(mat(ag, 2, 2), mat(bg, 2, 1), mat(cg, 1, 2), mat(dg, 1, 1), 2.5, false,
                     mut_mat(pc, 1, 1), mut_mat(qc_out, 2, 2)));
    keel::discard(ctl::covar(mat(ad2, 2, 2), mat(bg, 2, 1), mat(cg, 1, 2), mat(dd_nz, 1, 1), 2.5, true,
                     mut_mat(pd, 1, 1), mut_mat(qd_out, 2, 2)));
    print_f64_vec("GRAM_C", wc);
    print_f64_vec("GRAM_O", wo);
    print_f64_vec("GRAM_D_C", wd_c);
    print_f64_vec("COVAR_C_P", pc);
    print_f64_vec("COVAR_C_Q", qc_out);
    print_f64_vec("COVAR_D_P", pd);
    print_f64_vec("COVAR_D_Q", qd_out);

    // 4. CARE & DARE (including singular A and MIMO)
    const f64 acare[4] = {0.0, -2.0, 1.0, -0.5};
    const f64 bcare[4] = {0.0, 1.0, 1.0, 0.5}; // 2x2
    const f64 rcare[4] = {2.0, 0.3, 0.3, 1.5};
    f64 xcare[4]{}, gcare[4]{};
    keel::discard(ctl::care(mat(acare, 2, 2), mat(bcare, 2, 2), mat(q2, 2, 2), mat(rcare, 2, 2),
                    mut_mat(xcare, 2, 2), mut_mat(gcare, 2, 2)));
    print_f64_vec("CARE_MIMO_X", xcare);
    print_f64_vec("CARE_MIMO_G", gcare);

    const f64 adare[4] = {1.0, 0.0, 1.0, 1.0}; // [[1,1],[0,1]]
    const f64 bdare[2] = {0.0, 1.0};
    const f64 rdare[1] = {1.0};
    f64 xdare[4]{}, gdare[2]{};
    keel::discard(ctl::dare(mat(adare, 2, 2), mat(bdare, 2, 1), mat(q2, 2, 2), mat(rdare, 1, 1),
                    mut_mat(xdare, 2, 2), mut_mat(gdare, 1, 2)));
    print_f64_vec("DARE_X", xdare);
    print_f64_vec("DARE_G", gdare);

    const f64 asing[4] = {0.0, 0.0, 1.0, 0.0};
    f64 xsing[4]{}, gsing[2]{};
    keel::discard(ctl::dare(mat(asing, 2, 2), mat(bdare, 2, 1), mat(q2, 2, 2), mat(rdare, 1, 1),
                    mut_mat(xsing, 2, 2), mut_mat(gsing, 1, 2)));
    print_f64_vec("DARE_SING_X", xsing);
    print_f64_vec("DARE_SING_G", gsing);

    // 5. acker (complex conjugate poles)
    const c64 apoles[3] = {c64(-2.0, 3.0), c64(-2.0, -3.0), c64(-5.0, 0.0)};
    f64 kacker[3]{};
    keel::discard(ctl::acker(mat(a3, 3, 3), b3, apoles, kacker));
    print_f64_vec("ACKER_3", kacker);

    // 6. tf2ss / ss2tf / minreal_tf
    const f64 num_mr[4] = {2.0, 6.0, 14.0, 12.0}; // 2*(s+1)*(s^2+2s+6)
    const f64 den_mr[4] = {1.0, 5.0, 12.0, 18.0}; // (s+3)*(s^2+2s+6)
    const Result<ctl::TransferFunction> mr_res = ctl::minreal_tf(num_mr, den_mr, 1e-6);
    print_f64_vec("MINREAL_N", mr_res.value().num.as_ref());
    print_f64_vec("MINREAL_D", mr_res.value().den.as_ref());

    // 7. c2d (ZOH, FOH, Tustin) & d2c (ZOH, Tustin)
    const f64 ac_d[4] = {-1.0, 0.0, 2.0, -3.0}; // [[-1,2],[0,-3]]
    const f64 bc_d[2] = {1.0, 1.0};
    const f64 cc_d[2] = {1.0, 0.5};
    const f64 dc_d[1] = {0.0};
    const f64 ts = 0.1;
    f64 az[4]{}, bz[2]{}, af[4]{}, bf[2]{}, cf[2]{}, df[1]{};
    f64 at[4]{}, bt[2]{}, ct[2]{}, dt[1]{};
    keel::discard(ctl::c2d_zoh(mat(ac_d, 2, 2), mat(bc_d, 2, 1), ts, mut_mat(az, 2, 2), mut_mat(bz, 2, 1)));
    keel::discard(ctl::c2d_foh(mat(ac_d, 2, 2), mat(bc_d, 2, 1), mat(cc_d, 1, 2), mat(dc_d, 1, 1), ts,
                       mut_mat(af, 2, 2), mut_mat(bf, 2, 1), mut_mat(cf, 1, 2), mut_mat(df, 1, 1)));
    keel::discard(ctl::c2d_tustin(mat(ac_d, 2, 2), mat(bc_d, 2, 1), mat(cc_d, 1, 2), mat(dc_d, 1, 1), ts,
                          mut_mat(at, 2, 2), mut_mat(bt, 2, 1), mut_mat(ct, 1, 2),
                          mut_mat(dt, 1, 1)));
    print_f64_vec("C2D_ZOH_A", az);
    print_f64_vec("C2D_ZOH_B", bz);
    print_f64_vec("C2D_FOH_A", af);
    print_f64_vec("C2D_FOH_B", bf);
    print_f64_vec("C2D_FOH_C", cf);
    print_f64_vec("C2D_FOH_D", df);
    print_f64_vec("C2D_TUSTIN_A", at);
    print_f64_vec("C2D_TUSTIN_B", bt);
    print_f64_vec("C2D_TUSTIN_C", ct);
    print_f64_vec("C2D_TUSTIN_D", dt);

    const Result<ctl::StateSpace> d2cz = ctl::d2c_zoh(mat(az, 2, 2), bz, cc_d, 0.0, ts);
    print_f64_vec("D2C_ZOH_A", d2cz.value().a.as_ref());
    print_f64_vec("D2C_ZOH_B", d2cz.value().b.as_ref());

    const Result<ctl::StateSpace> d2ct = ctl::d2c_tustin(mat(at, 2, 2), bt, ct, dt[0], ts);
    print_f64_vec("D2C_TUSTIN_A", d2ct.value().a.as_ref());
    print_f64_vec("D2C_TUSTIN_B", d2ct.value().b.as_ref());
    print_f64_vec("D2C_TUSTIN_C", d2ct.value().c.as_ref());
    const f64 dct_v[1] = {d2ct.value().d};
    print_f64_vec("D2C_TUSTIN_D", dct_v);

    // 8. simulate_siso & step_info (underdamped 2nd-order: 4 / (s^2 + 1.2s + 4))
    const f64 num_s[1] = {4.0};
    const f64 den_s[3] = {1.0, 1.2, 4.0};
    const Result<ctl::StateSpace> ssu_res = ctl::tf2ss(num_s, den_s);
    const ctl::StateSpace& ssu = ssu_res.value();
    f64 t_sim[201]{}, u_sim[201]{}, y_sim[201]{};
    for (usize i = 0; i < 201; ++i) {
        t_sim[i] = 0.05 * as<f64>(i);
        u_sim[i] = 1.0;
    }
    keel::discard(ctl::simulate_siso(ssu.a_view(), ssu.b.as_ref(), ssu.c.as_ref(), ssu.d, 0.0, t_sim,
                             u_sim, {}, y_sim));
    print_f64_vec("STEP_2ND", y_sim);

    const Result<ctl::StepInfo> si_res = ctl::step_info(t_sim, y_sim);
    const ctl::StepInfo& si = si_res.value();
    const f64 si_v[5] = {si.rise_time, si.settling_time, si.overshoot, si.peak, si.peak_time};
    print_f64_vec("STEPINFO_2ND", si_v);

    // 9. damp, bode_tf, nyquist_tf, rlocus_tf, allmargin_tf
    const c64 dpoles_c[2] = {c64(-0.6, 1.9078784028338913), c64(-2.0, 0.0)};
    const c64 dpoles_d[2] = {c64(0.8, 0.3), c64(0.0, 0.0)};
    f64 wnc[2]{}, zc[2]{}, wnd[2]{}, zd[2]{};
    keel::discard(ctl::damp(dpoles_c, 0.0, wnc, zc));
    keel::discard(ctl::damp(dpoles_d, 0.1, wnd, zd));
    print_f64_vec("DAMP_C_WN", wnc);
    print_f64_vec("DAMP_C_Z", zc);
    print_f64_vec("DAMP_D_WN", wnd);
    print_f64_vec("DAMP_D_Z", zd);

    const f64 nb[2] = {2.0, 1.0};
    const f64 db[4] = {1.0, 3.0, 3.0, 1.0};
    const f64 wb[5] = {0.1, 0.5, 1.0, 2.0, 10.0};
    f64 bmag[5]{}, bph[5]{}, nre[5]{}, nim[5]{};
    keel::discard(ctl::bode_tf(nb, db, wb, 0.0, bmag, bph));
    keel::discard(ctl::nyquist_tf(nb, db, wb, 0.0, nre, nim));
    print_f64_vec("BODE_MAG", bmag);
    print_f64_vec("BODE_PH", bph);
    print_f64_vec("NYQ_RE", nre);
    print_f64_vec("NYQ_IM", nim);

    const f64 nam[1] = {5.0};
    const f64 dam[4] = {1.0, 3.0, 3.0, 1.0};
    const Result<ctl::AllMarginResult> am_res = ctl::allmargin_tf(nam, dam);
    const ctl::AllMarginResult& am = am_res.value();
    const f64 am_v[5] = {
        am.gain_margin.empty() ? 0.0 : am.gain_margin[0],
        am.gm_frequency.empty() ? 0.0 : am.gm_frequency[0],
        am.phase_margin.empty() ? 0.0 : am.phase_margin[0],
        am.pm_frequency.empty() ? 0.0 : am.pm_frequency[0],
        am.delay_margin.empty() ? 0.0 : am.delay_margin[0],
    };
    print_f64_vec("ALLMARGIN", am_v);

    // 10. hinfnorm (continuous SISO, MIMO 2x2 with D, discrete)
    const f64 h_siso =
        ctl::hinfnorm(ssu.a_view(), ssu.b_view(), ssu.c_view(), ssu.d_view(), false).value();
    const f64 am2[4] = {-1.0, -2.0, 0.5, -3.0};
    const f64 bm2[4] = {1.0, 0.0, 0.5, 1.0};
    const f64 cm2[4] = {1.0, 0.5, 0.0, 1.0};
    const f64 dm2[4] = {0.2, -0.1, 0.3, 0.4};
    const f64 h_mimo =
        ctl::hinfnorm(mat(am2, 2, 2), mat(bm2, 2, 2), mat(cm2, 2, 2), mat(dm2, 2, 2), false)
            .value();
    const f64 h_disc =
        ctl::hinfnorm(mat(ad2, 2, 2), mat(bg, 2, 1), mat(cg, 1, 2), mat(dd_nz, 1, 1), true)
            .value();
    const f64 hinf_v[3] = {h_siso, h_mimo, h_disc};
    print_f64_vec("HINFNORM", hinf_v);
}

void test_interconnect_ss2ss_and_riccati_poles() {
    const f64 n1[2] = {1.0, 2.0};
    const f64 d1[2] = {1.0, 3.0};
    const f64 n2[1] = {4.0};
    const f64 d2[2] = {1.0, 1.0};
    auto fb = ctl::tf_feedback(n1, d1, n2, d2, -1.0);
    CHECK(fb.is_ok() && fb->den.size() == 3u);
    CHECK_NEAR(fb->den[2], 3.0 + 8.0, 1e-12);

    const f64 a_ss[4] = {-1.0, 0.0, 0.0, -2.0};
    const f64 b_ss[2] = {1.0, 1.0};
    const f64 c_ss[2] = {1.0, 2.0};
    const f64 t_ss[4] = {2.0, 0.0, 0.0, 0.5};
    f64 ao[4]{}, bo[2]{}, co[2]{};
    CHECK(ctl::ss_similarity_transform(mat(a_ss, 2, 2), mat(b_ss, 2, 1), mat(c_ss, 1, 2),
                                       mat(t_ss, 2, 2), mut_mat(ao, 2, 2), mut_mat(bo, 2, 1),
                                       mut_mat(co, 1, 2))
              .is_ok());
    CHECK_NEAR(bo[0], 2.0, 1e-12);
    CHECK_NEAR(co[0], 0.5, 1e-12);

    const f64 q_ss[4] = {1000.0, 0.0, 0.0, 1000.0};
    const f64 r_ss[1] = {0.01};
    f64 xo[4]{}, go[2]{};
    c64 lo[2]{};
    CHECK(ctl::care_with_poles(mat(a_ss, 2, 2), mat(b_ss, 2, 1), mat(q_ss, 2, 2), mat(r_ss, 1, 1),
                               mut_mat(xo, 2, 2), mut_mat(go, 1, 2), lo)
              .is_ok());
    CHECK(lo[0].real() < 0.0 && lo[1].real() < 0.0);

    // Rational polynomial helpers, pole stability, modred, complex sim, transpose_2d
    const f64 p_lead[4] = {0.0, 0.0, 2.0, 3.0};
    const ArrayRef<f64> stripped = ctl::poly_strip_leading(p_lead);
    CHECK(stripped.size() == 2u && stripped[0] == 2.0 && stripped[1] == 3.0);

    const f64 p_zero[3] = {0.0, 0.0, 0.0};
    CHECK(ctl::poly_strip_leading(p_zero).size() == 1u);

    auto pmul = ctl::poly_mul(stripped, stripped);
    CHECK(pmul.is_ok() && pmul->size() == 3u && pmul.value()[0] == 4.0 && pmul.value()[2] == 9.0);

    const f64 p_sub[2] = {2.0, 1.0};
    auto padd = ctl::poly_add_scaled(stripped, p_sub, -1.0);
    CHECK(padd.is_ok() && padd->size() == 1u && padd.value()[0] == 2.0);

    const f64 pn[1] = {2.0}, pd[2] = {1.0, 1.0};
    auto ppow = ctl::poly_pow_rational(pn, pd, -2);
    CHECK(ppow.is_ok() && ppow->den.size() == 1u && ppow->den[0] == 4.0 && ppow->num.size() == 3u);

    const c64 cont_stable[2] = {c64(-0.5, 1.0), c64(-0.5, -1.0)};
    const c64 cont_unstable[1] = {c64(0.0, 1.0)};
    const c64 disc_stable[1] = {c64(0.5, 0.5)};
    CHECK(ctl::are_poles_stable(cont_stable, false));
    CHECK(!ctl::are_poles_stable(cont_unstable, false));
    CHECK(ctl::are_poles_stable(disc_stable, true));

    const f64 am[4] = {-1.0, 0.0, 0.0, -2.0};
    const f64 bm[2] = {1.0, 2.0};
    const f64 cm[2] = {3.0, 4.0};
    const f64 dm[1] = {0.5};
    const f64 elim[1] = {2.0};
    auto mres = ctl::modred_truncate(mat(am, 2, 2), mat(bm, 2, 1), mat(cm, 1, 2), mat(dm, 1, 1), 1u, 1u, elim);
    CHECK(mres.is_ok() && mres->nk == 1u);
    CHECK_NEAR(mres->a[0], -1.0, 1e-12);
    CHECK_NEAR(mres->b[0], 1.0, 1e-12);
    CHECK_NEAR(mres->c[0], 3.0, 1e-12);
    CHECK_NEAR(mres->d[0], 0.5, 1e-12);

    const f64 ts_grid[3] = {0.0, 1.0, 2.0};
    const c64 u_c[3] = {c64(1.0, 2.0), c64(1.0, 2.0), c64(1.0, 2.0)};
    c64 y_c[3]{}, x_c[3]{};
    const f64 a1[1] = {0.5}, b1[1] = {1.0}, c1[1] = {1.0};
    CHECK(ctl::simulate_siso_complex(mat(a1, 1, 1), b1, c1, 0.0, 1.0, ts_grid, u_c, {}, y_c, mut_mat(x_c, 3, 1))
              .is_ok());
    CHECK_NEAR(y_c[1].real(), 1.0, 1e-12);
    CHECK_NEAR(y_c[1].imag(), 2.0, 1e-12);

    const f64 src2[4] = {1.0, 2.0, 3.0, 4.0};
    f64 dst2[4]{};
    CHECK(ctl::transpose_2d(mat(src2, 2, 2), mut_mat(dst2, 2, 2)).is_ok());
    CHECK_NEAR(dst2[1], 3.0, 1e-12);
    CHECK_NEAR(dst2[2], 2.0, 1e-12);
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }

    test_numerics();
    test_lyapunov();
    test_riccati();
    test_acker();
    test_state_gram_covar();
    test_conversion_and_minreal();
    test_discretize();
    test_response_and_stepinfo();
    test_freq_margins_and_hinfnorm();
    test_hardening_regressions();
    test_interconnect_ss2ss_and_riccati_poles();

    if (g_failures == 0) {
        keel::println("ALL stem::control TESTS PASSED");
        return 0;
    }
    keel::eprintln("TOTAL FAILURES: %d", g_failures);
    return 1;
}
