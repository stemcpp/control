#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"

using namespace keel;

namespace stem::control {

namespace {

Result<Array<f64>> mul_mat(
    ArrayRef<f64> a,
    usize ra,
    usize ca,
    ArrayRef<f64> b,
    usize cb,
    Allocator* alloc,
    keel::linalg::MatrixTranspose ta = keel::linalg::MatrixTranspose::NoTrans,
    keel::linalg::MatrixTranspose tb = keel::linalg::MatrixTranspose::NoTrans
) {
    const usize rows_a = (ta == keel::linalg::MatrixTranspose::NoTrans) ? ra : ca;
    const usize cols_a = (ta == keel::linalg::MatrixTranspose::NoTrans) ? ca : ra;
    const usize rows_b = (tb == keel::linalg::MatrixTranspose::NoTrans) ? ca : cb;
    const usize cols_b = (tb == keel::linalg::MatrixTranspose::NoTrans) ? cb : ca;
    Array<f64> c(ra * cb, 0.0, alloc);
    if (ra == 0 || ca == 0 || cb == 0) {
        return c;
    }
    KEEL_TRY(keel::linalg::matmul(
        MatRef<f64>(a, rows_a, cols_a),
        ta,
        MatRef<f64>(b, rows_b, cols_b),
        tb,
        MutMatRef<f64>(c.as_mut_ref(), ra, cb)
    ));
    return c;
}

bool invert_mat(ArrayRef<f64> a, usize n, Array<f64>& out, Allocator* alloc) {
    out = Array<f64>(n * n, 0.0, alloc);
    if (n == 0) return true;
    return detail::invert_square(
               MatRef<f64>(a, n, n), MutMatRef<f64>(out.as_mut_ref(), n, n), alloc
           )
        .is_ok();
}

// Exact largest singular value via SVD.
Result<f64> sigma_max(ArrayRef<f64> m, usize r, usize c, Allocator* alloc) {
    if (r == 0 || c == 0) {
        return 0.0;
    }
    const usize mn = keel::min(r, c);
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> s(mn, 0.0, sa);
    KEEL_TRY(keel::linalg::svd_values(MatRef<f64>(m, r, c), s.as_mut_ref(), sa));
    return s[0];
}

// Eigenvalues via real Schur decomposition (accurate for arbitrary order n).
Result<Array<c64>> eig_via_schur(ArrayRef<f64> m, usize n, Allocator* alloc) {
    Array<c64> ev(alloc);
    ev.reserve(n);
    if (n == 0) {
        return ev;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> u(n * n, 0.0, sa);
    Array<f64> t(n * n, 0.0, sa);
    KEEL_TRY(keel::linalg::schur_real(
        MatRef<f64>(m, n, n),
        MutMatRef<f64>(u.as_mut_ref(), n, n),
        MutMatRef<f64>(t.as_mut_ref(), n, n),
        sa
    ));

    usize i = 0;
    while (i < n) {
        if (i + 1 < n && t[i * n + (i + 1)] != 0.0) {
            const f64 a11 = t[i * n + i];
            const f64 a12 = t[(i + 1) * n + i];
            const f64 a21 = t[i * n + (i + 1)];
            const f64 a22 = t[(i + 1) * n + (i + 1)];
            const f64 tr = 0.5 * (a11 + a22);
            const f64 diff = 0.5 * (a11 - a22);
            const f64 disc = diff * diff + a12 * a21;
            if (disc < 0.0) {
                const f64 im = keel::sqrt(-disc);
                ev.push_back(c64(tr, im));
                ev.push_back(c64(tr, -im));
            } else {
                const f64 rt = keel::sqrt(disc);
                ev.push_back(c64(tr + rt, 0.0));
                ev.push_back(c64(tr - rt, 0.0));
            }
            i += 2;
        } else {
            ev.push_back(c64(t[i * n + i], 0.0));
            ++i;
        }
    }
    return ev;
}

Result<bool> has_imag_eig(
    ArrayRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<f64> c,
    ArrayRef<f64> d,
    usize n,
    usize m,
    usize p,
    f64 gamma,
    f64 sig_d,
    Allocator* alloc,
    f64* w_peak_out = nullptr
) {
    if (gamma <= sig_d * (1.0 + 1e-12)) {
        if (w_peak_out) *w_peak_out = Limits<f64>::infinity();
        return true;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    using keel::linalg::MatrixTranspose;
    KEEL_TRY_ASSIGN(const Array<f64> dtd,
                    mul_mat(d, m, p, d, m, sa, MatrixTranspose::Trans, MatrixTranspose::NoTrans));
    Array<f64> r(m * m, 0.0, sa);
    for (usize i = 0; i < m * m; ++i) {
        r[i] = -dtd[i];
    }
    for (usize i = 0; i < m; ++i) {
        r[i * m + i] += gamma * gamma;
    }
    Array<f64> ri(sa);
    if (!invert_mat(r.as_ref(), m, ri, sa)) {
        return true;
    }

    // Abar = A + B * Ri * D^T * C
    KEEL_TRY_ASSIGN(
        const Array<f64> ri_dt,
        mul_mat(ri.as_ref(), m, m, d, p, sa, MatrixTranspose::NoTrans, MatrixTranspose::Trans));
    KEEL_TRY_ASSIGN(const Array<f64> b_ri_dt, mul_mat(b, n, m, ri_dt.as_ref(), p, sa));
    KEEL_TRY_ASSIGN(Array<f64> abar, mul_mat(b_ri_dt.as_ref(), n, p, c, n, sa));
    for (usize i = 0; i < n * n; ++i) {
        abar[i] += a[i];
    }

    // B * Ri * B^T
    KEEL_TRY_ASSIGN(
        const Array<f64> ri_bt,
        mul_mat(ri.as_ref(), m, m, b, n, sa, MatrixTranspose::NoTrans, MatrixTranspose::Trans));
    KEEL_TRY_ASSIGN(const Array<f64> b_ri_bt, mul_mat(b, n, m, ri_bt.as_ref(), n, sa));

    // C^T * (I + D * Ri * D^T) * C
    KEEL_TRY_ASSIGN(const Array<f64> d_ri, mul_mat(d, p, m, ri.as_ref(), m, sa));
    KEEL_TRY_ASSIGN(
        Array<f64> d_ri_dt,
        mul_mat(d_ri.as_ref(), p, m, d, p, sa, MatrixTranspose::NoTrans, MatrixTranspose::Trans));
    for (usize i = 0; i < p; ++i) {
        d_ri_dt[i * p + i] += 1.0;
    }
    KEEL_TRY_ASSIGN(const Array<f64> mid_c, mul_mat(d_ri_dt.as_ref(), p, p, c, n, sa));
    KEEL_TRY_ASSIGN(
        const Array<f64> cmid,
        mul_mat(c, n, p, mid_c.as_ref(), n, sa, MatrixTranspose::Trans, MatrixTranspose::NoTrans));

    // Assemble 2n x 2n Hamiltonian M(gamma) = [Abar, B*Ri*B^T; -Cmid, -Abar^T].
    const usize k = 2 * n;
    Array<f64> ham(k * k, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            ham[j * k + i] = abar[j * n + i];
            ham[(n + j) * k + i] = b_ri_bt[j * n + i];
            ham[j * k + (n + i)] = -cmid[j * n + i];
            ham[(n + j) * k + (n + i)] = -abar[i * n + j];
        }
    }

    KEEL_TRY_ASSIGN(const Array<c64> ev, eig_via_schur(ham.as_ref(), k, sa));
    f64 scale = 1.0;
    for (usize i = 0; i < ev.size(); ++i) {
        scale = keel::max(scale, keel::abs(ev[i]));
    }
    const f64 tol = 1e-8 * scale;
    bool found = false;
    f64 best_im = 0.0;
    for (usize i = 0; i < ev.size(); ++i) {
        if (keel::abs(ev[i].real()) < tol && keel::abs(ev[i].imag()) > tol) {
            found = true;
            best_im = keel::max(best_im, keel::abs(ev[i].imag()));
        }
    }
    if (found && w_peak_out) {
        *w_peak_out = best_im;
    }
    return found;
}

} // namespace

Result<HinfNormResult> hinfnorm_peak(
    MatRef<f64> a_in,
    MatRef<f64> b_in,
    MatRef<f64> c_in,
    MatRef<f64> d_in,
    bool discrete,
    f64 tol,
    Allocator* alloc
) {
    if (!keel::is_finite(tol) || tol <= 0.0) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n = 0, m = 0, p = 0;
    if (!detail::resolve_ss_dims(a_in, b_in, c_in, d_in, n, m, p, true)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n > 0 && (n > Limits<usize>::kMax / 4u || (2u * n) > Limits<usize>::kMax / (2u * n))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a_in) || !detail::all_finite_mat(b_in) ||
        !detail::all_finite_mat(c_in) || !detail::all_finite_mat(d_in)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const f64 inf = Limits<f64>::infinity();

    Array<f64> d(p * m, 0.0, sa);
    if (!d_in.empty()) {
        for (usize j = 0; j < m; ++j) {
            for (usize i = 0; i < p; ++i) d[j * p + i] = d_in(i, j);
        }
    }

    KEEL_TRY_ASSIGN(f64 sig_d, sigma_max(d.as_ref(), p, m, sa));
    if (n == 0) {
        return HinfNormResult{sig_d, 0.0};
    }

    Array<f64> a = Array<f64>::from(ArrayRef<f64>(a_in.data(), n * n), sa);
    Array<f64> b = Array<f64>::from(ArrayRef<f64>(b_in.data(), n * m), sa);
    Array<f64> c = Array<f64>::from(ArrayRef<f64>(c_in.data(), p * n), sa);

    if (discrete) {
        KEEL_TRY_ASSIGN(const Array<c64> ev, eig_via_schur(a.as_ref(), n, sa));
        f64 max_abs = 0.0;
        for (usize i = 0; i < ev.size(); ++i) {
            max_abs = keel::max(max_abs, keel::abs(ev[i]));
        }
        if (max_abs >= 1.0 - 1e-9) {
            return HinfNormResult{inf, Limits<f64>::quiet_nan()};
        }

        // Isometric bilinear transform z = (1 + s) / (1 - s).
        Array<f64> mat_m = Array<f64>::from(a.as_ref(), sa);
        Array<f64> a_minus_i = Array<f64>::from(a.as_ref(), sa);
        for (usize i = 0; i < n; ++i) {
            mat_m[i + i * n] += 1.0;
            a_minus_i[i + i * n] -= 1.0;
        }
        Array<f64> mi(sa);
        if (!invert_mat(mat_m.as_ref(), n, mi, sa)) {
            return HinfNormResult{inf, Limits<f64>::quiet_nan()};
        }
        KEEL_TRY_ASSIGN(Array<f64> ac, mul_mat(a_minus_i.as_ref(), n, n, mi.as_ref(), n, sa));
        KEEL_TRY_ASSIGN(Array<f64> mi_b, mul_mat(mi.as_ref(), n, n, b.as_ref(), m, sa));
        KEEL_TRY_ASSIGN(Array<f64> c_mi, mul_mat(c.as_ref(), p, n, mi.as_ref(), n, sa));
        KEEL_TRY_ASSIGN(const Array<f64> c_mi_b, mul_mat(c.as_ref(), p, n, mi_b.as_ref(), m, sa));
        for (usize i = 0; i < mi_b.size(); ++i) mi_b[i] *= kSqrt2;
        for (usize i = 0; i < c_mi.size(); ++i) c_mi[i] *= kSqrt2;
        Array<f64> dc(p * m, 0.0, sa);
        for (usize i = 0; i < p * m; ++i) dc[i] = d[i] - c_mi_b[i];

        a = keel::move(ac);
        b = keel::move(mi_b);
        c = keel::move(c_mi);
        d = keel::move(dc);
        KEEL_TRY_ASSIGN(sig_d, sigma_max(d.as_ref(), p, m, sa));
    } else {
        KEEL_TRY_ASSIGN(const Array<c64> ev, eig_via_schur(a.as_ref(), n, sa));
        f64 max_re = -inf;
        for (usize i = 0; i < ev.size(); ++i) {
            max_re = keel::max(max_re, ev[i].real());
        }
        if (max_re >= -1e-9) {
            return HinfNormResult{inf, Limits<f64>::quiet_nan()};
        }
    }

    // Lower bracket from max(sigma_max(D), sigma_max(G(0))).
    f64 lb = sig_d;
    f64 best_w = 0.0;
    {
        Array<f64> ai(sa);
        if (invert_mat(a.as_ref(), n, ai, sa)) {
            KEEL_TRY_ASSIGN(const Array<f64> ai_b, mul_mat(ai.as_ref(), n, n, b.as_ref(), m, sa));
            KEEL_TRY_ASSIGN(const Array<f64> c_ai_b,
                            mul_mat(c.as_ref(), p, n, ai_b.as_ref(), m, sa));
            Array<f64> g0(p * m, 0.0, sa);
            for (usize i = 0; i < p * m; ++i) {
                g0[i] = d[i] - c_ai_b[i];
            }
            KEEL_TRY_ASSIGN(const f64 sig_g0, sigma_max(g0.as_ref(), p, m, sa));
            lb = keel::max(lb, sig_g0);
        }
    }

    f64 lo = lb;
    f64 hi = (lb > 0.0 ? lb : 1.0) * (1.0 + 1e-6) + 1e-300;
    i32 grow = 0;
    for (;;) {
        KEEL_TRY_ASSIGN(const bool has_im,
                        has_imag_eig(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), n, m, p, hi,
                                     sig_d, sa));
        if (!has_im) break;
        hi *= 2.0;
        if (++grow > 80) {
            return HinfNormResult{inf, Limits<f64>::quiet_nan()};
        }
    }

    const f64 eff_tol = keel::min(tol, 1e-11);
    for (i32 it = 0; it < 200; ++it) {
        const f64 mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) {
            break;
        }
        f64 w_mid = 0.0;
        KEEL_TRY_ASSIGN(const bool has_im,
                        has_imag_eig(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), n, m, p, mid,
                                     sig_d, sa, &w_mid));
        if (has_im) {
            lo = mid;
            best_w = w_mid;
        } else {
            hi = mid;
        }
        if (hi - lo <= eff_tol * (1.0 + hi)) {
            break;
        }
    }
    if (best_w == 0.0) {
        f64 w_probe = 0.0;
        const bool hit = has_imag_eig(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), n, m, p,
                                      lo * (1.0 - 1e-10), sig_d, sa, &w_probe)
                             .value_or(false);
        if (hit && keel::is_finite(w_probe)) {
            best_w = w_probe;
        }
    }
    const f64 norm_val = 0.5 * (lo + hi);
    const f64 fpeak = discrete ? (2.0 * keel::atan(best_w)) : best_w;
    return HinfNormResult{norm_val, fpeak};
}

Result<f64> hinfnorm(
    MatRef<f64> a_in,
    MatRef<f64> b_in,
    MatRef<f64> c_in,
    MatRef<f64> d_in,
    bool discrete,
    Allocator* alloc
) {
    KEEL_TRY_ASSIGN(const HinfNormResult res, hinfnorm_peak(a_in, b_in, c_in, d_in, discrete, 1e-6, alloc));
    return res.norm;
}

} // namespace stem::control
