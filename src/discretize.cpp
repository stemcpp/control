#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "stem/poly.h"

using namespace keel;

namespace stem::control {

Error c2d_zoh(
    MatRef<f64> a,
    MatRef<f64> b,
    f64 ts,
    MutMatRef<f64> ad_out,
    MutMatRef<f64> bd_out,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0) || a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (n == 0) {
        return (b.empty() && ad_out.empty() && bd_out.empty())
                   ? Error::ok()
                   : Error{ErrorCode::InvalidArgument};
    }
    if (ad_out.rows() != n || ad_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize m = 0;
    if (!b.empty()) {
        if (b.rows() != n) return Error{ErrorCode::InvalidArgument};
        m = b.cols();
        if (bd_out.rows() != n || bd_out.cols() != m) return Error{ErrorCode::InvalidArgument};
    } else if (!bd_out.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }

    if (n > Limits<usize>::kMax - m) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize aug = n + m;
    if (aug > Limits<usize>::kMax / aug) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(b)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> mat(aug * aug, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            mat[j * aug + i] = a(i, j) * ts;
        }
    }
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < n; ++i) {
            mat[(n + j) * aug + i] = b(i, j) * ts;
        }
    }
    Array<f64> e(aug * aug, 0.0, sa);
    const Error err = keel::linalg::expm(
        MatRef<f64>(mat.as_ref(), aug, aug), MutMatRef<f64>(e.as_mut_ref(), aug, aug), sa
    );
    if (!err.is_ok()) {
        return err;
    }
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            ad_out(i, j) = e[j * aug + i];
        }
    }
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < n; ++i) {
            bd_out(i, j) = e[(n + j) * aug + i];
        }
    }
    return Error::ok();
}

Error c2d_foh(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    f64 ts,
    MutMatRef<f64> ad_out,
    MutMatRef<f64> bd_out,
    MutMatRef<f64> cd_out,
    MutMatRef<f64> dd_out,
    MutMatRef<f64> g_out,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n = 0, m = 0, p = 0;
    if (!detail::resolve_ss_dims(a, b, c, d, n, m, p, false)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if ((n > 0 && (ad_out.rows() != n || ad_out.cols() != n)) || (n == 0 && !ad_out.empty()) ||
        (n > 0 && m > 0 && (bd_out.rows() != n || bd_out.cols() != m)) ||
        ((n == 0 || m == 0) && !bd_out.empty()) ||
        (p > 0 && n > 0 && (cd_out.rows() != p || cd_out.cols() != n)) ||
        ((p == 0 || n == 0) && !cd_out.empty()) ||
        (p > 0 && m > 0 && (dd_out.rows() != p || dd_out.cols() != m)) ||
        ((p == 0 || m == 0) && !dd_out.empty())) {
        return Error{ErrorCode::InvalidArgument};
    }
    const bool want_g = !g_out.empty();
    if (want_g) {
        if (n == 0 || n > Limits<usize>::kMax - m || g_out.rows() != n || g_out.cols() != (n + m)) {
            return Error{ErrorCode::InvalidArgument};
        }
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(b) || !detail::all_finite_mat(c) ||
        !detail::all_finite_mat(d)) {
        return Error{ErrorCode::InvalidArgument};
    }

    // Copy C and D via scratch in case of in-place aliasing between (c, d) and (cd_out, dd_out).
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> c_copy = Array<f64>::from(ArrayRef<f64>(c.data(), p * n), sa);
    Array<f64> d_copy = Array<f64>::from(ArrayRef<f64>(d.data(), p * m), sa);

    for (usize col = 0; col < n; ++col) {
        for (usize row = 0; row < p; ++row) {
            cd_out(row, col) = c_copy[col * p + row];
        }
    }
    for (usize col = 0; col < m; ++col) {
        for (usize row = 0; row < p; ++row) {
            dd_out(row, col) = d_copy[col * p + row];
        }
    }
    if (want_g) {
        for (usize col = 0; col < n + m; ++col) {
            for (usize row = 0; row < n; ++row) {
                g_out(row, col) = (row == col) ? 1.0 : 0.0;
            }
        }
    }
    if (n == 0) {
        return Error::ok();
    }
    if (m > Limits<usize>::kMax / 2u || n > Limits<usize>::kMax - 2u * m) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize aug = n + 2 * m;
    if (aug > Limits<usize>::kMax / aug) {
        return Error{ErrorCode::InvalidArgument};
    }

    Array<f64> mat(aug * aug, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            mat[j * aug + i] = a(i, j) * ts;
        }
    }
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < n; ++i) {
            mat[(n + j) * aug + i] = b(i, j) * ts;
        }
        mat[(n + m + j) * aug + (n + j)] = ts;
    }

    Array<f64> e(aug * aug, 0.0, sa);
    const Error err = keel::linalg::expm(
        MatRef<f64>(mat.as_ref(), aug, aug), MutMatRef<f64>(e.as_mut_ref(), aug, aug), sa
    );
    if (!err.is_ok()) {
        return err;
    }

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            ad_out(i, j) = e[j * aug + i];
        }
    }

    for (usize j = 0; j < m; ++j) {
        for (usize r = 0; r < n; ++r) {
            const f64 g1 = e[(n + j) * aug + r];
            const f64 g2 = e[(n + m + j) * aug + r];
            f64 phi_g2 = 0.0;
            for (usize k = 0; k < n; ++k) {
                phi_g2 += ad_out(r, k) * e[(n + m + j) * aug + k];
            }
            bd_out(r, j) = g1 + phi_g2 / ts - g2 / ts;
            if (want_g) {
                g_out(r, n + j) = -g2 / ts;
            }
        }
        for (usize row = 0; row < p; ++row) {
            f64 cg2 = 0.0;
            for (usize k = 0; k < n; ++k) {
                cg2 += c_copy[k * p + row] * e[(n + m + j) * aug + k];
            }
            dd_out(row, j) += cg2 / ts;
        }
    }
    return Error::ok();
}

Error c2d_tustin(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    f64 ts,
    MutMatRef<f64> ad_out,
    MutMatRef<f64> bd_out,
    MutMatRef<f64> cd_out,
    MutMatRef<f64> dd_out,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n = 0, m = 0, p = 0;
    if (!detail::resolve_ss_dims(a, b, c, d, n, m, p, false)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if ((n > 0 && (ad_out.rows() != n || ad_out.cols() != n)) || (n == 0 && !ad_out.empty()) ||
        (n > 0 && m > 0 && (bd_out.rows() != n || bd_out.cols() != m)) ||
        ((n == 0 || m == 0) && !bd_out.empty()) ||
        (p > 0 && n > 0 && (cd_out.rows() != p || cd_out.cols() != n)) ||
        ((p == 0 || n == 0) && !cd_out.empty()) ||
        (p > 0 && m > 0 && (dd_out.rows() != p || dd_out.cols() != m)) ||
        ((p == 0 || m == 0) && !dd_out.empty())) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(b) || !detail::all_finite_mat(c) ||
        !detail::all_finite_mat(d)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) {
        for (usize j = 0; j < m; ++j) {
            for (usize i = 0; i < p; ++i) {
                dd_out(i, j) = d(i, j);
            }
        }
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const f64 half_ts = 0.5 * ts;
    const f64 s_ts = keel::sqrt(ts);

    Array<f64> m_minus(n * n, 0.0, sa);
    Array<f64> m_plus(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            m_minus[j * n + i] = -a(i, j) * half_ts;
            m_plus[j * n + i] = a(i, j) * half_ts;
        }
    }
    for (usize i = 0; i < n; ++i) {
        m_minus[i * n + i] += 1.0;
        m_plus[i * n + i] += 1.0;
    }

    // Ad = inv(M_minus) * M_plus
    Array<f64> lu = Array<f64>::from(m_minus.as_ref(), sa);
    Array<f64> ad_tmp = Array<f64>::from(m_plus.as_ref(), sa);
    Error err = detail::solve_square_in_place(
        MutMatRef<f64>(lu.as_mut_ref(), n, n),
        MutMatRef<f64>(ad_tmp.as_mut_ref(), n, n),
        sa
    );
    if (!err.is_ok()) return err;

    // Y = inv(M_minus) * B  (n x m);  Bd = sqrt(Ts) * Y
    Array<f64> y(n * m, 0.0, sa);
    if (m > 0) {
        lu = Array<f64>::from(m_minus.as_ref(), sa);
        for (usize j = 0; j < m; ++j) {
            for (usize i = 0; i < n; ++i) {
                y[j * n + i] = b(i, j);
            }
        }
        err = detail::solve_square_in_place(
            MutMatRef<f64>(lu.as_mut_ref(), n, n),
            MutMatRef<f64>(y.as_mut_ref(), n, m),
            sa
        );
        if (!err.is_ok()) return err;
    }

    // Cd = sqrt(Ts) * C * inv(M_minus)
    Array<f64> cd_tmp(p * n, 0.0, sa);
    if (p > 0) {
        Array<f64> mt(n * n, 0.0, sa);
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                mt[i * n + j] = m_minus[j * n + i];
            }
        }
        Array<f64> z(n * p, 0.0, sa);
        for (usize row = 0; row < p; ++row) {
            for (usize col = 0; col < n; ++col) {
                z[row * n + col] = c(row, col);
            }
        }
        err = detail::solve_square_in_place(
            MutMatRef<f64>(mt.as_mut_ref(), n, n),
            MutMatRef<f64>(z.as_mut_ref(), n, p),
            sa
        );
        if (!err.is_ok()) return err;
        for (usize col = 0; col < n; ++col) {
            for (usize row = 0; row < p; ++row) {
                cd_tmp[col * p + row] = s_ts * z[row * n + col];
            }
        }
    }

    // Dd = D + (Ts / 2) * C * Y (read C and D before writing outputs in case of aliasing)
    Array<f64> dd_tmp(p * m, 0.0, sa);
    if (p > 0 && m > 0) {
        Array<f64> cy(p * m, 0.0, sa);
        err = keel::linalg::matmul(
            c, MatRef<f64>(y.as_ref(), n, m), MutMatRef<f64>(cy.as_mut_ref(), p, m)
        );
        if (!err.is_ok()) return err;
        for (usize j = 0; j < m; ++j) {
            for (usize i = 0; i < p; ++i) {
                dd_tmp[j * p + i] = d(i, j) + half_ts * cy[j * p + i];
            }
        }
    }

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) ad_out(i, j) = ad_tmp[j * n + i];
    }
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < n; ++i) bd_out(i, j) = s_ts * y[j * n + i];
    }
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < p; ++i) cd_out(i, j) = cd_tmp[j * p + i];
    }
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < p; ++i) dd_out(i, j) = dd_tmp[j * p + i];
    }
    return Error::ok();
}

Result<StateSpace> d2c_zoh(
    MatRef<f64> ad,
    ArrayRef<f64> bd,
    ArrayRef<f64> cd,
    f64 dd,
    f64 ts,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0) || !keel::is_finite(dd) || ad.rows() != ad.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = ad.rows();
    if (bd.size() < n || cd.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    StateSpace out;
    if (n == 0) {
        out.n = 0;
        out.a = Array<f64>(alloc);
        out.b = Array<f64>(alloc);
        out.c = Array<f64>(alloc);
        out.d = dd;
        return out;
    }
    if (!detail::all_finite_mat(ad) || !detail::all_finite(bd.slice(0, n)) ||
        !detail::all_finite(cd.slice(0, n))) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const usize m = n + 1;
    Array<c64> phi(m * m, c64(0.0, 0.0), sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            phi[j * m + i] = c64(ad(i, j), 0.0);
        }
    }
    for (usize i = 0; i < n; ++i) {
        phi[n * m + i] = c64(bd[i], 0.0);
    }
    phi[n * m + n] = c64(1.0, 0.0);

    Array<c64> log_phi(m * m, c64(0.0, 0.0), sa);
    const Error log_err = keel::linalg::logm(
        MatRef<c64>(phi.as_ref(), m, m), MutMatRef<c64>(log_phi.as_mut_ref(), m, m), sa
    );
    if (!log_err.is_ok()) {
        return Error{ErrorCode::Singular};
    }

    bool has_imag = false;
    for (usize j = 0; j <= n; ++j) {
        for (usize i = 0; i < n; ++i) {
            const c64 v = log_phi[j * m + i];
            if (!keel::is_finite(v.real()) || !keel::is_finite(v.imag())) {
                return Error{ErrorCode::Singular};
            }
            if (keel::abs(v.imag()) > 1e-9) {
                has_imag = true;
            }
        }
    }

    if (!has_imag) {
        out.n = n;
        out.a = Array<f64>(n * n, 0.0, alloc);
        out.b = Array<f64>(n, 0.0, alloc);
        out.c = Array<f64>(n, 0.0, alloc);
        out.d = dd;
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                out.a[j * n + i] = log_phi[j * m + i].real() / ts;
            }
        }
        for (usize i = 0; i < n; ++i) {
            out.b[i] = log_phi[n * m + i].real() / ts;
            out.c[i] = cd[i];
        }
        return out;
    }

    // Negative real discrete eigenvalues produce complex logm entries:
    // expand complex state z = x_R + i*x_I into real 2n-dimensional system.
    const usize n2 = 2 * n;
    out.n = n2;
    out.a = Array<f64>(n2 * n2, 0.0, alloc);
    out.b = Array<f64>(n2, 0.0, alloc);
    out.c = Array<f64>(n2, 0.0, alloc);
    out.d = dd;
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            const f64 ar = log_phi[j * m + i].real() / ts;
            const f64 ai = log_phi[j * m + i].imag() / ts;
            out.a[j * n2 + i] = ar;
            out.a[(j + n) * n2 + i] = -ai;
            out.a[j * n2 + (i + n)] = ai;
            out.a[(j + n) * n2 + (i + n)] = ar;
        }
    }
    for (usize i = 0; i < n; ++i) {
        out.b[i] = log_phi[n * m + i].real() / ts;
        out.b[i + n] = log_phi[n * m + i].imag() / ts;
        out.c[i] = cd[i];
    }
    return out;
}

Result<StateSpace> d2c_tustin(
    MatRef<f64> ad,
    ArrayRef<f64> bd,
    ArrayRef<f64> cd,
    f64 dd,
    f64 ts,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0) || !keel::is_finite(dd) || ad.rows() != ad.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = ad.rows();
    if (bd.size() < n || cd.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    StateSpace out;
    if (n == 0) {
        out.n = 0;
        out.a = Array<f64>(alloc);
        out.b = Array<f64>(alloc);
        out.c = Array<f64>(alloc);
        out.d = dd;
        return out;
    }
    if (!detail::all_finite_mat(ad) || !detail::all_finite(bd.slice(0, n)) ||
        !detail::all_finite(cd.slice(0, n))) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> a_plus(n * n, 0.0, sa);
    Array<f64> a_minus(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            a_plus[j * n + i] = ad(i, j);
            a_minus[j * n + i] = ad(i, j);
        }
    }
    for (usize i = 0; i < n; ++i) {
        a_plus[i * n + i] += 1.0;
        a_minus[i * n + i] -= 1.0;
    }

    // Ac = (2 / Ts) * inv(Ad + I) * (Ad - I)
    Array<f64> lu = Array<f64>::from(a_plus.as_ref(), sa);
    Array<f64> ac_tmp = Array<f64>::from(a_minus.as_ref(), alloc);
    Error err = detail::solve_square_in_place(
        MutMatRef<f64>(lu.as_mut_ref(), n, n),
        MutMatRef<f64>(ac_tmp.as_mut_ref(), n, n),
        sa
    );
    if (!err.is_ok()) return err;
    const f64 scale_a = 2.0 / ts;
    for (usize i = 0; i < n * n; ++i) {
        ac_tmp[i] *= scale_a;
    }

    // Bc = (2 / sqrt(Ts)) * inv(Ad + I) * Bd
    lu = Array<f64>::from(a_plus.as_ref(), sa);
    Array<f64> bc_tmp = Array<f64>::from(bd.slice(0, n), alloc);
    err = detail::solve_square_in_place(
        MutMatRef<f64>(lu.as_mut_ref(), n, n),
        MutMatRef<f64>(bc_tmp.as_mut_ref(), n, 1),
        sa
    );
    if (!err.is_ok()) return err;
    const f64 inv_sqrt_ts = 2.0 / keel::sqrt(ts);
    for (usize i = 0; i < n; ++i) {
        bc_tmp[i] *= inv_sqrt_ts;
    }

    // Cc = (2 / sqrt(Ts)) * Cd * inv(Ad + I)
    Array<f64> apt(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            apt[i * n + j] = a_plus[j * n + i];
        }
    }
    Array<f64> cc_tmp = Array<f64>::from(cd.slice(0, n), alloc);
    err = detail::solve_square_in_place(
        MutMatRef<f64>(apt.as_mut_ref(), n, n),
        MutMatRef<f64>(cc_tmp.as_mut_ref(), n, 1),
        sa
    );
    if (!err.is_ok()) return err;
    for (usize i = 0; i < n; ++i) {
        cc_tmp[i] *= inv_sqrt_ts;
    }

    // Dc = Dd - (Ts / 4) * Cc * (Ad + I) * Bc
    f64 cab = 0.0;
    for (usize i = 0; i < n; ++i) {
        f64 s = 0.0;
        for (usize j = 0; j < n; ++j) {
            s += a_plus[j * n + i] * bc_tmp[j];
        }
        cab += cc_tmp[i] * s;
    }

    out.n = n;
    out.a = keel::move(ac_tmp);
    out.b = keel::move(bc_tmp);
    out.c = keel::move(cc_tmp);
    out.d = dd - (0.25 * ts) * cab;
    return out;
}

namespace {

c64 eval_poly_c64(ArrayRef<f64> p, c64 x) noexcept {
    c64 y(0.0, 0.0);
    for (usize i = 0; i < p.size(); ++i) y = y * x + p[i];
    return y;
}

f64 match_dc_gain_ratio(ArrayRef<f64> num_ref, ArrayRef<f64> den_ref, bool ref_discrete,
                        ArrayRef<f64> num_tgt, ArrayRef<f64> den_tgt, f64 ts) noexcept {
    constexpr f64 kTests[6] = {0.0, 1e-2, 0.1, 0.5, 1.0, 2.0};
    for (usize i = 0; i < 6u; ++i) {
        const f64 w = kTests[i] / (ts > 1.0 ? ts : 1.0);
        const c64 s_ct(0.0, w);
        const c64 z_dt = keel::polar(1.0, w * ts);
        const c64 q_ref = ref_discrete ? z_dt : s_ct;
        const c64 q_tgt = ref_discrete ? s_ct : z_dt;
        const c64 n1 = eval_poly_c64(num_ref, q_ref);
        const c64 d1 = eval_poly_c64(den_ref, q_ref);
        const c64 n2 = eval_poly_c64(num_tgt, q_tgt);
        const c64 d2 = eval_poly_c64(den_tgt, q_tgt);
        if (keel::abs(d1) > 1e-10 && keel::abs(d2) > 1e-10 &&
            keel::abs(n1) > 1e-14 && keel::abs(n2) > 1e-14) {
            return ((n1 / d1) / (n2 / d2)).real();
        }
    }
    return 1.0;
}

} // namespace

Result<TransferFunction> c2d_matched(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    f64 ts,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0) || !detail::all_finite(num) || !detail::all_finite(den)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> num_s = poly_strip_leading(num);
    const ArrayRef<f64> den_s = poly_strip_leading(den);
    if (den_s.empty() || den_s[0] == 0.0 || num_s.size() > den_s.size()) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    KEEL_TRY_ASSIGN(const Array<c64> z_c, stem::poly::roots(num_s, sa));
    KEEL_TRY_ASSIGN(const Array<c64> p_c, stem::poly::roots(den_s, sa));

    const usize extra_z = (p_c.size() > z_c.size() + 1u) ? (p_c.size() - z_c.size() - 1u) : 0u;
    Array<c64> z_d(z_c.size() + extra_z, c64(-1.0, 0.0), sa);
    for (usize i = 0; i < z_c.size(); ++i) {
        z_d[i] = keel::exp(z_c[i] * ts);
    }
    Array<c64> p_d(p_c.size(), c64(0.0, 0.0), sa);
    for (usize i = 0; i < p_c.size(); ++i) {
        p_d[i] = keel::exp(p_c[i] * ts);
    }

    TransferFunction out(alloc);
    out.num = stem::poly::from_roots(z_d.as_ref(), alloc);
    out.den = stem::poly::from_roots(p_d.as_ref(), alloc);
    const f64 gain = match_dc_gain_ratio(num_s, den_s, false, out.num.as_ref(), out.den.as_ref(), ts);
    for (usize i = 0; i < out.num.size(); ++i) {
        out.num[i] *= gain;
    }
    return out;
}

Result<TransferFunction> d2c_matched(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    f64 ts,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0) || !detail::all_finite(num) || !detail::all_finite(den)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> num_s = poly_strip_leading(num);
    const ArrayRef<f64> den_s = poly_strip_leading(den);
    if (den_s.empty() || den_s[0] == 0.0 || num_s.size() > den_s.size()) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    KEEL_TRY_ASSIGN(const Array<c64> z_d, stem::poly::roots(num_s, sa));
    KEEL_TRY_ASSIGN(const Array<c64> p_d, stem::poly::roots(den_s, sa));

    Array<c64> z_c(sa);
    z_c.reserve(z_d.size());
    for (usize i = 0; i < z_d.size(); ++i) {
        if (keel::abs(z_d[i] + c64(1.0, 0.0)) <= 1e-6) {
            continue;
        }
        if (keel::abs(z_d[i]) <= 1e-12) {
            return Error{ErrorCode::InvalidArgument};
        }
        z_c.push_back(keel::log(z_d[i]) / ts);
    }

    Array<c64> p_c(p_d.size(), c64(0.0, 0.0), sa);
    for (usize i = 0; i < p_d.size(); ++i) {
        if (keel::abs(p_d[i]) <= 1e-12 || (p_d[i].real() < 0.0 && keel::abs(p_d[i].imag()) <= 1e-10)) {
            return Error{ErrorCode::InvalidArgument};
        }
        p_c[i] = keel::log(p_d[i]) / ts;
    }

    TransferFunction out(alloc);
    out.num = stem::poly::from_roots(z_c.as_ref(), alloc);
    out.den = stem::poly::from_roots(p_c.as_ref(), alloc);
    const f64 gain = match_dc_gain_ratio(num_s, den_s, true, out.num.as_ref(), out.den.as_ref(), ts);
    for (usize i = 0; i < out.num.size(); ++i) {
        out.num[i] *= gain;
    }
    return out;
}

Result<MimoStateSpace> d2c_zoh_mimo(
    MatRef<f64> ad,
    MatRef<f64> bd,
    MatRef<f64> cd,
    MatRef<f64> dd,
    f64 ts,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n = 0, nu = 0, ny = 0;
    if (!detail::resolve_ss_dims(ad, bd, cd, dd, n, nu, ny, true) ||
        !detail::all_finite_mat(ad) || !detail::all_finite_mat(bd) ||
        !detail::all_finite_mat(cd) || !detail::all_finite_mat(dd)) {
        return Error{ErrorCode::InvalidArgument};
    }
    MimoStateSpace out(alloc);
    out.n = n;
    out.ny = ny;
    out.nu = nu;
    out.c = Array<f64>(ny * n, 0.0, alloc);
    out.d = Array<f64>(ny * nu, 0.0, alloc);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < ny; ++i) out.c[j * ny + i] = cd(i, j);
    }
    for (usize j = 0; j < nu; ++j) {
        for (usize i = 0; i < ny; ++i) out.d[j * ny + i] = dd.empty() ? 0.0 : dd(i, j);
    }
    if (n == 0) {
        out.a = Array<f64>(alloc);
        out.b = Array<f64>(alloc);
        return out;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const usize aug = n + nu;
    Array<c64> phi(aug * aug, c64(0.0, 0.0), sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) phi[j * aug + i] = c64(ad(i, j), 0.0);
    }
    for (usize j = 0; j < nu; ++j) {
        for (usize i = 0; i < n; ++i) phi[(n + j) * aug + i] = c64(bd(i, j), 0.0);
        phi[(n + j) * aug + (n + j)] = c64(1.0, 0.0);
    }
    Array<c64> log_phi(aug * aug, c64(0.0, 0.0), sa);
    const Error log_err = keel::linalg::logm(
        MatRef<c64>(phi.as_ref(), aug, aug), MutMatRef<c64>(log_phi.as_mut_ref(), aug, aug), sa
    );
    if (!log_err.is_ok()) {
        return Error{ErrorCode::Singular};
    }
    for (usize j = 0; j < aug; ++j) {
        for (usize i = 0; i < n; ++i) {
            if (!keel::is_finite(log_phi[j * aug + i].real()) ||
                keel::abs(log_phi[j * aug + i].imag()) > 1e-8) {
                return Error{ErrorCode::Singular};
            }
        }
    }
    out.a = Array<f64>(n * n, 0.0, alloc);
    out.b = Array<f64>(n * nu, 0.0, alloc);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) out.a[j * n + i] = log_phi[j * aug + i].real() / ts;
    }
    for (usize j = 0; j < nu; ++j) {
        for (usize i = 0; i < n; ++i) out.b[j * n + i] = log_phi[(n + j) * aug + i].real() / ts;
    }
    return out;
}

Result<MimoStateSpace> d2c_tustin_mimo(
    MatRef<f64> ad,
    MatRef<f64> bd,
    MatRef<f64> cd,
    MatRef<f64> dd,
    f64 ts,
    Allocator* alloc
) {
    if (!keel::is_finite(ts) || !(ts > 0.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n = 0, nu = 0, ny = 0;
    if (!detail::resolve_ss_dims(ad, bd, cd, dd, n, nu, ny, true) ||
        !detail::all_finite_mat(ad) || !detail::all_finite_mat(bd) ||
        !detail::all_finite_mat(cd) || !detail::all_finite_mat(dd)) {
        return Error{ErrorCode::InvalidArgument};
    }
    MimoStateSpace out(alloc);
    out.n = n;
    out.ny = ny;
    out.nu = nu;
    out.d = Array<f64>(ny * nu, 0.0, alloc);
    for (usize j = 0; j < nu; ++j) {
        for (usize i = 0; i < ny; ++i) out.d[j * ny + i] = dd.empty() ? 0.0 : dd(i, j);
    }
    if (n == 0) {
        out.a = Array<f64>(alloc);
        out.b = Array<f64>(alloc);
        out.c = Array<f64>(alloc);
        return out;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> a_plus(n * n, 0.0, sa);
    Array<f64> a_minus(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            a_plus[j * n + i] = ad(i, j);
            a_minus[j * n + i] = ad(i, j);
        }
        a_plus[j * n + j] += 1.0;
        a_minus[j * n + j] -= 1.0;
    }

    out.a = Array<f64>(a_minus.size(), 0.0, alloc);
    for (usize i = 0; i < a_minus.size(); ++i) out.a[i] = a_minus[i];
    Array<f64> lu = Array<f64>::from(a_plus.as_ref(), sa);
    KEEL_TRY(detail::solve_square_in_place(
        MutMatRef<f64>(lu.as_mut_ref(), n, n), MutMatRef<f64>(out.a.as_mut_ref(), n, n), sa));
    const f64 scale_a = 2.0 / ts;
    for (usize i = 0; i < out.a.size(); ++i) out.a[i] *= scale_a;

    out.b = Array<f64>(n * nu, 0.0, alloc);
    if (nu > 0) {
        lu = Array<f64>::from(a_plus.as_ref(), sa);
        for (usize j = 0; j < nu; ++j) {
            for (usize i = 0; i < n; ++i) out.b[j * n + i] = bd(i, j);
        }
        KEEL_TRY(detail::solve_square_in_place(
            MutMatRef<f64>(lu.as_mut_ref(), n, n), MutMatRef<f64>(out.b.as_mut_ref(), n, nu), sa));
        const f64 scale_b = 2.0 / keel::sqrt(ts);
        for (usize i = 0; i < out.b.size(); ++i) out.b[i] *= scale_b;
    }

    out.c = Array<f64>(ny * n, 0.0, alloc);
    if (ny > 0) {
        Array<f64> apt(n * n, 0.0, sa);
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) apt[i * n + j] = a_plus[j * n + i];
        }
        Array<f64> ct(n * ny, 0.0, sa);
        for (usize row = 0; row < ny; ++row) {
            for (usize col = 0; col < n; ++col) ct[row * n + col] = cd(row, col);
        }
        KEEL_TRY(detail::solve_square_in_place(
            MutMatRef<f64>(apt.as_mut_ref(), n, n), MutMatRef<f64>(ct.as_mut_ref(), n, ny), sa));
        const f64 scale_c = 2.0 / keel::sqrt(ts);
        for (usize row = 0; row < ny; ++row) {
            for (usize col = 0; col < n; ++col) out.c[col * ny + row] = ct[row * n + col] * scale_c;
        }
    }

    if (ny > 0 && nu > 0) {
        // Dc = Dd - 0.5 * sqrt(Ts) * Cc * Bd
        const f64 scale_d = 0.5 * keel::sqrt(ts);
        for (usize j = 0; j < nu; ++j) {
            for (usize i = 0; i < ny; ++i) {
                f64 s = 0.0;
                for (usize k = 0; k < n; ++k) s += out.c[k * ny + i] * bd(k, j);
                out.d[j * ny + i] -= scale_d * s;
            }
        }
    }
    return out;
}

} // namespace stem::control
