#include "stem/control.h"

#include "control_internal.h"
#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "stem/poly.h"

using namespace keel;

namespace stem::control {

namespace {

[[nodiscard]] f64 frob_norm(ArrayRef<f64> a) noexcept {
    f64 mx = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 v = keel::abs(a[i]);
        if (!keel::is_finite(v)) return Limits<f64>::quiet_nan();
        if (v > mx) mx = v;
    }
    if (mx == 0.0) return 0.0;
    const f64 inv = 1.0 / mx;
    f64 s = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 u = a[i] * inv;
        s += u * u;
    }
    return mx * keel::sqrt(s);
}

bool matsign(MutArrayRef<f64> z, usize k, Allocator* scratch_alloc) {
    const usize k2 = k * k;
    constexpr f64 tol = 1e-13;
    Array<f64> zi(k2, 0.0, scratch_alloc);
    Array<f64> zn(k2, 0.0, scratch_alloc);

    bool converged = false;
    for (i32 iter = 0; iter < 200; ++iter) {
        const Error inv_err = detail::invert_square(
            MatRef<f64>(ArrayRef<f64>(z), k, k), MutMatRef<f64>(zi.as_mut_ref(), k, k), scratch_alloc
        );
        if (!inv_err.is_ok()) {
            return false;
        }
        const f64 nz = frob_norm(z);
        const f64 nzi = frob_norm(zi.as_ref());
        if (!keel::is_finite(nz) || !keel::is_finite(nzi) || nz == 0.0 || nzi == 0.0) {
            return false;
        }
        const f64 c = keel::sqrt(nzi / nz);
        if (!keel::is_finite(c) || c == 0.0) {
            return false;
        }
        f64 max_diff = 0.0;
        f64 max_val = 0.0;
        for (usize i = 0; i < k2; ++i) {
            const f64 v = 0.5 * (c * z[i] + zi[i] / c);
            if (!keel::is_finite(v)) return false;
            zn[i] = v;
            const f64 d = keel::abs(v - z[i]);
            if (d > max_diff) max_diff = d;
            const f64 av = keel::abs(v);
            if (av > max_val) max_val = av;
        }
        for (usize i = 0; i < k2; ++i) z[i] = zn[i];
        if (max_diff <= tol * keel::max(max_val, 1.0)) {
            converged = true;
            break;
        }
    }
    return converged;
}

bool subspace_to_x(ArrayRef<f64> s, usize n, MutMatRef<f64> x_out, Allocator* scratch_alloc) {
    const usize k = 2 * n;
    Array<f64> w1(k * n, 0.0, scratch_alloc);
    Array<f64> w2(k * n, 0.0, scratch_alloc);

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            const f64 z11 = s[j * k + i];
            const f64 z12 = s[(n + j) * k + i];
            const f64 z21 = s[j * k + (n + i)];
            const f64 z22 = s[(n + j) * k + (n + i)];
            w1[j * k + i] = z12;
            w1[j * k + (n + i)] = z22 + (i == j ? 1.0 : 0.0);
            w2[j * k + i] = -(z11 + (i == j ? 1.0 : 0.0));
            w2[j * k + (n + i)] = -z21;
        }
    }

    const MatRef<f64> w1_mat(w1.as_ref(), k, n);
    const MatRef<f64> w2_mat(w2.as_ref(), k, n);

    Array<f64> lhs(n * n, 0.0, scratch_alloc);
    Array<f64> rhs(n * n, 0.0, scratch_alloc);
    if (!keel::linalg::matmul(
             w1_mat,
             keel::linalg::MatrixTranspose::Trans,
             w1_mat,
             keel::linalg::MatrixTranspose::NoTrans,
             MutMatRef<f64>(lhs.as_mut_ref(), n, n)
         )
             .is_ok()) {
        return false;
    }
    if (!keel::linalg::matmul(
             w1_mat,
             keel::linalg::MatrixTranspose::Trans,
             w2_mat,
             keel::linalg::MatrixTranspose::NoTrans,
             MutMatRef<f64>(rhs.as_mut_ref(), n, n)
         )
             .is_ok()) {
        return false;
    }
    if (!detail::solve_square_in_place(
             MutMatRef<f64>(lhs.as_mut_ref(), n, n),
             MutMatRef<f64>(rhs.as_mut_ref(), n, n),
             scratch_alloc
         )
             .is_ok()) {
        return false;
    }

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            x_out(i, j) = 0.5 * (rhs[j * n + i] + rhs[i * n + j]);
        }
    }
    return true;
}

bool check_riccati_dims(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> q,
    MatRef<f64> r,
    MutMatRef<f64> x_out,
    MutMatRef<f64> g_out,
    usize& n_out,
    usize& m_out
) noexcept {
    if (a.rows() != a.cols() || r.rows() != r.cols()) return false;
    const usize n = a.rows();
    const usize m = r.rows();
    if (q.rows() != n || q.cols() != n || x_out.rows() != n || x_out.cols() != n) return false;
    if (n > 0) {
        if (n > Limits<usize>::kMax / 4u || (2u * n) > Limits<usize>::kMax / (2u * n)) return false;
        if (m > 0) {
            if (b.rows() != n || b.cols() != m) return false;
        } else if (!b.empty()) {
            return false;
        }
        if (!g_out.empty() && (g_out.rows() != m || g_out.cols() != n)) return false;
    } else if (!b.empty() || !g_out.empty()) {
        return false;
    }
    n_out = n;
    m_out = m;
    return true;
}

} // namespace

Error care(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> q,
    MatRef<f64> r,
    MutMatRef<f64> x_out,
    MutMatRef<f64> g_out,
    Allocator* alloc
) {
    usize n = 0, m = 0;
    if (!check_riccati_dims(a, b, q, r, x_out, g_out, n, m)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(b) || !detail::all_finite_mat(q) ||
        !detail::all_finite_mat(r)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<f64> ri(m * m, 0.0, sa);
    Array<f64> gbr(n * n, 0.0, sa);
    if (m > 0) {
        if (!detail::invert_square(r, MutMatRef<f64>(ri.as_mut_ref(), m, m), sa).is_ok()) {
            return Error{ErrorCode::Singular};
        }
        Array<f64> ri_bt(m * n, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(
            MatRef<f64>(ri.as_ref(), m, m),
            keel::linalg::MatrixTranspose::NoTrans,
            b,
            keel::linalg::MatrixTranspose::Trans,
            MutMatRef<f64>(ri_bt.as_mut_ref(), m, n)
        ));
        KEEL_TRY(keel::linalg::matmul(
            b, MatRef<f64>(ri_bt.as_ref(), m, n), MutMatRef<f64>(gbr.as_mut_ref(), n, n)
        ));
    }

    const usize k = 2 * n;
    Array<f64> h(k * k, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            h[j * k + i] = a(i, j);
            h[(n + j) * k + i] = -gbr[j * n + i];
            h[j * k + (n + i)] = -q(i, j);
            h[(n + j) * k + (n + i)] = -a(j, i);
        }
    }

    if (!matsign(h.as_mut_ref(), k, sa)) {
        return Error{ErrorCode::NotConverged};
    }
    if (!subspace_to_x(h.as_ref(), n, x_out, sa)) {
        return Error{ErrorCode::Singular};
    }

    if (!g_out.empty() && m > 0) {
        Array<f64> bt_x(m * n, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(
            b,
            keel::linalg::MatrixTranspose::Trans,
            x_out.as_ref(),
            keel::linalg::MatrixTranspose::NoTrans,
            MutMatRef<f64>(bt_x.as_mut_ref(), m, n)
        ));
        KEEL_TRY(keel::linalg::matmul(
            MatRef<f64>(ri.as_ref(), m, m), MatRef<f64>(bt_x.as_ref(), m, n), g_out
        ));
    }
    return Error::ok();
}

Error dare(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> q,
    MatRef<f64> r,
    MutMatRef<f64> x_out,
    MutMatRef<f64> g_out,
    Allocator* alloc
) {
    usize n = 0, m = 0;
    if (!check_riccati_dims(a, b, q, r, x_out, g_out, n, m)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(b) || !detail::all_finite_mat(q) ||
        !detail::all_finite_mat(r)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<f64> ri(m * m, 0.0, sa);
    Array<f64> gbr(n * n, 0.0, sa);
    if (m > 0) {
        if (!detail::invert_square(r, MutMatRef<f64>(ri.as_mut_ref(), m, m), sa).is_ok()) {
            return Error{ErrorCode::Singular};
        }
        Array<f64> ri_bt(m * n, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(
            MatRef<f64>(ri.as_ref(), m, m),
            keel::linalg::MatrixTranspose::NoTrans,
            b,
            keel::linalg::MatrixTranspose::Trans,
            MutMatRef<f64>(ri_bt.as_mut_ref(), m, n)
        ));
        KEEL_TRY(keel::linalg::matmul(
            b, MatRef<f64>(ri_bt.as_ref(), m, n), MutMatRef<f64>(gbr.as_mut_ref(), n, n)
        ));
    }

    // Symplectic pencil M - lambda * L with M = [A, 0; -Q, I], L = [I, G; 0, A^T].
    // Direct Cayley transform C = (M + L)^{-1} (M - L) works even for singular A.
    const usize k = 2 * n;
    Array<f64> mpl(k * k, 0.0, sa);
    Array<f64> cayley(k * k, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            const f64 eye = (i == j) ? 1.0 : 0.0;
            mpl[j * k + i] = a(i, j) + eye;
            mpl[(n + j) * k + i] = gbr[j * n + i];
            mpl[j * k + (n + i)] = -q(i, j);
            mpl[(n + j) * k + (n + i)] = eye + a(j, i);

            cayley[j * k + i] = a(i, j) - eye;
            cayley[(n + j) * k + i] = -gbr[j * n + i];
            cayley[j * k + (n + i)] = -q(i, j);
            cayley[(n + j) * k + (n + i)] = eye - a(j, i);
        }
    }

    if (!detail::solve_square_in_place(
             MutMatRef<f64>(mpl.as_mut_ref(), k, k),
             MutMatRef<f64>(cayley.as_mut_ref(), k, k),
             sa
         )
             .is_ok()) {
        return Error{ErrorCode::Singular};
    }

    if (!matsign(cayley.as_mut_ref(), k, sa)) {
        return Error{ErrorCode::NotConverged};
    }
    if (!subspace_to_x(cayley.as_ref(), n, x_out, sa)) {
        return Error{ErrorCode::Singular};
    }

    if (!g_out.empty() && m > 0) {
        Array<f64> xb(n * m, 0.0, sa);
        Array<f64> bt_xb(m * m, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(x_out.as_ref(), b, MutMatRef<f64>(xb.as_mut_ref(), n, m)));
        KEEL_TRY(keel::linalg::matmul(
            b,
            keel::linalg::MatrixTranspose::Trans,
            MatRef<f64>(xb.as_ref(), n, m),
            keel::linalg::MatrixTranspose::NoTrans,
            MutMatRef<f64>(bt_xb.as_mut_ref(), m, m)
        ));

        Array<f64> lhs(m * m, 0.0, sa);
        for (usize j = 0; j < m; ++j) {
            for (usize i = 0; i < m; ++i) {
                lhs[j * m + i] = r(i, j) + bt_xb[j * m + i];
            }
        }

        Array<f64> bt_x(m * n, 0.0, sa);
        Array<f64> bt_xa(m * n, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(
            b,
            keel::linalg::MatrixTranspose::Trans,
            x_out.as_ref(),
            keel::linalg::MatrixTranspose::NoTrans,
            MutMatRef<f64>(bt_x.as_mut_ref(), m, n)
        ));
        KEEL_TRY(keel::linalg::matmul(
            MatRef<f64>(bt_x.as_ref(), m, n), a, MutMatRef<f64>(bt_xa.as_mut_ref(), m, n)
        ));

        if (!detail::solve_square_in_place(
                 MutMatRef<f64>(lhs.as_mut_ref(), m, m),
                 MutMatRef<f64>(bt_xa.as_mut_ref(), m, n),
                 sa
             )
                 .is_ok()) {
            return Error{ErrorCode::Singular};
        }
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < m; ++i) {
                g_out(i, j) = bt_xa[j * m + i];
            }
        }
    }
    return Error::ok();
}

namespace {

Error compute_closed_loop_poles(MatRef<f64> a, MatRef<f64> b, MatRef<f64> g,
                                MutArrayRef<c64> l_out, Allocator* alloc) {
    const usize n = a.rows();
    const usize m = b.cols();
    if (l_out.size() < n) return Error{ErrorCode::InvalidArgument};
    if (n == 0u) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> bg(n * n, 0.0, sa);
    if (m > 0u) {
        KEEL_TRY(keel::linalg::matmul(b, g, MutMatRef<f64>(bg.as_mut_ref(), n, n)));
    }
    Array<f64> acl(n * n, 0.0, sa);
    const f64* a_ptr = a.data();
    for (usize i = 0u; i < n * n; ++i) acl[i] = a_ptr[i] - bg[i];

    Array<f64> cp(n + 1u, 0.0, sa);
    KEEL_TRY(char_poly(MatRef<f64>(acl.as_ref(), n, n), cp.as_mut_ref(), sa));
    KEEL_TRY_ASSIGN(Array<c64> rts, stem::poly::roots(cp.as_ref(), sa));
    const usize nr = keel::min(n, rts.size());
    for (usize i = 0u; i < nr; ++i) l_out[i] = rts[i];
    for (usize i = nr; i < n; ++i) l_out[i] = c64(0.0, 0.0);

    for (usize i = 0u; i + 1u < n; ++i) {
        if (l_out[i].imag() < 0.0 && l_out[i + 1u].imag() > 0.0 &&
            keel::abs(l_out[i].real() - l_out[i + 1u].real()) <=
                1e-9 * (1.0 + keel::abs(l_out[i].real())) &&
            keel::abs(l_out[i].imag() + l_out[i + 1u].imag()) <=
                1e-9 * (1.0 + keel::abs(l_out[i].imag()))) {
            keel::swap(l_out[i], l_out[i + 1u]);
            ++i;
        }
    }
    return Error::ok();
}

} // namespace

Error care_with_poles(MatRef<f64> a, MatRef<f64> b, MatRef<f64> q, MatRef<f64> r,
                      MutMatRef<f64> x_out, MutMatRef<f64> g_out, MutArrayRef<c64> l_out,
                      Allocator* alloc) {
    usize n = 0u, m = 0u;
    if (!check_riccati_dims(a, b, q, r, x_out, g_out, n, m)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> q_scaled = Array<f64>::from(ArrayRef<f64>(q.data(), n * n), sa);
    Array<f64> r_scaled = Array<f64>::from(ArrayRef<f64>(r.data(), m * m), sa);

    f64 gamma = 1.0;
    bool scaled = false;
    if (m > 0u) {
        const f64 q_norm = frob_norm(q_scaled.as_ref());
        Array<f64> r_lu = r_scaled.clone(sa);
        Array<f64> bt(m * n, 0.0, sa);
        for (usize j = 0u; j < m; ++j) {
            for (usize i = 0u; i < n; ++i) {
                bt[i * m + j] = b(i, j);
            }
        }
        if (!detail::solve_square_in_place(
                 MutMatRef<f64>(r_lu.as_mut_ref(), m, m),
                 MutMatRef<f64>(bt.as_mut_ref(), m, n), sa)
                 .is_ok()) {
            return Error{ErrorCode::Singular, 1}; // distinct code for singular R
        }
        Array<f64> gbr(n * n, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(
            b, MatRef<f64>(bt.as_ref(), m, n), MutMatRef<f64>(gbr.as_mut_ref(), n, n)));
        const f64 g_norm = frob_norm(gbr.as_ref());
        if (keel::is_finite(q_norm) && keel::is_finite(g_norm) && q_norm > 0.0 && g_norm > 0.0) {
            const f64 candidate = keel::sqrt(q_norm / g_norm);
            if (keel::is_finite(candidate) && (candidate > 10.0 || candidate < 0.1)) {
                gamma = candidate;
                const f64 inv_g = 1.0 / gamma;
                for (usize i = 0u; i < q_scaled.size(); ++i) q_scaled[i] *= inv_g;
                for (usize i = 0u; i < r_scaled.size(); ++i) r_scaled[i] *= inv_g;
                scaled = true;
            }
        }
        KEEL_TRY(care(a, b, MatRef<f64>(q_scaled.as_ref(), n, n),
                      MatRef<f64>(r_scaled.as_ref(), m, m), x_out, g_out, sa));
        if (scaled) {
            for (usize i = 0u; i < n * n; ++i) x_out.data()[i] *= gamma;
        }
    }
    if (!l_out.empty()) {
        KEEL_TRY(compute_closed_loop_poles(a, b, g_out.as_ref(), l_out, sa));
    }
    return Error::ok();
}

Error dare_with_poles(MatRef<f64> a, MatRef<f64> b, MatRef<f64> q, MatRef<f64> r,
                      MutMatRef<f64> x_out, MutMatRef<f64> g_out, MutArrayRef<c64> l_out,
                      Allocator* alloc) {
    usize n = 0u, m = 0u;
    if (!check_riccati_dims(a, b, q, r, x_out, g_out, n, m)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    if (m > 0u) {
        const Error st = dare(a, b, q, r, x_out, g_out, sa);
        if (!st.is_ok()) {
            Array<f64> r_lu = Array<f64>::from(ArrayRef<f64>(r.data(), m * m), sa);
            Array<i32> piv(m, 0, sa);
            if (!keel::linalg::lu_factor(MutMatRef<f64>(r_lu.as_mut_ref(), m, m), piv.as_mut_ref())
                     .is_ok()) {
                return Error{ErrorCode::Singular, 1}; // distinct code for singular R
            }
            return st;
        }
    }
    if (!l_out.empty()) {
        KEEL_TRY(compute_closed_loop_poles(a, b, g_out.as_ref(), l_out, sa));
    }
    return Error::ok();
}

namespace {

Error solve_general_riccati_transform(
    MatRef<f64> a, MatRef<f64> b, MatRef<f64> q, MatRef<f64> r,
    MatRef<f64> s, MatRef<f64> e, bool discrete,
    MutMatRef<f64> x_out, MutMatRef<f64> g_out, MutArrayRef<c64> l_out,
    Allocator* alloc
) {
    const usize n = a.rows();
    const usize m = r.rows();
    if (a.cols() != n || r.cols() != m || q.rows() != n || q.cols() != n ||
        x_out.rows() != n || x_out.cols() != n ||
        (!g_out.empty() && (g_out.rows() != m || g_out.cols() != n)) ||
        (!s.empty() && (s.rows() != n || s.cols() != m)) ||
        (!e.empty() && (e.rows() != n || e.cols() != n))) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m > 0 && (b.rows() != n || b.cols() != m)) return Error{ErrorCode::InvalidArgument};
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(b) || !detail::all_finite_mat(q) ||
        !detail::all_finite_mat(r) || !detail::all_finite_mat(s) || !detail::all_finite_mat(e)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) return Error::ok();
    if (s.empty() && e.empty()) {
        return discrete ? dare_with_poles(a, b, q, r, x_out, g_out, l_out, alloc)
                        : care_with_poles(a, b, q, r, x_out, g_out, l_out, alloc);
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<f64> a_s = Array<f64>::from(ArrayRef<f64>(a.data(), n * n), sa);
    Array<f64> b_s = (m > 0) ? Array<f64>::from(ArrayRef<f64>(b.data(), n * m), sa) : Array<f64>(sa);
    Array<f64> q_s = Array<f64>::from(ArrayRef<f64>(q.data(), n * n), sa);

    if (!s.empty() && m > 0) {
        // rinv_st = R^{-1} * S^T  (m x n)
        Array<f64> st(m * n, 0.0, sa);
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < m; ++i) st[j * m + i] = s(j, i);
        }
        Array<f64> r_lu = Array<f64>::from(ArrayRef<f64>(r.data(), m * m), sa);
        if (!detail::solve_square_in_place(
                MutMatRef<f64>(r_lu.as_mut_ref(), m, m),
                MutMatRef<f64>(st.as_mut_ref(), m, n), sa).is_ok()) {
            return Error{ErrorCode::Singular, 1};
        }
        // A_s -= B * rinv_st, Q_s -= S * rinv_st
        Array<f64> brs(n * n, 0.0, sa);
        Array<f64> srs(n * n, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(b, MatRef<f64>(st.as_ref(), m, n), MutMatRef<f64>(brs.as_mut_ref(), n, n)));
        KEEL_TRY(keel::linalg::matmul(s, MatRef<f64>(st.as_ref(), m, n), MutMatRef<f64>(srs.as_mut_ref(), n, n)));
        for (usize i = 0; i < n * n; ++i) {
            a_s[i] -= brs[i];
            q_s[i] -= srs[i];
        }
        for (usize j = 0; j < n; ++j) {
            for (usize i = j + 1; i < n; ++i) {
                const f64 sym = 0.5 * (q_s[j * n + i] + q_s[i * n + j]);
                q_s[j * n + i] = sym;
                q_s[i * n + j] = sym;
            }
        }
    }

    Array<f64> e_inv(e.empty() ? 0 : (n * n), 0.0, sa);
    if (!e.empty()) {
        if (!detail::invert_square(e, MutMatRef<f64>(e_inv.as_mut_ref(), n, n), sa).is_ok()) {
            return Error{ErrorCode::Singular};
        }
        Array<f64> a_eff(n * n, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(
            MatRef<f64>(e_inv.as_ref(), n, n), MatRef<f64>(a_s.as_ref(), n, n),
            MutMatRef<f64>(a_eff.as_mut_ref(), n, n)));
        a_s = keel::move(a_eff);
        if (m > 0) {
            Array<f64> b_eff(n * m, 0.0, sa);
            KEEL_TRY(keel::linalg::matmul(
                MatRef<f64>(e_inv.as_ref(), n, n), MatRef<f64>(b_s.as_ref(), n, m),
                MutMatRef<f64>(b_eff.as_mut_ref(), n, m)));
            b_s = keel::move(b_eff);
        }
    }

    Array<f64> x_e(n * n, 0.0, sa);
    Array<f64> g_tmp(m * n, 0.0, sa);
    const MatRef<f64> a1(a_s.as_ref(), n, n);
    const MatRef<f64> b1 = (m > 0) ? MatRef<f64>(b_s.as_ref(), n, m) : MatRef<f64>{};
    const MatRef<f64> q1(q_s.as_ref(), n, n);
    const Error st = discrete
        ? dare_with_poles(a1, b1, q1, r, MutMatRef<f64>(x_e.as_mut_ref(), n, n),
                          MutMatRef<f64>(g_tmp.as_mut_ref(), m, n), l_out, sa)
        : care_with_poles(a1, b1, q1, r, MutMatRef<f64>(x_e.as_mut_ref(), n, n),
                          MutMatRef<f64>(g_tmp.as_mut_ref(), m, n), l_out, sa);
    if (!st.is_ok()) return st;

    if (!e.empty()) {
        // X = E^{-T} * X_e * E^{-1}
        Array<f64> xe_ei(n * n, 0.0, sa);
        const MatRef<f64> ei_ref(e_inv.as_ref(), n, n);
        KEEL_TRY(keel::linalg::matmul(
            MatRef<f64>(x_e.as_ref(), n, n), ei_ref, MutMatRef<f64>(xe_ei.as_mut_ref(), n, n)));
        KEEL_TRY(keel::linalg::matmul(
            ei_ref, keel::linalg::MatrixTranspose::Trans,
            MatRef<f64>(xe_ei.as_ref(), n, n), keel::linalg::MatrixTranspose::NoTrans, x_out));
        for (usize j = 0; j < n; ++j) {
            for (usize i = j + 1; i < n; ++i) {
                const f64 sym = 0.5 * (x_out(i, j) + x_out(j, i));
                x_out(i, j) = sym;
                x_out(j, i) = sym;
            }
        }
    } else {
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) x_out(i, j) = x_e[j * n + i];
        }
    }

    if (m > 0 && (!g_out.empty() || !l_out.empty())) {
        // Recover G directly from (X, A, B, R, S, E)
        Array<f64> gain(m * n, 0.0, sa);
        Array<f64> bt_x(m * n, 0.0, sa);
        KEEL_TRY(keel::linalg::matmul(
            b, keel::linalg::MatrixTranspose::Trans, x_out.as_ref(), keel::linalg::MatrixTranspose::NoTrans,
            MutMatRef<f64>(bt_x.as_mut_ref(), m, n)));
        if (discrete) {
            Array<f64> rhs(m * n, 0.0, sa);
            KEEL_TRY(keel::linalg::matmul(
                MatRef<f64>(bt_x.as_ref(), m, n), a, MutMatRef<f64>(rhs.as_mut_ref(), m, n)));
            if (!s.empty()) {
                for (usize j = 0; j < n; ++j) {
                    for (usize i = 0; i < m; ++i) rhs[j * m + i] += s(j, i);
                }
            }
            Array<f64> xb(n * m, 0.0, sa);
            Array<f64> lhs(m * m, 0.0, sa);
            KEEL_TRY(keel::linalg::matmul(x_out.as_ref(), b, MutMatRef<f64>(xb.as_mut_ref(), n, m)));
            KEEL_TRY(keel::linalg::matmul(
                b, keel::linalg::MatrixTranspose::Trans, MatRef<f64>(xb.as_ref(), n, m),
                keel::linalg::MatrixTranspose::NoTrans, MutMatRef<f64>(lhs.as_mut_ref(), m, m)));
            for (usize j = 0; j < m; ++j) {
                for (usize i = 0; i < m; ++i) lhs[j * m + i] += r(i, j);
            }
            if (!detail::solve_square_in_place(
                    MutMatRef<f64>(lhs.as_mut_ref(), m, m),
                    MutMatRef<f64>(rhs.as_mut_ref(), m, n), sa).is_ok()) {
                return Error{ErrorCode::Singular};
            }
            gain = keel::move(rhs);
        } else {
            Array<f64> rhs(m * n, 0.0, sa);
            if (!e.empty()) {
                KEEL_TRY(keel::linalg::matmul(
                    MatRef<f64>(bt_x.as_ref(), m, n), e, MutMatRef<f64>(rhs.as_mut_ref(), m, n)));
            } else {
                rhs = keel::move(bt_x);
            }
            if (!s.empty()) {
                for (usize j = 0; j < n; ++j) {
                    for (usize i = 0; i < m; ++i) rhs[j * m + i] += s(j, i);
                }
            }
            Array<f64> r_lu = Array<f64>::from(ArrayRef<f64>(r.data(), m * m), sa);
            if (!detail::solve_square_in_place(
                    MutMatRef<f64>(r_lu.as_mut_ref(), m, m),
                    MutMatRef<f64>(rhs.as_mut_ref(), m, n), sa).is_ok()) {
                return Error{ErrorCode::Singular, 1};
            }
            gain = keel::move(rhs);
        }
        if (!g_out.empty()) {
            for (usize j = 0; j < n; ++j) {
                for (usize i = 0; i < m; ++i) g_out(i, j) = gain[j * m + i];
            }
        }
        if (!l_out.empty()) {
            Array<f64> bg(n * n, 0.0, sa);
            KEEL_TRY(keel::linalg::matmul(
                b, MatRef<f64>(gain.as_ref(), m, n), MutMatRef<f64>(bg.as_mut_ref(), n, n)));
            Array<f64> acl(n * n, 0.0, sa);
            for (usize i = 0; i < n * n; ++i) acl[i] = a.data()[i] - bg[i];
            if (!e.empty()) {
                Array<f64> e_acl(n * n, 0.0, sa);
                KEEL_TRY(keel::linalg::matmul(
                    MatRef<f64>(e_inv.as_ref(), n, n), MatRef<f64>(acl.as_ref(), n, n),
                    MutMatRef<f64>(e_acl.as_mut_ref(), n, n)));
                acl = keel::move(e_acl);
            }
            Array<f64> cp(n + 1u, 0.0, sa);
            KEEL_TRY(char_poly(MatRef<f64>(acl.as_ref(), n, n), cp.as_mut_ref(), sa));
            KEEL_TRY_ASSIGN(Array<c64> rts, stem::poly::roots(cp.as_ref(), sa));
            const usize nr = keel::min(n, rts.size());
            for (usize i = 0; i < nr; ++i) l_out[i] = rts[i];
            for (usize i = nr; i < n; ++i) l_out[i] = c64(0.0, 0.0);
        }
    }
    return Error::ok();
}

} // namespace

Error care_general(
    MatRef<f64> a, MatRef<f64> b, MatRef<f64> q, MatRef<f64> r,
    MatRef<f64> s, MatRef<f64> e,
    MutMatRef<f64> x_out, MutMatRef<f64> g_out, MutArrayRef<c64> l_out,
    Allocator* alloc
) {
    return solve_general_riccati_transform(a, b, q, r, s, e, false, x_out, g_out, l_out, alloc);
}

Error dare_general(
    MatRef<f64> a, MatRef<f64> b, MatRef<f64> q, MatRef<f64> r,
    MatRef<f64> s, MatRef<f64> e,
    MutMatRef<f64> x_out, MutMatRef<f64> g_out, MutArrayRef<c64> l_out,
    Allocator* alloc
) {
    return solve_general_riccati_transform(a, b, q, r, s, e, true, x_out, g_out, l_out, alloc);
}

} // namespace stem::control
