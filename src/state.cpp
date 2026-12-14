#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::control {

namespace {

template <typename WFn>
Error covar_impl(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    usize n,
    usize m,
    usize p,
    WFn&& wij,
    bool discrete,
    MutMatRef<f64> p_out,
    MutMatRef<f64> q_out,
    Allocator* alloc
) {
    if (n > 0) {
        if (q_out.rows() != n || q_out.cols() != n) {
            return Error{ErrorCode::InvalidArgument};
        }
    } else if (!q_out.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (p > 0) {
        if (p_out.rows() != p || p_out.cols() != p) {
            return Error{ErrorCode::InvalidArgument};
        }
    } else if (!p_out.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(b) || !detail::all_finite_mat(c) ||
        !detail::all_finite_mat(d)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    if (n > 0) {
        Array<f64> bwbt(n * n, 0.0, sa);
        for (usize col = 0; col < n; ++col) {
            for (usize row = 0; row < n; ++row) {
                f64 s = 0.0;
                for (usize i = 0; i < m; ++i) {
                    for (usize j = 0; j < m; ++j) {
                        s += b(row, i) * wij(i, j) * b(col, j);
                    }
                }
                bwbt[col * n + row] = s;
            }
        }
        const MatRef<f64> q_mat(bwbt.as_ref(), n, n);
        const Error err = discrete ? dlyap(a, q_mat, q_out, sa) : lyap(a, q_mat, q_out, sa);
        if (!err.is_ok()) return err;
    }

    // P = C * Q * C^T
    for (usize col = 0; col < p; ++col) {
        for (usize row = 0; row < p; ++row) {
            f64 s = 0.0;
            for (usize i = 0; i < n; ++i) {
                for (usize j = 0; j < n; ++j) {
                    s += c(row, i) * q_out(i, j) * c(col, j);
                }
            }
            p_out(row, col) = s;
        }
    }

    auto d_elem = [&](usize row, usize col) noexcept -> f64 {
        return d.empty() ? 0.0 : d(row, col);
    };

    if (discrete) {
        for (usize col = 0; col < p; ++col) {
            for (usize row = 0; row < p; ++row) {
                f64 s = 0.0;
                for (usize i = 0; i < m; ++i) {
                    for (usize j = 0; j < m; ++j) {
                        s += d_elem(row, i) * wij(i, j) * d_elem(col, j);
                    }
                }
                p_out(row, col) += s;
            }
        }
    } else {
        bool dwd_nonzero = false;
        for (usize col = 0; col < p && !dwd_nonzero; ++col) {
            for (usize row = 0; row < p && !dwd_nonzero; ++row) {
                f64 s = 0.0;
                for (usize i = 0; i < m; ++i) {
                    for (usize j = 0; j < m; ++j) {
                        s += d_elem(row, i) * wij(i, j) * d_elem(col, j);
                    }
                }
                if (s != 0.0) dwd_nonzero = true;
            }
        }
        if (dwd_nonzero) {
            const f64 inf = Limits<f64>::infinity();
            for (usize col = 0; col < p; ++col) {
                for (usize row = 0; row < p; ++row) {
                    p_out(row, col) = inf;
                }
            }
        }
    }
    return Error::ok();
}

} // namespace

Error gram(
    MatRef<f64> a,
    MatRef<f64> bc,
    GramType type,
    bool discrete,
    MutMatRef<f64> w_out,
    Allocator* alloc
) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (n == 0) {
        return (bc.empty() && w_out.empty()) ? Error::ok() : Error{ErrorCode::InvalidArgument};
    }
    if (w_out.rows() != n || w_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(bc)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> q(n * n, 0.0, sa);

    if (type == GramType::Controllability) {
        if (!bc.empty() && bc.rows() != n) {
            return Error{ErrorCode::InvalidArgument};
        }
        const usize k = bc.cols();
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                f64 s = 0.0;
                for (usize l = 0; l < k; ++l) {
                    s += bc(i, l) * bc(j, l);
                }
                q[j * n + i] = s;
            }
        }
        const MatRef<f64> q_mat(q.as_ref(), n, n);
        return discrete ? dlyap(a, q_mat, w_out, sa) : lyap(a, q_mat, w_out, sa);
    }

    if (!bc.empty() && bc.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize k = bc.rows();
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            f64 s = 0.0;
            for (usize l = 0; l < k; ++l) {
                s += bc(l, i) * bc(l, j);
            }
            q[j * n + i] = s;
        }
    }
    Array<f64> at(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            at[j * n + i] = a(j, i);
        }
    }
    const MatRef<f64> at_mat(at.as_ref(), n, n);
    const MatRef<f64> q_mat(q.as_ref(), n, n);
    return discrete ? dlyap(at_mat, q_mat, w_out, sa) : lyap(at_mat, q_mat, w_out, sa);
}

Error gram_cholesky(
    MatRef<f64> a,
    MatRef<f64> bc,
    GramType type,
    bool discrete,
    MutMatRef<f64> r_out,
    Allocator* alloc
) {
    const usize n = a.rows();
    if (r_out.rows() != n || r_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> w(n * n, 0.0, sa);
    KEEL_TRY(gram(a, bc, type, discrete, MutMatRef<f64>(w.as_mut_ref(), n, n), sa));
    for (usize j = 0; j < n; ++j) {
        for (usize i = j + 1; i < n; ++i) {
            const f64 sym = 0.5 * (w[j * n + i] + w[i * n + j]);
            w[j * n + i] = sym;
            w[i * n + j] = sym;
        }
    }
    if (keel::linalg::cholesky_upper_checked(MatRef<f64>(w.as_ref(), n, n), r_out) != 0u) {
        return Error{ErrorCode::Singular};
    }
    return Error::ok();
}

bool is_psd_symmetric(MatRef<f64> w, Allocator* alloc) {
    const usize m = w.rows();
    if (w.cols() != m) return false;
    if (m == 0) return true;
    f64 scale = 1.0;
    for (usize i = 0; i < m * m; ++i) {
        if (!keel::is_finite(w.data()[i])) return false;
        scale = keel::max(scale, keel::abs(w.data()[i]));
    }
    for (usize j = 0; j < m; ++j) {
        for (usize i = j + 1; i < m; ++i) {
            if (keel::abs(w(i, j) - w(j, i)) > 1e-10 * scale) return false;
        }
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> vecs(m * m, 0.0, sa);
    Array<f64> evals(m, 0.0, sa);
    if (!keel::linalg::eig_herm(
            w, MutMatRef<f64>(vecs.as_mut_ref(), m, m), evals.as_mut_ref(), sa).is_ok()) {
        return false;
    }
    for (usize i = 0; i < m; ++i) {
        if (evals[i] < -1e-12 * scale) return false;
    }
    return true;
}

Error covar(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    MatRef<f64> w,
    bool discrete,
    MutMatRef<f64> p_out,
    MutMatRef<f64> q_out,
    Allocator* alloc
) {
    usize n = 0, m = 0, p = 0;
    if (!detail::resolve_ss_dims(a, b, c, d, n, m, p, true)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (m > 0) {
        if (w.rows() != m || w.cols() != m) {
            return Error{ErrorCode::InvalidArgument};
        }
    } else if (!w.empty()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(w)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return covar_impl(
        a,
        b,
        c,
        d,
        n,
        m,
        p,
        [&](usize i, usize j) noexcept -> f64 { return w(i, j); },
        discrete,
        p_out,
        q_out,
        alloc
    );
}

Error covar(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    f64 w_scalar,
    bool discrete,
    MutMatRef<f64> p_out,
    MutMatRef<f64> q_out,
    Allocator* alloc
) {
    if (!keel::is_finite(w_scalar)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n = 0, m = 0, p = 0;
    if (!detail::resolve_ss_dims(a, b, c, d, n, m, p, true)) {
        return Error{ErrorCode::InvalidArgument};
    }
    return covar_impl(
        a,
        b,
        c,
        d,
        n,
        m,
        p,
        [&](usize i, usize j) noexcept -> f64 { return (i == j) ? w_scalar : 0.0; },
        discrete,
        p_out,
        q_out,
        alloc
    );
}

} // namespace stem::control
