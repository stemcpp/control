#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"
#include "stem/poly.h"

using namespace keel;

namespace stem::control {

namespace {

ArrayRef<f64> strip_leading_zeros(ArrayRef<f64> v) noexcept {
    usize i = 0;
    while (i + 1 < v.size() && v[i] == 0.0) {
        ++i;
    }
    return v.slice(i);
}

} // namespace

Result<StateSpace> tf2ss(ArrayRef<f64> num, ArrayRef<f64> den, Allocator* alloc) {
    if (!detail::all_finite(num) || !detail::all_finite(den)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> num_s = strip_leading_zeros(num);
    const ArrayRef<f64> den_s = strip_leading_zeros(den);
    if (den_s.empty() || den_s[0] == 0.0) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (num_s.size() > den_s.size()) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64 a0 = den_s[0];
    const usize m = den_s.size();
    Array<f64> a(m, 0.0, scratch.allocator());
    for (usize i = 0; i < m; ++i) {
        a[i] = den_s[i] / a0;
    }

    Array<f64> b(m, 0.0, scratch.allocator());
    const usize pad = m - num_s.size();
    for (usize i = 0; i < num_s.size(); ++i) {
        b[pad + i] = num_s[i] / a0;
    }

    const usize n = m - 1;
    StateSpace out;
    out.n = n;
    out.a = Array<f64>(n * n, 0.0, alloc);
    out.b = Array<f64>(n, 0.0, alloc);
    out.c = Array<f64>(n, 0.0, alloc);
    out.d = b.empty() ? 0.0 : b[0];

    if (n == 0) {
        return out;
    }

    // Controllable canonical form (column-major): first row has -a[1..n], subdiagonal has 1s, B = [1, 0, ...]^T.
    for (usize j = 0; j < n; ++j) {
        out.a[j * n + 0] = -a[j + 1];
    }
    for (usize i = 0; i + 1 < n; ++i) {
        out.a[i * n + (i + 1)] = 1.0;
    }
    out.b[0] = 1.0;
    for (usize j = 0; j < n; ++j) {
        out.c[j] = b[j + 1] - b[0] * a[j + 1];
    }
    return out;
}

Result<TransferFunction> ss2tf(
    MatRef<f64> a,
    MatRef<f64> b,
    ArrayRef<f64> c,
    f64 d_scalar,
    usize iu,
    Allocator* alloc
) {
    if (a.rows() != a.cols() || !keel::is_finite(d_scalar)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (c.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }

    if (n == 0) {
        if (!b.empty()) {
            return Error{ErrorCode::InvalidArgument};
        }
        TransferFunction tf;
        tf.den = Array<f64>(1, 1.0, alloc);
        if (d_scalar != 0.0) {
            tf.num = Array<f64>(1, d_scalar, alloc);
        } else {
            tf.num = Array<f64>(alloc);
        }
        return tf;
    }

    if (b.rows() != n || iu >= b.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite(c.slice(0, n))) {
        return Error{ErrorCode::InvalidArgument};
    }
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_finite(b(i, iu))) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> bv(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        bv[i] = b(i, iu);
    }

    // Faddeev-LeVerrier: M_0 = I, c_k = -(1/k) * tr(A * M_{k-1}), M_k = A * M_{k-1} + c_k * I.
    Array<f64> m_cur(n * n, 0.0, sa);
    Array<f64> am(n * n, 0.0, sa);
    Array<f64> mb(n, 0.0, sa);
    for (usize i = 0; i < n; ++i) {
        m_cur[i * n + i] = 1.0;
    }

    Array<f64> coeff(n + 1, 0.0, alloc);
    coeff[0] = 1.0;
    Array<f64> num_acc(n, 0.0, sa);

    {
        f64 cb = 0.0;
        for (usize i = 0; i < n; ++i) {
            cb += c[i] * bv[i];
        }
        num_acc[0] = cb;
    }

    for (usize k = 1; k <= n; ++k) {
        const Error err = keel::linalg::matmul(
            a, MatRef<f64>(m_cur.as_ref(), n, n), MutMatRef<f64>(am.as_mut_ref(), n, n)
        );
        if (!err.is_ok()) return err;
        f64 tr = 0.0;
        for (usize i = 0; i < n; ++i) {
            tr += am[i * n + i];
        }
        const f64 ck = -tr / as<f64>(k);
        coeff[k] = ck;

        for (usize i = 0; i < n * n; ++i) {
            m_cur[i] = am[i];
        }
        for (usize i = 0; i < n; ++i) {
            m_cur[i * n + i] += ck;
        }

        if (k < n) {
            for (usize i = 0; i < n; ++i) {
                f64 s = 0.0;
                for (usize j = 0; j < n; ++j) {
                    s += m_cur[j * n + i] * bv[j];
                }
                mb[i] = s;
            }
            f64 cmb = 0.0;
            for (usize i = 0; i < n; ++i) {
                cmb += c[i] * mb[i];
            }
            num_acc[k] = cmb;
        }
    }

    TransferFunction tf;
    if (d_scalar != 0.0) {
        tf.num = Array<f64>(n + 1, 0.0, alloc);
        for (usize i = 0; i <= n; ++i) {
            tf.num[i] = d_scalar * coeff[i];
        }
        for (usize k = 0; k < n; ++k) {
            tf.num[k + 1] += num_acc[k];
        }
    } else {
        tf.num = Array<f64>::from(num_acc.as_ref(), alloc);
    }
    tf.den = keel::move(coeff);
    return tf;
}

Result<TransferFunction> minreal_tf(
    ArrayRef<f64> num,
    ArrayRef<f64> den,
    f64 tol,
    Allocator* alloc
) {
    if (keel::is_nan(tol) || !detail::all_finite(num) || !detail::all_finite(den)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const ArrayRef<f64> num_s = strip_leading_zeros(num);
    const ArrayRef<f64> den_s = strip_leading_zeros(den);
    if (den_s.empty() || den_s[0] == 0.0) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (tol <= 0.0) {
        tol = keel::sqrt(Limits<f64>::kEpsilon);
    }

    const f64 num_lead = num_s.empty() ? 0.0 : num_s[0];
    const f64 den_lead = den_s[0];

    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const Array<c64> z, stem::poly::roots(num_s, scratch.allocator()));
    KEEL_TRY_ASSIGN(const Array<c64> p, stem::poly::roots(den_s, scratch.allocator()));

    Array<u8> zused(z.size(), u8{0}, scratch.allocator());
    Array<c64> rem_p(scratch.allocator());
    Array<c64> rem_z(scratch.allocator());
    rem_p.reserve(p.size());
    rem_z.reserve(z.size());

    for (usize j = 0; j < p.size(); ++j) {
        const c64 pj = p[j];
        usize best = z.size();
        f64 best_dist = Limits<f64>::kMax;
        for (usize i = 0; i < z.size(); ++i) {
            if (zused[i] == 0) {
                const f64 d = keel::abs(z[i] - pj);
                if (d < best_dist) {
                    best_dist = d;
                    best = i;
                }
            }
        }
        if (best < z.size() && best_dist <= tol * keel::max(1.0, keel::abs(pj))) {
            zused[best] = 1;
        } else {
            rem_p.push_back(pj);
        }
    }
    for (usize i = 0; i < z.size(); ++i) {
        if (zused[i] == 0) {
            rem_z.push_back(z[i]);
        }
    }

    TransferFunction tf;
    tf.num = stem::poly::from_roots(rem_z.as_ref(), alloc);
    for (usize i = 0; i < tf.num.size(); ++i) {
        tf.num[i] *= num_lead;
    }
    tf.den = stem::poly::from_roots(rem_p.as_ref(), alloc);
    for (usize i = 0; i < tf.den.size(); ++i) {
        tf.den[i] *= den_lead;
    }
    return tf;
}

namespace {

Array<f64> poly_add_right(ArrayRef<f64> a, ArrayRef<f64> b, f64 b_scale, Allocator* alloc) {
    const usize na = a.size();
    const usize nb = b.size();
    const usize n = keel::max(na, nb);
    Array<f64> y(n, 0.0, alloc);
    for (usize i = 0u; i < na; ++i) y[n - na + i] += a[i];
    for (usize i = 0u; i < nb; ++i) y[n - nb + i] += b_scale * b[i];
    return y;
}

template <typename T>
Error ss_similarity_impl(MatRef<T> a, MatRef<T> b, MatRef<T> c, MatRef<T> t,
                         MutMatRef<T> a_out, MutMatRef<T> b_out, MutMatRef<T> c_out,
                         Allocator* alloc) {
    const usize n = a.rows();
    const usize m = b.cols();
    const usize p = c.rows();
    if (a.cols() != n || t.rows() != n || t.cols() != n || a_out.rows() != n || a_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if ((m > 0u && b.rows() != n) || b_out.rows() != b.rows() || b_out.cols() != m) {
        return Error{ErrorCode::InvalidArgument};
    }
    if ((p > 0u && c.cols() != n) || c_out.rows() != p || c_out.cols() != c.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0u) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<T> lu = Array<T>::from(ArrayRef<T>(t.data(), n * n), sa);
    Array<T> t_inv(n * n, T{}, sa);
    for (usize i = 0u; i < n; ++i) t_inv[i * n + i] = T{1.0};
    KEEL_TRY(detail::solve_square_in_place(
        MutMatRef<T>(lu.as_mut_ref(), n, n), MutMatRef<T>(t_inv.as_mut_ref(), n, n), sa));

    Array<T> a_tinv(n * n, T{}, sa);
    const MatRef<T> tinv_mat(t_inv.as_ref(), n, n);
    KEEL_TRY(keel::linalg::matmul(a, tinv_mat, MutMatRef<T>(a_tinv.as_mut_ref(), n, n)));
    KEEL_TRY(keel::linalg::matmul(t, MatRef<T>(a_tinv.as_ref(), n, n), a_out));
    if (m > 0u) {
        KEEL_TRY(keel::linalg::matmul(t, b, b_out));
    }
    if (p > 0u) {
        KEEL_TRY(keel::linalg::matmul(c, tinv_mat, c_out));
    }
    return Error::ok();
}

} // namespace

Result<TransferFunction> tf_series(ArrayRef<f64> num1, ArrayRef<f64> den1, ArrayRef<f64> num2,
                                   ArrayRef<f64> den2, Allocator* alloc) {
    if (den1.empty() || den2.empty()) return Error{ErrorCode::InvalidArgument};
    return TransferFunction{stem::poly::mul(num1, num2, alloc), stem::poly::mul(den1, den2, alloc)};
}

Result<TransferFunction> tf_parallel(ArrayRef<f64> num1, ArrayRef<f64> den1, ArrayRef<f64> num2,
                                     ArrayRef<f64> den2, Allocator* alloc) {
    if (den1.empty() || den2.empty()) return Error{ErrorCode::InvalidArgument};
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const Array<f64> t1 = stem::poly::mul(num1, den2, sa);
    const Array<f64> t2 = stem::poly::mul(num2, den1, sa);
    return TransferFunction{poly_add_right(t1.as_ref(), t2.as_ref(), 1.0, alloc),
                            stem::poly::mul(den1, den2, alloc)};
}

Result<TransferFunction> tf_feedback(ArrayRef<f64> num_g, ArrayRef<f64> den_g, ArrayRef<f64> num_h,
                                     ArrayRef<f64> den_h, f64 sign, Allocator* alloc) {
    if (den_g.empty() || den_h.empty() || (sign != -1.0 && sign != 1.0)) {
        return Error{ErrorCode::InvalidArgument};
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const Array<f64> loop = stem::poly::mul(num_g, num_h, sa);
    const Array<f64> den_base = stem::poly::mul(den_g, den_h, sa);
    Array<f64> den_cl = poly_add_right(den_base.as_ref(), loop.as_ref(), -sign, alloc);
    const ArrayRef<f64> den_s = strip_leading_zeros(den_cl.as_ref());
    if (den_s.empty() || den_s[0] == 0.0) {
        return Error{ErrorCode::Singular};
    }
    return TransferFunction{stem::poly::mul(num_g, den_h, alloc), keel::move(den_cl)};
}

Error ss_similarity_transform(MatRef<f64> a, MatRef<f64> b, MatRef<f64> c, MatRef<f64> t,
                              MutMatRef<f64> a_out, MutMatRef<f64> b_out, MutMatRef<f64> c_out,
                              Allocator* alloc) {
    return ss_similarity_impl<f64>(a, b, c, t, a_out, b_out, c_out, alloc);
}

Error ss_similarity_transform(MatRef<c64> a, MatRef<c64> b, MatRef<c64> c, MatRef<c64> t,
                              MutMatRef<c64> a_out, MutMatRef<c64> b_out, MutMatRef<c64> c_out,
                              Allocator* alloc) {
    return ss_similarity_impl<c64>(a, b, c, t, a_out, b_out, c_out, alloc);
}

ArrayRef<f64> poly_strip_leading(ArrayRef<f64> p) noexcept {
    if (p.empty()) return {};
    return strip_leading_zeros(p);
}

Result<Array<f64>> poly_mul(ArrayRef<f64> a, ArrayRef<f64> b, Allocator* alloc) {
    if (a.empty() || b.empty()) {
        return Array<f64>{0.0};
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<f64> prod = stem::poly::mul(a, b, scratch.allocator());
    return Array<f64>(strip_leading_zeros(prod.as_ref()), alloc);
}

Result<Array<f64>> poly_add_scaled(ArrayRef<f64> a, ArrayRef<f64> b, f64 sign, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<f64> sum = poly_add_right(a, b, sign, scratch.allocator());
    if (sum.empty()) {
        return Array<f64>{0.0};
    }
    return Array<f64>(strip_leading_zeros(sum.as_ref()), alloc);
}

Result<TransferFunction> poly_pow_rational(
    ArrayRef<f64> num, ArrayRef<f64> den, keel::i32 k, Allocator* alloc
) {
    Array<f64> out_num = Array<f64>::from({1.0}, alloc);
    Array<f64> out_den = Array<f64>::from({1.0}, alloc);
    const keel::i32 ak = (k < 0) ? -k : k;
    const ArrayRef<f64> base_n = (k >= 0) ? num : den;
    const ArrayRef<f64> base_d = (k >= 0) ? den : num;
    for (keel::i32 i = 0; i < ak; ++i) {
        KEEL_TRY_ASSIGN(Array<f64> next_n, poly_mul(out_num.as_ref(), base_n, alloc));
        KEEL_TRY_ASSIGN(Array<f64> next_d, poly_mul(out_den.as_ref(), base_d, alloc));
        out_num = keel::move(next_n);
        out_den = keel::move(next_d);
    }
    return TransferFunction{keel::move(out_num), keel::move(out_den)};
}

Result<ModredResult> modred_truncate(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d_raw,
    usize ny,
    usize nu,
    ArrayRef<f64> elim_1based,
    Allocator* alloc
) {
    const usize n = a.rows();
    if (a.cols() != n || (!b.empty() && (b.rows() != n || b.cols() != nu)) ||
        (!c.empty() && (c.rows() != ny || c.cols() != n))) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<u8> is_elim(n, u8{0}, sa);
    for (usize i = 0u; i < elim_1based.size(); ++i) {
        const f64 v = elim_1based[i];
        if (!keel::is_finite(v) || !keel::is_integer(v) || v < 1.0 || v > as<f64>(n)) {
            return Error{ErrorCode::InvalidArgument};
        }
        is_elim[as<usize>(v) - 1u] = u8{1};
    }

    Array<usize> keep(sa);
    keep.reserve(n);
    for (usize i = 0u; i < n; ++i) {
        if (is_elim[i] == u8{0}) keep.push_back(i);
    }

    const usize nk = keep.size();
    ModredResult out(alloc);
    out.nk = nk;
    out.a.resize(nk * nk, 0.0);
    out.b.resize(nk * nu, 0.0);
    out.c.resize(ny * nk, 0.0);
    out.d.resize(ny * nu, 0.0);

    for (usize j = 0u; j < nk; ++j) {
        for (usize i = 0u; i < nk; ++i) {
            out.a[j * nk + i] = a(keep[i], keep[j]);
        }
    }
    if (!b.empty()) {
        for (usize j = 0u; j < nu; ++j) {
            for (usize i = 0u; i < nk; ++i) {
                out.b[j * nk + i] = b(keep[i], j);
            }
        }
    }
    if (!c.empty()) {
        for (usize j = 0u; j < nk; ++j) {
            for (usize i = 0u; i < ny; ++i) {
                out.c[j * ny + i] = c(i, keep[j]);
            }
        }
    }
    const f64 d_fill = (d_raw.size() >= 1u) ? d_raw.data()[0] : 0.0;
    const bool exact_d = (d_raw.rows() == ny && d_raw.cols() == nu && d_raw.size() == ny * nu);
    for (usize j = 0u; j < nu; ++j) {
        for (usize i = 0u; i < ny; ++i) {
            out.d[j * ny + i] = exact_d ? d_raw(i, j) : d_fill;
        }
    }
    return out;
}

} // namespace stem::control
