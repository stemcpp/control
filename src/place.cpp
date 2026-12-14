#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"

using namespace keel;

namespace stem::control {

namespace {

template <typename T>
Error acker_from_poly_impl(
    MatRef<T> a,
    ArrayRef<T> b,
    ArrayRef<f64> char_poly_coeffs,
    MutArrayRef<T> k_out,
    Allocator* alloc
) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (b.size() < n || char_poly_coeffs.size() < n + 1 || k_out.size() < n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) return Error::ok();
    if (!detail::all_finite_mat(a) || !detail::all_finite(b.slice(0, n)) ||
        !detail::all_finite(char_poly_coeffs.slice(0, n + 1))) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    // Horner evaluation of phi(A) = c[0]*A^n + ... + c[n]*I
    Array<T> phi(n * n, T{0}, sa);
    Array<T> tmp(n * n, T{0}, sa);
    for (usize i = 0; i < n; ++i) phi[i * n + i] = T(char_poly_coeffs[0]);
    for (usize k = 1; k <= n; ++k) {
        const Error err = keel::linalg::matmul(
            MatRef<T>(phi.as_ref(), n, n), a, MutMatRef<T>(tmp.as_mut_ref(), n, n)
        );
        if (!err.is_ok()) return err;
        for (usize i = 0; i < n; ++i) tmp[i * n + i] += T(char_poly_coeffs[k]);
        keel::swap(phi, tmp);
    }

    Array<T> co(n * n, T{0}, sa);
    const Error ct_err =
        ctrb(a, MatRef<T>(b.slice(0, n), n, 1), MutMatRef<T>(co.as_mut_ref(), n, n), sa);
    if (!ct_err.is_ok()) return ct_err;

    Array<T> co_t(n * n, T{0}, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            co_t[j * n + i] = co[i * n + j];
        }
    }

    Array<T> e_n(n, T{0}, sa);
    e_n[n - 1] = T{1};
    const Error slv_err = detail::solve_square_in_place(
        MutMatRef<T>(co_t.as_mut_ref(), n, n),
        MutMatRef<T>(e_n.as_mut_ref(), n, 1),
        sa
    );
    if (!slv_err.is_ok()) return slv_err;

    for (usize k = 0; k < n; ++k) {
        T s{0};
        for (usize j = 0; j < n; ++j) {
            s += e_n[j] * phi[k * n + j];
        }
        k_out[k] = s;
    }
    return Error::ok();
}

} // namespace

Error acker_from_poly(
    MatRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<f64> char_poly_coeffs,
    MutArrayRef<f64> k_out,
    Allocator* alloc
) {
    return acker_from_poly_impl(a, b, char_poly_coeffs, k_out, alloc);
}

Error acker_from_poly(
    MatRef<c64> a,
    ArrayRef<c64> b,
    ArrayRef<f64> char_poly_coeffs,
    MutArrayRef<c64> k_out,
    Allocator* alloc
) {
    return acker_from_poly_impl(a, b, char_poly_coeffs, k_out, alloc);
}

Error acker(
    MatRef<f64> a,
    ArrayRef<f64> b,
    ArrayRef<c64> poles,
    MutArrayRef<f64> k_out,
    Allocator* alloc
) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (poles.size() < n || !detail::all_finite(poles.slice(0, n))) {
        return Error{ErrorCode::InvalidArgument};
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    Array<c64> cp(n + 1, c64(0.0, 0.0), sa);
    cp[0] = c64(1.0, 0.0);
    for (usize k = 0; k < n; ++k) {
        const c64 p = poles[k];
        for (usize j = k + 1; j >= 1; --j) {
            cp[j] = cp[j] - p * cp[j - 1];
        }
    }
    f64 max_re = 1.0;
    for (usize i = 0; i <= n; ++i) {
        max_re = keel::max(max_re, keel::abs(cp[i].real()));
    }
    Array<f64> cr(n + 1, 0.0, sa);
    for (usize i = 0; i <= n; ++i) {
        if (keel::abs(cp[i].imag()) > 1e-8 * max_re) {
            return Error{ErrorCode::InvalidArgument};
        }
        cr[i] = cp[i].real();
    }
    return acker_from_poly(a, b, cr.as_ref(), k_out, sa);
}

Error place_mimo(
    MatRef<f64> a,
    MatRef<f64> b,
    ArrayRef<c64> poles,
    MutMatRef<f64> k_out,
    f64* prec_out,
    Allocator* alloc
) {
    if (a.rows() != a.cols()) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize n = a.rows();
    if (b.rows() != n || b.cols() == 0) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize m = b.cols();
    if (poles.size() != n || k_out.rows() != m || k_out.cols() != n) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (!detail::all_finite_mat(a) || !detail::all_finite_mat(b) || !detail::all_finite(poles)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (n == 0) {
        if (prec_out) *prec_out = 16.0;
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();

    // Verify self-conjugate pole set.
    {
        Array<u8> matched(n, u8{0}, sa);
        for (usize i = 0; i < n; ++i) {
            if (matched[i]) continue;
            if (keel::abs(poles[i].imag()) <= 1e-10 * (1.0 + keel::abs(poles[i].real()))) {
                matched[i] = 1;
                continue;
            }
            const c64 target = keel::conj(poles[i]);
            bool found = false;
            for (usize j = i + 1; j < n; ++j) {
                if (!matched[j] && keel::abs(poles[j] - target) <= 1e-8 * (1.0 + keel::abs(target))) {
                    matched[i] = 1;
                    matched[j] = 1;
                    found = true;
                    break;
                }
            }
            if (!found) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }

    // SVD of B = U_b * S_b * V_b^T to extract rank and left nullspace U1.
    const usize mn_b = keel::min(n, m);
    Array<f64> ub(n * n, 0.0, sa);
    Array<f64> sb(mn_b, 0.0, sa);
    Array<f64> vb(m * m, 0.0, sa);
    KEEL_TRY(keel::linalg::svd_full(
        b, MutMatRef<f64>(ub.as_mut_ref(), n, n), sb.as_mut_ref(), MutMatRef<f64>(vb.as_mut_ref(), m, m), sa
    ));
    const f64 tol_b = 1e-11 * keel::as<f64>(keel::max(n, m)) * (sb[0] > 0.0 ? sb[0] : 1.0);
    usize rank_b = 0;
    for (usize i = 0; i < mn_b; ++i) {
        if (sb[i] > tol_b) ++rank_b;
    }
    if (rank_b == 0) {
        return Error{ErrorCode::Singular};
    }

    // Multiplicity of any pole cannot exceed rank(B).
    for (usize i = 0; i < n; ++i) {
        usize mult = 0;
        const f64 tol_p = 1e-8 * (1.0 + keel::abs(poles[i]));
        for (usize j = 0; j < n; ++j) {
            if (keel::abs(poles[i] - poles[j]) <= tol_p) ++mult;
        }
        if (mult > rank_b) {
            return Error{ErrorCode::InvalidArgument};
        }
    }

    if (m == 1) {
        KEEL_TRY(acker(a, ArrayRef<f64>(b.data(), n), poles, MutArrayRef<f64>(k_out.data(), n), sa));
    } else if (rank_b == n) {
        // Direct square/full-rank B solve: A - B*K = diag(poles) -> B*K = A - diag(poles).
        Array<f64> rhs(n * n, 0.0, sa);
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) rhs[j * n + i] = a(i, j);
        }
        for (usize i = 0; i < n; ++i) {
            if (keel::abs(poles[i].imag()) <= 1e-10) {
                rhs[i * n + i] -= poles[i].real();
            } else if (i + 1 < n) {
                const f64 re = poles[i].real();
                const f64 im = poles[i].imag();
                rhs[i * n + i] -= re;
                rhs[(i + 1) * n + i] -= im;
                rhs[i * n + (i + 1)] += im;
                rhs[(i + 1) * n + (i + 1)] -= re;
                ++i;
            }
        }
        Array<f64> pinv_b(m * n, 0.0, sa);
        KEEL_TRY(keel::linalg::pinv_from_svd(
            MatRef<f64>(ub.as_ref(), n, n), sb.as_ref(), MatRef<f64>(vb.as_ref(), m, m), tol_b,
            MutMatRef<f64>(pinv_b.as_mut_ref(), m, n), sa
        ));
        KEEL_TRY(keel::linalg::matmul(
            MatRef<f64>(pinv_b.as_ref(), m, n), MatRef<f64>(rhs.as_ref(), n, n), k_out
        ));
    } else {
        // KNV eigenvector placement for rank_b < n.
        const usize r_null = n - rank_b;
        Array<c64> s_bases(n * n * rank_b, c64(0.0, 0.0), sa);
        Array<c64> s_proj(r_null * n, c64(0.0, 0.0), sa);
        Array<c64> su(r_null * r_null, c64(0.0, 0.0), sa);
        Array<f64> ss_vals(keel::min(r_null, n), 0.0, sa);
        Array<c64> sv(n * n, c64(0.0, 0.0), sa);

        for (usize p_idx = 0; p_idx < n; ++p_idx) {
            const c64 lam = poles[p_idx];
            for (usize col = 0; col < n; ++col) {
                for (usize row = 0; row < r_null; ++row) {
                    const usize ucol = rank_b + row;
                    c64 acc(0.0, 0.0);
                    for (usize l = 0; l < n; ++l) {
                        const c64 m_lc = (l == col) ? (lam - a(l, col)) : c64(-a(l, col), 0.0);
                        acc += ub[ucol * n + l] * m_lc;
                    }
                    s_proj[col * r_null + row] = acc;
                }
            }
            KEEL_TRY(keel::linalg::svd_full(
                MatRef<c64>(s_proj.as_ref(), r_null, n),
                MutMatRef<c64>(su.as_mut_ref(), r_null, r_null),
                ss_vals.as_mut_ref(),
                MutMatRef<c64>(sv.as_mut_ref(), n, n),
                sa
            ));
            const usize base_off = p_idx * n * rank_b;
            for (usize c = 0; c < rank_b; ++c) {
                const usize vcol = n - rank_b + c;
                for (usize row = 0; row < n; ++row) {
                    s_bases[base_off + c * n + row] = sv[vcol * n + row];
                }
            }
        }

        // Order conjugate pairs sequentially in X_poles so paired indices stay consistent.
        Array<c64> x_mat(n * n, c64(0.0, 0.0), sa);
        for (usize j = 0; j < n; ++j) {
            const usize base_off = j * n * rank_b;
            const usize c_init = j % rank_b;
            f64 norm2 = 0.0;
            for (usize i = 0; i < n; ++i) {
                c64 v(0.0, 0.0);
                for (usize c = 0; c < rank_b; ++c) {
                    const f64 w_c = (c == c_init) ? 1.0 : (0.15 / keel::as<f64>(c + 1));
                    v += w_c * s_bases[base_off + c * n + i];
                }
                x_mat[j * n + i] = v;
                norm2 += keel::norm(v);
            }
            const f64 inv = (norm2 > 0.0) ? (1.0 / keel::sqrt(norm2)) : 1.0;
            for (usize i = 0; i < n; ++i) x_mat[j * n + i] *= inv;
        }

        // 4 KNV orthogonalization sweeps against complement columns.
        Array<c64> x_other(n * (n - 1), c64(0.0, 0.0), sa);
        Array<c64> xu(n * n, c64(0.0, 0.0), sa);
        Array<f64> xs(n - 1, 0.0, sa);
        Array<c64> xv((n - 1) * (n - 1), c64(0.0, 0.0), sa);
        Array<c64> coeff(rank_b, c64(0.0, 0.0), sa);
        for (usize sweep = 0; sweep < 4; ++sweep) {
            for (usize j = 0; j < n; ++j) {
                usize out_c = 0;
                for (usize k = 0; k < n; ++k) {
                    if (k == j) continue;
                    for (usize i = 0; i < n; ++i) x_other[out_c * n + i] = x_mat[k * n + i];
                    ++out_c;
                }
                if (!keel::linalg::svd_full(
                        MatRef<c64>(x_other.as_ref(), n, n - 1),
                        MutMatRef<c64>(xu.as_mut_ref(), n, n),
                        xs.as_mut_ref(),
                        MutMatRef<c64>(xv.as_mut_ref(), n - 1, n - 1),
                        sa
                    ).is_ok()) {
                    continue;
                }
                const usize base_off = j * n * rank_b;
                const c64* q_perp = &xu[(n - 1) * n];
                f64 c_norm2 = 0.0;
                for (usize c = 0; c < rank_b; ++c) {
                    c64 proj(0.0, 0.0);
                    for (usize i = 0; i < n; ++i) {
                        proj += keel::conj(s_bases[base_off + c * n + i]) * q_perp[i];
                    }
                    coeff[c] = proj;
                    c_norm2 += keel::norm(proj);
                }
                if (c_norm2 > 1e-24) {
                    const f64 inv = 1.0 / keel::sqrt(c_norm2);
                    for (usize i = 0; i < n; ++i) {
                        c64 xi(0.0, 0.0);
                        for (usize c = 0; c < rank_b; ++c) {
                            xi += s_bases[base_off + c * n + i] * (coeff[c] * inv);
                        }
                        x_mat[j * n + i] = xi;
                    }
                }
                // Enforce exact conjugate eigenvector if j has a distinct conjugate partner.
                if (keel::abs(poles[j].imag()) > 1e-10) {
                    for (usize p2 = 0; p2 < n; ++p2) {
                        if (p2 != j && keel::abs(poles[p2] - keel::conj(poles[j])) <= 1e-8) {
                            for (usize i = 0; i < n; ++i) {
                                x_mat[p2 * n + i] = keel::conj(x_mat[j * n + i]);
                            }
                            break;
                        }
                    }
                }
            }
        }

        // Enforce self-conjugacy after final sweep and solve B * K * X = A * X - X * diag(poles).
        Array<c64> rhs(n * n, c64(0.0, 0.0), sa);
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                c64 ax(0.0, 0.0);
                for (usize l = 0; l < n; ++l) ax += a(i, l) * x_mat[j * n + l];
                rhs[j * n + i] = ax - poles[j] * x_mat[j * n + i];
            }
        }
        Array<f64> pinv_b(m * n, 0.0, sa);
        KEEL_TRY(keel::linalg::pinv_from_svd(
            MatRef<f64>(ub.as_ref(), n, n), sb.as_ref(), MatRef<f64>(vb.as_ref(), m, m), tol_b,
            MutMatRef<f64>(pinv_b.as_mut_ref(), m, n), sa
        ));
        Array<c64> kx(m * n, c64(0.0, 0.0), sa);
        for (usize j = 0; j < n; ++j) {
            for (usize row = 0; row < m; ++row) {
                c64 acc(0.0, 0.0);
                for (usize l = 0; l < n; ++l) acc += pinv_b[l * m + row] * rhs[j * n + l];
                kx[j * m + row] = acc;
            }
        }
        // Solve X^T * K^T = KX^T -> K = KX * X^{-1}: invert X in place via LU.
        Array<c64> x_inv(n * n, c64(0.0, 0.0), sa);
        for (usize i = 0; i < n; ++i) x_inv[i * n + i] = c64(1.0, 0.0);
        Array<c64> x_copy = Array<c64>::from(x_mat.as_ref(), sa);
        KEEL_TRY(detail::solve_square_in_place(
            MutMatRef<c64>(x_copy.as_mut_ref(), n, n),
            MutMatRef<c64>(x_inv.as_mut_ref(), n, n),
            sa
        ));
        for (usize j = 0; j < n; ++j) {
            for (usize row = 0; row < m; ++row) {
                c64 acc(0.0, 0.0);
                for (usize l = 0; l < n; ++l) acc += kx[l * m + row] * x_inv[j * n + l];
                k_out(row, j) = acc.real();
            }
        }
    }

    // Verify closed-loop eigenvalues & compute prec estimate.
    Array<f64> acl(n * n, 0.0, sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            f64 bk = 0.0;
            for (usize l = 0; l < m; ++l) bk += b(i, l) * k_out(l, j);
            acl[j * n + i] = a(i, j) - bk;
        }
    }
    Array<f64> schur_u(n * n, 0.0, sa);
    Array<f64> schur_t(n * n, 0.0, sa);
    KEEL_TRY(keel::linalg::schur_real(
        MatRef<f64>(acl.as_ref(), n, n),
        MutMatRef<f64>(schur_u.as_mut_ref(), n, n),
        MutMatRef<f64>(schur_t.as_mut_ref(), n, n),
        sa
    ));
    Array<c64> cl_eigs(n, c64(0.0, 0.0), sa);
    keel::discard(keel::linalg::schur_quasi_tri_eigvals(MatRef<f64>(schur_t.as_ref(), n, n), cl_eigs.as_mut_ref()));

    f64 max_rel_err = 0.0;
    Array<u8> used(n, u8{0}, sa);
    for (usize i = 0; i < n; ++i) {
        f64 best = Limits<f64>::infinity();
        usize best_j = 0;
        for (usize j = 0; j < n; ++j) {
            if (used[j]) continue;
            const f64 d = keel::abs(cl_eigs[j] - poles[i]);
            if (d < best) {
                best = d;
                best_j = j;
            }
        }
        used[best_j] = 1;
        max_rel_err = keel::max(max_rel_err, best / keel::max(1.0, keel::abs(poles[i])));
    }
    if (max_rel_err > 1e-2) {
        return Error{ErrorCode::Singular};
    }
    if (prec_out) {
        *prec_out = (max_rel_err <= 1e-16) ? 16.0 : keel::max(0.0, -keel::log10(max_rel_err));
    }
    return Error::ok();
}

} // namespace stem::control
