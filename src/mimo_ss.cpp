#include "stem/control.h"

#include "control_internal.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/linalg.h"
#include "keel/math.h"

using namespace keel;

namespace stem::control {

namespace {

[[nodiscard]] bool resolve_ss_or_empty(
    MatRef<f64> a, MatRef<f64> b, MatRef<f64> c, MatRef<f64> d,
    usize& n, usize& m, usize& p
) noexcept {
    if (!detail::resolve_ss_dims(a, b, c, d, n, m, p, true)) {
        return false;
    }
    return detail::all_finite_mat(a) && detail::all_finite_mat(b) &&
           detail::all_finite_mat(c) && detail::all_finite_mat(d);
}

[[nodiscard]] f64 read_d(MatRef<f64> d, usize row, usize col) noexcept {
    return d.empty() ? 0.0 : d(row, col);
}

[[nodiscard]] bool make_complement_indices(
    usize total, ArrayRef<usize> selected, Array<usize>& rest_out, Allocator* alloc
) {
    Array<u8> mark(total, u8{0}, alloc);
    for (usize i = 0; i < selected.size(); ++i) {
        const usize idx = selected[i];
        if (idx >= total || mark[idx] != 0) {
            return false;
        }
        mark[idx] = 1;
    }
    rest_out.clear();
    rest_out.reserve(total - selected.size());
    for (usize i = 0; i < total; ++i) {
        if (mark[i] == 0) {
            rest_out.push_back(i);
        }
    }
    return true;
}

[[nodiscard]] Error copy_ss_outputs(MimoStateSpace& dst, usize n, usize ny, usize nu, Allocator* alloc) {
    dst.n = n;
    dst.ny = ny;
    dst.nu = nu;
    dst.a = Array<f64>(n * n, 0.0, alloc);
    dst.b = Array<f64>(n * nu, 0.0, alloc);
    dst.c = Array<f64>(ny * n, 0.0, alloc);
    dst.d = Array<f64>(ny * nu, 0.0, alloc);
    return Error::ok();
}

} // namespace

Error evalfr_ss_s(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    c64 s,
    MutMatRef<c64> h_out,
    Allocator* alloc
) {
    if (!keel::is_finite(s.real()) || !keel::is_finite(s.imag())) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n = 0, m = 0, p = 0;
    if (!resolve_ss_or_empty(a, b, c, d, n, m, p)) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (h_out.rows() != p || h_out.cols() != m) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (p == 0 || m == 0) {
        return Error::ok();
    }

    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < p; ++i) {
            h_out(i, j) = c64(read_d(d, i, j), 0.0);
        }
    }
    if (n == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<c64> si_a(n * n, c64(0.0, 0.0), sa);
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            si_a[j * n + i] = c64(i == j ? (s.real() - a(i, j)) : (-a(i, j)), i == j ? s.imag() : 0.0);
        }
    }
    Array<c64> x(n * m, c64(0.0, 0.0), sa);
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < n; ++i) {
            x[j * n + i] = c64(b(i, j), 0.0);
        }
    }

    const Error solve_err = detail::solve_square_in_place(
        MutMatRef<c64>(si_a.as_mut_ref(), n, n),
        MutMatRef<c64>(x.as_mut_ref(), n, m),
        sa
    );
    if (!solve_err.is_ok()) {
        for (usize j = 0; j < m; ++j) {
            for (usize i = 0; i < p; ++i) {
                h_out(i, j) = c64(Limits<f64>::infinity(), 0.0);
            }
        }
        return Error::ok();
    }

    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < p; ++i) {
            c64 acc = h_out(i, j);
            for (usize k = 0; k < n; ++k) {
                acc += c(i, k) * x[j * n + k];
            }
            h_out(i, j) = acc;
        }
    }
    return Error::ok();
}

Error freqresp_ss(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    ArrayRef<f64> w,
    f64 ts,
    MutVolRef<c64> h_out,
    Allocator* alloc
) {
    if (!keel::is_finite(ts)) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n = 0, m = 0, p = 0;
    if (!resolve_ss_or_empty(a, b, c, d, n, m, p)) {
        return Error{ErrorCode::InvalidArgument};
    }
    const usize nw = w.size();
    if (h_out.extent(0) != p || h_out.extent(1) != m || h_out.extent(2) != nw) {
        return Error{ErrorCode::InvalidArgument};
    }
    if (nw == 0 || p == 0 || m == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64 ts_eff = (ts == -1.0) ? 1.0 : ts;
    const bool discrete = (ts > 0.0 || ts == -1.0);
    c64* h_ptr = h_out.data();
    const usize page = p * m;
    for (usize k = 0; k < nw; ++k) {
        const c64 s = discrete ? keel::polar(1.0, w[k] * ts_eff) : c64(0.0, w[k]);
        KEEL_TRY(evalfr_ss_s(
            a, b, c, d, s,
            MutMatRef<c64>(MutArrayRef<c64>(h_ptr + k * page, page), p, m),
            scratch.allocator()
        ));
    }
    return Error::ok();
}

Result<MimoStateSpace> mimo_ss_from_siso_blocks(
    usize ny,
    usize nu,
    ArrayRef<StateSpace> blocks_col_major,
    Allocator* alloc
) {
    if (ny == 0 || nu == 0 || blocks_col_major.size() != ny * nu) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n_total = 0;
    for (usize idx = 0; idx < blocks_col_major.size(); ++idx) {
        const StateSpace& blk = blocks_col_major[idx];
        if (blk.n > Limits<usize>::kMax - n_total) {
            return Error{ErrorCode::Overflow};
        }
        n_total += blk.n;
    }

    MimoStateSpace out(alloc);
    KEEL_TRY(copy_ss_outputs(out, n_total, ny, nu, alloc));

    usize offset = 0;
    for (usize j = 0; j < nu; ++j) {
        for (usize i = 0; i < ny; ++i) {
            const StateSpace& blk = blocks_col_major[j * ny + i];
            const usize nb = blk.n;
            out.d[j * ny + i] = blk.d;
            for (usize cb = 0; cb < nb; ++cb) {
                for (usize rb = 0; rb < nb; ++rb) {
                    out.a[(offset + cb) * n_total + (offset + rb)] = blk.a[cb * nb + rb];
                }
                out.c[(offset + cb) * ny + i] = blk.c[cb];
                out.b[j * n_total + (offset + cb)] = blk.b[cb];
            }
            offset += nb;
        }
    }
    return out;
}

Result<MimoStateSpace> ss_series(
    MatRef<f64> a1, MatRef<f64> b1, MatRef<f64> c1, MatRef<f64> d1,
    MatRef<f64> a2, MatRef<f64> b2, MatRef<f64> c2, MatRef<f64> d2,
    ArrayRef<usize> out1_0based,
    ArrayRef<usize> in2_0based,
    Allocator* alloc
) {
    usize n1 = 0, nu1 = 0, ny1 = 0;
    usize n2 = 0, nu2 = 0, ny2 = 0;
    if (!resolve_ss_or_empty(a1, b1, c1, d1, n1, nu1, ny1) ||
        !resolve_ss_or_empty(a2, b2, c2, d2, n2, nu2, ny2)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<usize> o1_buf(sa);
    Array<usize> i2_buf(sa);
    ArrayRef<usize> o1 = out1_0based;
    ArrayRef<usize> i2 = in2_0based;
    if (o1.empty() && i2.empty()) {
        if (ny1 != nu2) {
            return Error{ErrorCode::InvalidArgument};
        }
        o1_buf.resize(ny1);
        i2_buf.resize(nu2);
        for (usize k = 0; k < ny1; ++k) {
            o1_buf[k] = k;
            i2_buf[k] = k;
        }
        o1 = o1_buf.as_ref();
        i2 = i2_buf.as_ref();
    } else {
        if (o1.size() != i2.size()) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize k = 0; k < o1.size(); ++k) {
            if (o1[k] >= ny1 || i2[k] >= nu2) {
                return Error{ErrorCode::InvalidArgument};
            }
        }
    }

    const usize n = n1 + n2;
    const usize ks = o1.size();
    MimoStateSpace out(alloc);
    KEEL_TRY(copy_ss_outputs(out, n, ny2, nu1, alloc));

    // States ordered [x1 (n1); x2 (n2)]
    for (usize j = 0; j < n1; ++j) {
        for (usize i = 0; i < n1; ++i) {
            out.a[j * n + i] = a1(i, j);
        }
        for (usize i = 0; i < n2; ++i) {
            f64 acc = 0.0;
            for (usize k = 0; k < ks; ++k) {
                acc += b2(i, i2[k]) * c1(o1[k], j);
            }
            out.a[j * n + (n1 + i)] = acc;
        }
    }
    for (usize j = 0; j < n2; ++j) {
        for (usize i = 0; i < n2; ++i) {
            out.a[(n1 + j) * n + (n1 + i)] = a2(i, j);
        }
    }

    for (usize j = 0; j < nu1; ++j) {
        for (usize i = 0; i < n1; ++i) {
            out.b[j * n + i] = b1(i, j);
        }
        for (usize i = 0; i < n2; ++i) {
            f64 acc = 0.0;
            for (usize k = 0; k < ks; ++k) {
                acc += b2(i, i2[k]) * read_d(d1, o1[k], j);
            }
            out.b[j * n + (n1 + i)] = acc;
        }
    }

    for (usize i = 0; i < ny2; ++i) {
        for (usize j = 0; j < n1; ++j) {
            f64 acc = 0.0;
            for (usize k = 0; k < ks; ++k) {
                acc += read_d(d2, i, i2[k]) * c1(o1[k], j);
            }
            out.c[j * ny2 + i] = acc;
        }
        for (usize j = 0; j < n2; ++j) {
            out.c[(n1 + j) * ny2 + i] = c2(i, j);
        }
        for (usize j = 0; j < nu1; ++j) {
            f64 acc = 0.0;
            for (usize k = 0; k < ks; ++k) {
                acc += read_d(d2, i, i2[k]) * read_d(d1, o1[k], j);
            }
            out.d[j * ny2 + i] = acc;
        }
    }
    return out;
}

Result<MimoStateSpace> ss_parallel(
    MatRef<f64> a1, MatRef<f64> b1, MatRef<f64> c1, MatRef<f64> d1,
    MatRef<f64> a2, MatRef<f64> b2, MatRef<f64> c2, MatRef<f64> d2,
    ArrayRef<usize> in1_0based,
    ArrayRef<usize> in2_0based,
    ArrayRef<usize> out1_0based,
    ArrayRef<usize> out2_0based,
    Allocator* alloc
) {
    usize n1 = 0, nu1 = 0, ny1 = 0;
    usize n2 = 0, nu2 = 0, ny2 = 0;
    if (!resolve_ss_or_empty(a1, b1, c1, d1, n1, nu1, ny1) ||
        !resolve_ss_or_empty(a2, b2, c2, d2, n2, nu2, ny2)) {
        return Error{ErrorCode::InvalidArgument};
    }

    const usize n = n1 + n2;
    if (in1_0based.empty() && in2_0based.empty() && out1_0based.empty() && out2_0based.empty()) {
        if (nu1 != nu2 || ny1 != ny2) {
            return Error{ErrorCode::InvalidArgument};
        }
        MimoStateSpace out(alloc);
        KEEL_TRY(copy_ss_outputs(out, n, ny1, nu1, alloc));
        for (usize j = 0; j < n1; ++j) {
            for (usize i = 0; i < n1; ++i) out.a[j * n + i] = a1(i, j);
        }
        for (usize j = 0; j < n2; ++j) {
            for (usize i = 0; i < n2; ++i) out.a[(n1 + j) * n + (n1 + i)] = a2(i, j);
        }
        for (usize j = 0; j < nu1; ++j) {
            for (usize i = 0; i < n1; ++i) out.b[j * n + i] = b1(i, j);
            for (usize i = 0; i < n2; ++i) out.b[j * n + (n1 + i)] = b2(i, j);
            for (usize i = 0; i < ny1; ++i) out.d[j * ny1 + i] = read_d(d1, i, j) + read_d(d2, i, j);
        }
        for (usize i = 0; i < ny1; ++i) {
            for (usize j = 0; j < n1; ++j) out.c[j * ny1 + i] = c1(i, j);
            for (usize j = 0; j < n2; ++j) out.c[(n1 + j) * ny1 + i] = c2(i, j);
        }
        return out;
    }

    if (in1_0based.size() != in2_0based.size() || out1_0based.size() != out2_0based.size()) {
        return Error{ErrorCode::InvalidArgument};
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<usize> r_in1(sa);
    Array<usize> r_in2(sa);
    Array<usize> r_out1(sa);
    Array<usize> r_out2(sa);
    if (!make_complement_indices(nu1, in1_0based, r_in1, sa) ||
        !make_complement_indices(nu2, in2_0based, r_in2, sa) ||
        !make_complement_indices(ny1, out1_0based, r_out1, sa) ||
        !make_complement_indices(ny2, out2_0based, r_out2, sa)) {
        return Error{ErrorCode::InvalidArgument};
    }

    const usize nu_shared = in1_0based.size();
    const usize ny_shared = out1_0based.size();
    const usize nu = r_in1.size() + nu_shared + r_in2.size();
    const usize ny = r_out1.size() + ny_shared + r_out2.size();

    MimoStateSpace out(alloc);
    KEEL_TRY(copy_ss_outputs(out, n, ny, nu, alloc));
    for (usize j = 0; j < n1; ++j) {
        for (usize i = 0; i < n1; ++i) out.a[j * n + i] = a1(i, j);
    }
    for (usize j = 0; j < n2; ++j) {
        for (usize i = 0; i < n2; ++i) out.a[(n1 + j) * n + (n1 + i)] = a2(i, j);
    }

    // Build B1_eff (n1 x nu), B2_eff (n2 x nu) and D1_eff (ny1 x nu), D2_eff (ny2 x nu)
    // Input columns: [r_in1 | shared | r_in2]
    const usize c_sh = r_in1.size();
    const usize c_u2 = c_sh + nu_shared;
    Array<f64> d1_eff(ny1 * nu, 0.0, sa);
    Array<f64> d2_eff(ny2 * nu, 0.0, sa);

    for (usize k = 0; k < r_in1.size(); ++k) {
        const usize src = r_in1[k];
        for (usize i = 0; i < n1; ++i) out.b[k * n + i] = b1(i, src);
        for (usize i = 0; i < ny1; ++i) d1_eff[k * ny1 + i] = read_d(d1, i, src);
    }
    for (usize k = 0; k < nu_shared; ++k) {
        const usize col = c_sh + k;
        const usize s1 = in1_0based[k];
        const usize s2 = in2_0based[k];
        for (usize i = 0; i < n1; ++i) out.b[col * n + i] = b1(i, s1);
        for (usize i = 0; i < n2; ++i) out.b[col * n + (n1 + i)] = b2(i, s2);
        for (usize i = 0; i < ny1; ++i) d1_eff[col * ny1 + i] = read_d(d1, i, s1);
        for (usize i = 0; i < ny2; ++i) d2_eff[col * ny2 + i] = read_d(d2, i, s2);
    }
    for (usize k = 0; k < r_in2.size(); ++k) {
        const usize col = c_u2 + k;
        const usize src = r_in2[k];
        for (usize i = 0; i < n2; ++i) out.b[col * n + (n1 + i)] = b2(i, src);
        for (usize i = 0; i < ny2; ++i) d2_eff[col * ny2 + i] = read_d(d2, i, src);
    }

    // Output rows: [r_out1 | shared (y1 + y2) | r_out2]
    const usize r_sh = r_out1.size();
    const usize r_y2 = r_sh + ny_shared;
    for (usize k = 0; k < r_out1.size(); ++k) {
        const usize src = r_out1[k];
        for (usize j = 0; j < n1; ++j) out.c[j * ny + k] = c1(src, j);
        for (usize col = 0; col < nu; ++col) out.d[col * ny + k] = d1_eff[col * ny1 + src];
    }
    for (usize k = 0; k < ny_shared; ++k) {
        const usize row = r_sh + k;
        const usize s1 = out1_0based[k];
        const usize s2 = out2_0based[k];
        for (usize j = 0; j < n1; ++j) out.c[j * ny + row] = c1(s1, j);
        for (usize j = 0; j < n2; ++j) out.c[(n1 + j) * ny + row] = c2(s2, j);
        for (usize col = 0; col < nu; ++col) {
            out.d[col * ny + row] = d1_eff[col * ny1 + s1] + d2_eff[col * ny2 + s2];
        }
    }
    for (usize k = 0; k < r_out2.size(); ++k) {
        const usize row = r_y2 + k;
        const usize src = r_out2[k];
        for (usize j = 0; j < n2; ++j) out.c[(n1 + j) * ny + row] = c2(src, j);
        for (usize col = 0; col < nu; ++col) out.d[col * ny + row] = d2_eff[col * ny2 + src];
    }
    return out;
}

Result<MimoStateSpace> ss_feedback(
    MatRef<f64> a1, MatRef<f64> b1, MatRef<f64> c1, MatRef<f64> d1,
    MatRef<f64> a2, MatRef<f64> b2, MatRef<f64> c2, MatRef<f64> d2,
    ArrayRef<usize> feedin_0based,
    ArrayRef<usize> feedout_0based,
    f64 sign,
    Allocator* alloc
) {
    if (sign != -1.0 && sign != 1.0) {
        return Error{ErrorCode::InvalidArgument};
    }
    usize n1 = 0, nu1 = 0, ny1 = 0;
    usize n2 = 0, nu2 = 0, ny2 = 0;
    if (!resolve_ss_or_empty(a1, b1, c1, d1, n1, nu1, ny1) ||
        !resolve_ss_or_empty(a2, b2, c2, d2, n2, nu2, ny2)) {
        return Error{ErrorCode::InvalidArgument};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<usize> fi_buf(sa);
    Array<usize> fo_buf(sa);
    ArrayRef<usize> fi = feedin_0based;
    ArrayRef<usize> fo = feedout_0based;
    if (fi.empty() && fo.empty()) {
        if (ny1 != nu2 || nu1 != ny2) {
            return Error{ErrorCode::InvalidArgument};
        }
        fi_buf.resize(nu1);
        fo_buf.resize(ny1);
        for (usize k = 0; k < nu1; ++k) fi_buf[k] = k;
        for (usize k = 0; k < ny1; ++k) fo_buf[k] = k;
        fi = fi_buf.as_ref();
        fo = fo_buf.as_ref();
    } else {
        if (fi.size() != ny2 || fo.size() != nu2) {
            return Error{ErrorCode::InvalidArgument};
        }
        for (usize k = 0; k < fi.size(); ++k) {
            if (fi[k] >= nu1) return Error{ErrorCode::InvalidArgument};
        }
        for (usize k = 0; k < fo.size(); ++k) {
            if (fo[k] >= ny1) return Error{ErrorCode::InvalidArgument};
        }
    }

    // M = I_p2 - sign * D1(fo, fi) * D2   where p2 = ny2, m2 = nu2
    // Closed loop:
    //   y1_f = D1(fo, fi) * u1_f + ...
    // Solve M * y_sub = rhs, or solve (I - sign * D2 * D1_ff) on m2 outputs:
    // Let D1_f = D1(:, fi) (ny1 x p2), B1_f = B1(:, fi) (n1 x p2), C1_f = C1(fo, :) (m2 x n1),
    //     D1_fo = D1(fo, :) (m2 x nu1), D1_ff = D1(fo, fi) (m2 x p2).
    // Notice: y1_fo = C1_f * x1 + D1_fo * u + sign * D1_ff * (C2 * x2 + D2 * y1_fo)
    // => (I_m2 - sign * D1_ff * D2) * y1_fo = C1_f * x1 + sign * D1_ff * C2 * x2 + D1_fo * u.
    // Once we have y1_fo = E_inv * (...), y2 = C2 * x2 + D2 * y1_fo, and:
    //   u1 = u + e_in(sign * y2),
    //   dx1 = A1 * x1 + B1 * u + sign * B1_f * y2,
    //   dx2 = A2 * x2 + B2 * y1_fo,
    //   y1  = C1 * x1 + D1 * u + sign * D1_f * y2.
    const usize p2 = ny2;
    const usize m2 = nu2;
    Array<f64> minv(m2 * m2, 0.0, sa);
    if (m2 > 0) {
        Array<f64> m_mat(m2 * m2, 0.0, sa);
        for (usize j = 0; j < m2; ++j) {
            for (usize i = 0; i < m2; ++i) {
                f64 acc = (i == j) ? 1.0 : 0.0;
                for (usize k = 0; k < p2; ++k) {
                    acc -= sign * read_d(d1, fo[i], fi[k]) * read_d(d2, k, j);
                }
                m_mat[j * m2 + i] = acc;
            }
        }
        const Error inv_err = detail::invert_square(
            MatRef<f64>(m_mat.as_ref(), m2, m2),
            MutMatRef<f64>(minv.as_mut_ref(), m2, m2),
            sa
        );
        if (!inv_err.is_ok()) {
            return Error{ErrorCode::Singular};
        }
    }

    // y1_fo = Sx1 * x1 + Sx2 * x2 + Su * u
    Array<f64> sx1(m2 * n1, 0.0, sa);
    Array<f64> sx2(m2 * n2, 0.0, sa);
    Array<f64> su(m2 * nu1, 0.0, sa);
    for (usize r = 0; r < m2; ++r) {
        for (usize col = 0; col < n1; ++col) {
            f64 acc = 0.0;
            for (usize l = 0; l < m2; ++l) {
                acc += minv[l * m2 + r] * c1(fo[l], col);
            }
            sx1[col * m2 + r] = acc;
        }
        for (usize col = 0; col < n2; ++col) {
            f64 acc = 0.0;
            for (usize l = 0; l < m2; ++l) {
                f64 fc2 = 0.0;
                for (usize k = 0; k < p2; ++k) {
                    fc2 += read_d(d1, fo[l], fi[k]) * c2(k, col);
                }
                acc += minv[l * m2 + r] * (sign * fc2);
            }
            sx2[col * m2 + r] = acc;
        }
        for (usize col = 0; col < nu1; ++col) {
            f64 acc = 0.0;
            for (usize l = 0; l < m2; ++l) {
                acc += minv[l * m2 + r] * read_d(d1, fo[l], col);
            }
            su[col * m2 + r] = acc;
        }
    }

    // y2 = D2 * y1_fo + C2 * x2 = Y2x1 * x1 + Y2x2 * x2 + Y2u * u
    Array<f64> y2x1(p2 * n1, 0.0, sa);
    Array<f64> y2x2(p2 * n2, 0.0, sa);
    Array<f64> y2u(p2 * nu1, 0.0, sa);
    for (usize k = 0; k < p2; ++k) {
        for (usize col = 0; col < n1; ++col) {
            f64 acc = 0.0;
            for (usize r = 0; r < m2; ++r) acc += read_d(d2, k, r) * sx1[col * m2 + r];
            y2x1[col * p2 + k] = acc;
        }
        for (usize col = 0; col < n2; ++col) {
            f64 acc = c2(k, col);
            for (usize r = 0; r < m2; ++r) acc += read_d(d2, k, r) * sx2[col * m2 + r];
            y2x2[col * p2 + k] = acc;
        }
        for (usize col = 0; col < nu1; ++col) {
            f64 acc = 0.0;
            for (usize r = 0; r < m2; ++r) acc += read_d(d2, k, r) * su[col * m2 + r];
            y2u[col * p2 + k] = acc;
        }
    }

    const usize n = n1 + n2;
    MimoStateSpace out(alloc);
    KEEL_TRY(copy_ss_outputs(out, n, ny1, nu1, alloc));

    // Acl, Bcl
    for (usize j = 0; j < n1; ++j) {
        for (usize i = 0; i < n1; ++i) {
            f64 acc = a1(i, j);
            for (usize k = 0; k < p2; ++k) acc += sign * b1(i, fi[k]) * y2x1[j * p2 + k];
            out.a[j * n + i] = acc;
        }
        for (usize i = 0; i < n2; ++i) {
            f64 acc = 0.0;
            for (usize r = 0; r < m2; ++r) acc += b2(i, r) * sx1[j * m2 + r];
            out.a[j * n + (n1 + i)] = acc;
        }
    }
    for (usize j = 0; j < n2; ++j) {
        for (usize i = 0; i < n1; ++i) {
            f64 acc = 0.0;
            for (usize k = 0; k < p2; ++k) acc += sign * b1(i, fi[k]) * y2x2[j * p2 + k];
            out.a[(n1 + j) * n + i] = acc;
        }
        for (usize i = 0; i < n2; ++i) {
            f64 acc = a2(i, j);
            for (usize r = 0; r < m2; ++r) acc += b2(i, r) * sx2[j * m2 + r];
            out.a[(n1 + j) * n + (n1 + i)] = acc;
        }
    }
    for (usize j = 0; j < nu1; ++j) {
        for (usize i = 0; i < n1; ++i) {
            f64 acc = b1(i, j);
            for (usize k = 0; k < p2; ++k) acc += sign * b1(i, fi[k]) * y2u[j * p2 + k];
            out.b[j * n + i] = acc;
        }
        for (usize i = 0; i < n2; ++i) {
            f64 acc = 0.0;
            for (usize r = 0; r < m2; ++r) acc += b2(i, r) * su[j * m2 + r];
            out.b[j * n + (n1 + i)] = acc;
        }
    }

    // Ccl, Dcl
    for (usize i = 0; i < ny1; ++i) {
        for (usize j = 0; j < n1; ++j) {
            f64 acc = c1(i, j);
            for (usize k = 0; k < p2; ++k) acc += sign * read_d(d1, i, fi[k]) * y2x1[j * p2 + k];
            out.c[j * ny1 + i] = acc;
        }
        for (usize j = 0; j < n2; ++j) {
            f64 acc = 0.0;
            for (usize k = 0; k < p2; ++k) acc += sign * read_d(d1, i, fi[k]) * y2x2[j * p2 + k];
            out.c[(n1 + j) * ny1 + i] = acc;
        }
        for (usize j = 0; j < nu1; ++j) {
            f64 acc = read_d(d1, i, j);
            for (usize k = 0; k < p2; ++k) acc += sign * read_d(d1, i, fi[k]) * y2u[j * p2 + k];
            out.d[j * ny1 + i] = acc;
        }
    }
    return out;
}

Result<Array<c64>> tzero_ss(
    MatRef<f64> a,
    MatRef<f64> b,
    MatRef<f64> c,
    MatRef<f64> d,
    Allocator* alloc
) {
    usize n = 0, m = 0, p = 0;
    if (!resolve_ss_or_empty(a, b, c, d, n, m, p)) {
        return Error{ErrorCode::InvalidArgument};
    }
    Array<c64> zeros(alloc);
    if (p != m) {
        return zeros;
    }
    if (n == 0) {
        return zeros;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    const usize dim = n + m;
    Array<c64> pen_a(dim * dim, c64(0.0, 0.0), sa);
    Array<c64> pen_b(dim * dim, c64(0.0, 0.0), sa);
    f64 norm_scale = 1.0;
    for (usize j = 0; j < n; ++j) {
        pen_b[j * dim + j] = c64(1.0, 0.0);
        for (usize i = 0; i < n; ++i) {
            const f64 v = a(i, j);
            pen_a[j * dim + i] = c64(v, 0.0);
            norm_scale = keel::max(norm_scale, keel::abs(v));
        }
        for (usize i = 0; i < p; ++i) {
            const f64 v = c(i, j);
            pen_a[j * dim + (n + i)] = c64(v, 0.0);
            norm_scale = keel::max(norm_scale, keel::abs(v));
        }
    }
    for (usize j = 0; j < m; ++j) {
        for (usize i = 0; i < n; ++i) {
            const f64 v = b(i, j);
            pen_a[(n + j) * dim + i] = c64(v, 0.0);
            norm_scale = keel::max(norm_scale, keel::abs(v));
        }
        for (usize i = 0; i < p; ++i) {
            const f64 v = read_d(d, i, j);
            pen_a[(n + j) * dim + (n + i)] = c64(v, 0.0);
            norm_scale = keel::max(norm_scale, keel::abs(v));
        }
    }
    Array<c64> aa(dim * dim, c64(0.0, 0.0), sa);
    Array<c64> bb(dim * dim, c64(0.0, 0.0), sa);
    Array<c64> q(dim * dim, c64(0.0, 0.0), sa);
    Array<c64> z(dim * dim, c64(0.0, 0.0), sa);
    KEEL_TRY(keel::linalg::qz_complex(
        MatRef<c64>(pen_a.as_ref(), dim, dim),
        MatRef<c64>(pen_b.as_ref(), dim, dim),
        MutMatRef<c64>(aa.as_mut_ref(), dim, dim),
        MutMatRef<c64>(bb.as_mut_ref(), dim, dim),
        MutMatRef<c64>(q.as_mut_ref(), dim, dim),
        MutMatRef<c64>(z.as_mut_ref(), dim, dim),
        sa
    ));
    for (usize i = 0; i < dim; ++i) {
        const c64 ai = aa[i * dim + i];
        const c64 bi = bb[i * dim + i];
        const f64 mag_b = keel::abs(bi);
        const f64 mag_a = keel::abs(ai);
        if (mag_b > 1e-10 * norm_scale && mag_b * 1e9 > mag_a) {
            zeros.push_back(ai / bi);
        }
    }
    return zeros;
}

} // namespace stem::control
