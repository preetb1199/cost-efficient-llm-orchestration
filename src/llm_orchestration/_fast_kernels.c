/* Fast C kernel for 2D augmented-state nonlinear Bellman backward induction.
 *
 * Implements the transformed zero-terminal recursion of Appendix E.2 (Li et al., 2026):
 *   U(L, w) = min_{j in [M]} {
 *       c_j + C_w * ((w + mu_j)^rho - w^rho)
 *       + q_j(L) * U(L + ell_j(A), w + mu_j)
 *       + (1 - q_j(L)) * U(L + ell_j(B), w + mu_j)
 *   },   -B_alpha < L < A_alpha,
 * with U(L, w) = 0 for L <= -B_alpha or L >= A_alpha.
 *
 * Because every model has strictly positive deterministic latency mu_j > 0,
 * each waiting-time slice w_i depends strictly on later slices w > w_i,
 * allowing exact single-pass backward induction from i = n_w - 1 down to i = 0.
 *
 * Tail clamping: when w + mu_j >= W_max, the continuation value U(L', w') is
 * evaluated at the terminal slice i = n_w - 1 (where U(., W_max) is initialized
 * by the caller, either 0 or the local tangent 1D Bellman continuation).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>

void solve_nonlinear_bellman_c(
    int n_l,
    int n_w,
    int m_models,
    double dw,
    double c_w,
    double rho,
    const double *cost_cents,      /* [m_models] */
    const double *mu_s,            /* [m_models] */
    const double *q_mat,           /* [m_models * n_int] where n_int = n_l - 2 */
    const int32_t *idx_a,          /* [m_models * n_int] */
    const double *w0_a,            /* [m_models * n_int] */
    const double *w1_a,            /* [m_models * n_int] */
    const int32_t *idx_b,          /* [m_models * n_int] */
    const double *w0_b,            /* [m_models * n_int] */
    const double *w1_b,            /* [m_models * n_int] */
    double *u_grid,                /* [n_w * n_l], row-major: u[iw * n_l + il]; last row pre-initialized */
    int32_t *action_w0             /* [n_l], optimal action at w = 0 */
) {
    const int n_int = n_l - 2;
    const double inv_dw = 1.0 / dw;
    const int max_iw = n_w - 1;

    /* Precompute fixed waiting-time shift indices and interpolation weights for each model */
    int w_shift_idx[128];
    double w_shift_frac[128];
    /* Note: supports up to 128 models stack-allocated; validated by Python caller */
    for (int j = 0; j < m_models; ++j) {
        double shift = mu_s[j] * inv_dw;
        int si = (int)floor(shift);
        w_shift_idx[j] = si;
        w_shift_frac[j] = shift - (double)si;
    }

    /* Backward induction over waiting-time slices iw = n_w - 2 down to 0 */
    for (int iw = n_w - 2; iw >= 0; --iw) {
        const double w_val = (double)iw * dw;
        const double w_pow = (rho == 1.0) ? w_val : pow(w_val, rho);
        double *u_cur = u_grid + (size_t)iw * (size_t)n_l;

        u_cur[0] = 0.0;
        u_cur[n_l - 1] = 0.0;

        /* Precompute per-model pointers to future w-slices and incremental step cost */
        double step_cost[128];
        const double *u_fut0[128];
        const double *u_fut1[128];
        double wf0[128];
        double wf1[128];

        for (int j = 0; j < m_models; ++j) {
            double w_next = w_val + mu_s[j];
            double inc_w = (rho == 1.0) ? mu_s[j] : (pow(w_next, rho) - w_pow);
            step_cost[j] = cost_cents[j] + c_w * inc_w;

            double pos_w = (double)iw + (double)w_shift_idx[j] + w_shift_frac[j];
            int i0 = (int)floor(pos_w);
            if (i0 >= max_iw) {
                u_fut0[j] = u_grid + (size_t)max_iw * (size_t)n_l;
                u_fut1[j] = u_fut0[j];
                wf0[j] = 1.0;
                wf1[j] = 0.0;
            } else {
                double frac = pos_w - (double)i0;
                u_fut0[j] = u_grid + (size_t)i0 * (size_t)n_l;
                u_fut1[j] = u_grid + (size_t)(i0 + 1) * (size_t)n_l;
                wf0[j] = 1.0 - frac;
                wf1[j] = frac;
            }
        }

        /* Initialize with model j = 0 */
        {
            const double sc = step_cost[0];
            const double *f0 = u_fut0[0];
            const double *f1 = u_fut1[0];
            const double fw0 = wf0[0];
            const double fw1 = wf1[0];
            const double *q_row = q_mat;
            const int32_t *ia_row = idx_a;
            const double *w0a_row = w0_a;
            const double *w1a_row = w1_a;
            const int32_t *ib_row = idx_b;
            const double *w0b_row = w0_b;
            const double *w1b_row = w1_b;

            for (int k = 0; k < n_int; ++k) {
                int ia = ia_row[k];
                int ib = ib_row[k];
                double ua0 = w0a_row[k] * f0[ia] + w1a_row[k] * f0[ia + 1];
                double ua1 = w0a_row[k] * f1[ia] + w1a_row[k] * f1[ia + 1];
                double ua = fw0 * ua0 + fw1 * ua1;

                double ub0 = w0b_row[k] * f0[ib] + w1b_row[k] * f0[ib + 1];
                double ub1 = w0b_row[k] * f1[ib] + w1b_row[k] * f1[ib + 1];
                double ub = fw0 * ub0 + fw1 * ub1;

                double q = q_row[k];
                u_cur[k + 1] = sc + q * ua + (1.0 - q) * ub;
                if (iw == 0) {
                    action_w0[k + 1] = 0;
                }
            }
        }

        /* Take element-wise minimum over remaining models j = 1 .. m_models - 1 */
        for (int j = 1; j < m_models; ++j) {
            const size_t off = (size_t)j * (size_t)n_int;
            const double sc = step_cost[j];
            const double *f0 = u_fut0[j];
            const double *f1 = u_fut1[j];
            const double fw0 = wf0[j];
            const double fw1 = wf1[j];
            const double *q_row = q_mat + off;
            const int32_t *ia_row = idx_a + off;
            const double *w0a_row = w0_a + off;
            const double *w1a_row = w1_a + off;
            const int32_t *ib_row = idx_b + off;
            const double *w0b_row = w0_b + off;
            const double *w1b_row = w1_b + off;

            for (int k = 0; k < n_int; ++k) {
                int ia = ia_row[k];
                int ib = ib_row[k];
                double ua0 = w0a_row[k] * f0[ia] + w1a_row[k] * f0[ia + 1];
                double ua1 = w0a_row[k] * f1[ia] + w1a_row[k] * f1[ia + 1];
                double ua = fw0 * ua0 + fw1 * ua1;

                double ub0 = w0b_row[k] * f0[ib] + w1b_row[k] * f0[ib + 1];
                double ub1 = w0b_row[k] * f1[ib] + w1b_row[k] * f1[ib + 1];
                double ub = fw0 * ub0 + fw1 * ub1;

                double q = q_row[k];
                double cand = sc + q * ua + (1.0 - q) * ub;
                if (cand < u_cur[k + 1]) {
                    u_cur[k + 1] = cand;
                    if (iw == 0) {
                        action_w0[k + 1] = j;
                    }
                }
            }
        }
    }

    action_w0[0] = -1;
    action_w0[n_l - 1] = -1;
}
