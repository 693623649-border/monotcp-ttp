import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

_CORE_DEVICE_CODE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD static inline
#endif

#define MAX_M 10
#define MAX_K 12
#define MAX_T (MAX_M * MAX_K + 1)
#define MAX_L 72

HD void pava_inc(double *y, const double *w, int n) {
    double bv[MAX_K];
    double bw[MAX_K];
    int bs[MAX_K];
    int be[MAX_K];
    int top = 0;
    for (int i = 0; i < n; ++i) {
        bv[top] = y[i];
        bw[top] = w[i];
        bs[top] = i;
        be[top] = i;
        while (top > 0 && bv[top - 1] > bv[top]) {
            double nw = bw[top - 1] + bw[top];
            bv[top - 1] = (bv[top - 1] * bw[top - 1] + bv[top] * bw[top]) / nw;
            bw[top - 1] = nw;
            be[top - 1] = be[top];
            top--;
        }
        top++;
    }
    for (int b = 0; b < top; ++b) {
        for (int i = bs[b]; i <= be[b]; ++i) {
            y[i] = bv[b];
        }
    }
}

HD void pava_dec(double *y, const double *w, int n) {
    double bv[MAX_M];
    double bw[MAX_M];
    int bs[MAX_M];
    int be[MAX_M];
    int top = 0;
    for (int i = 0; i < n; ++i) {
        bv[top] = y[i];
        bw[top] = w[i];
        bs[top] = i;
        be[top] = i;
        while (top > 0 && bv[top - 1] < bv[top]) {
            double nw = bw[top - 1] + bw[top];
            bv[top - 1] = (bv[top - 1] * bw[top - 1] + bv[top] * bw[top]) / nw;
            bw[top - 1] = nw;
            be[top - 1] = be[top];
            top--;
        }
        top++;
    }
    for (int b = 0; b < top; ++b) {
        for (int i = bs[b]; i <= be[b]; ++i) {
            y[i] = bv[b];
        }
    }
}

#define QUANTILE_TIE_TOL 1e-12

HD double generalized_inverse_exact(double x, const double *xp, const double *fp, int n) {
    double zero_cut = xp[0] + QUANTILE_TIE_TOL;
    if (x <= zero_cut) {
        int lo = 0;
        int hi = n;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (xp[mid] <= zero_cut) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        int last = lo - 1;
        if (last < 0) last = 0;
        if (last >= n) last = n - 1;
        return fp[last];
    }
    double target = x - QUANTILE_TIE_TOL;
    if (target > xp[n - 1]) return fp[n - 1];
    int lo = 0;
    int hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (xp[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int j = lo;
    if (j <= 0) return fp[0];
    double x0 = xp[j - 1];
    double x1 = xp[j];
    double denom = x1 - x0;
    if (denom <= 0.0 || x >= x1 - QUANTILE_TIE_TOL) return fp[j];
    double w = (x - x0) / denom;
    if (w < 0.0) w = 0.0;
    if (w > 1.0) w = 1.0;
    return fp[j - 1] + w * (fp[j] - fp[j - 1]);
}

HD void score_step_knots(
    const double *q_step,
    const double *u_step,
    int nk,
    double obs,
    double *out4
) {
    double crps_sum = 0.0;
    for (int k = 0; k < nk - 1; ++k) {
        double left = obs - q_step[k];
        double right = obs - q_step[k + 1];
        double lower = u_step[k];
        double upper = u_step[k + 1];
        double dur = upper - lower;
        double il = lower * left - (left < 0.0 ? left : 0.0);
        double ir = upper * right - (right < 0.0 ? right : 0.0);
        double diff_lr = left - right;
        double zf = 0.0;
        if (left != right) {
            zf = left / diff_lr;
            if (zf < 0.0) zf = 0.0;
            if (zf > 1.0) zf = 1.0;
        }
        int kink = ((left > 0.0) != (right > 0.0)) ? 1 : 0;
        double corr = kink ? (fabs(diff_lr) * zf * (1.0 - zf)) : 0.0;
        crps_sum += dur * ((il + ir - corr) * 0.5 - dur * (right - left) / 6.0);
    }
    out4[0] = 2.0 * crps_sum;
    const double tails[3] = {0.90, 0.95, 0.99};
    for (int t = 0; t < 3; ++t) {
        double qt = generalized_inverse_exact(tails[t], u_step, q_step, nk);
        double err = obs - qt;
        double a = tails[t] * err;
        double b = (tails[t] - 1.0) * err;
        out4[1 + t] = (a > b) ? a : b;
    }
}

HD int unique_sizes_measure(
    const double *sizes,
    int M,
    double *atoms,
    int *inverse,
    double *ws
) {
    double tmp[MAX_M];
    for (int m = 0; m < M; ++m) tmp[m] = sizes[m];
    for (int i = 1; i < M; ++i) {
        double v = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > v) {
            tmp[j + 1] = tmp[j];
            j--;
        }
        tmp[j + 1] = v;
    }
    int U = 0;
    for (int i = 0; i < M; ++i) {
        if (U == 0 || tmp[i] != atoms[U - 1]) {
            atoms[U] = tmp[i];
            ws[U] = 1.0;
            U++;
        } else {
            ws[U - 1] += 1.0;
        }
    }
    for (int u = 0; u < U; ++u) ws[u] /= (double)M;
    for (int m = 0; m < M; ++m) {
        double s = sizes[m];
        int found = 0;
        for (int u = 0; u < U; ++u) {
            if (atoms[u] == s) {
                found = u;
                break;
            }
        }
        inverse[m] = found;
    }
    return U;
}

HD void eval_projection_row(
    const float *raw_q_row,
    const double *sizes_row,
    double floor_val,
    int action,
    double obs,
    int M,
    int K,
    const double *metric_levels,
    int L,
    int space_mode,
    double *out_score4,
    int32_t *out_counts6
) {
    double fl = (floor_val > 0.0) ? floor_val : 0.0;
    double atoms[MAX_M];
    int inverse[MAX_M];
    double ws[MAX_M];
    int U = unique_sizes_measure(sizes_row, M, atoms, inverse, ws);

    double q_interp[MAX_M][MAX_L];

    if (space_mode == 0) {
        double z[MAX_M][MAX_K];
        int cnt[MAX_M];
        for (int u = 0; u < U; ++u) {
            cnt[u] = 0;
            for (int k = 0; k < K; ++k) z[u][k] = 0.0;
        }
        for (int m = 0; m < M; ++m) {
            int u = inverse[m];
            cnt[u]++;
            for (int k = 0; k < K; ++k) {
                z[u][k] += (double)raw_q_row[m * K + k];
            }
        }
        for (int u = 0; u < U; ++u) {
            double inv_c = 1.0 / (double)cnt[u];
            for (int k = 0; k < K; ++k) z[u][k] *= inv_c;
        }

        double prob[MAX_K];
        for (int k = 0; k < K; ++k) prob[k] = 1.0 / (double)K;

        double row_res[MAX_M][MAX_K];
        double col_res[MAX_M][MAX_K];
        double row_buf[MAX_M][MAX_K];
        double before[MAX_M][MAX_K];
        for (int u = 0; u < U; ++u) {
            for (int k = 0; k < K; ++k) {
                row_res[u][k] = 0.0;
                col_res[u][k] = 0.0;
            }
        }

        for (int iter = 0; iter < 10000; ++iter) {
            for (int u = 0; u < U; ++u) {
                for (int k = 0; k < K; ++k) before[u][k] = z[u][k];
            }
            for (int u = 0; u < U; ++u) {
                double rin[MAX_K];
                double r[MAX_K];
                for (int k = 0; k < K; ++k) {
                    rin[k] = z[u][k] + row_res[u][k];
                    r[k] = rin[k];
                }
                pava_inc(r, prob, K);
                for (int k = 0; k < K; ++k) {
                    if (r[k] < fl) r[k] = fl;
                    row_buf[u][k] = r[k];
                    row_res[u][k] = rin[k] - r[k];
                }
            }
            for (int k = 0; k < K; ++k) {
                double cin[MAX_M];
                double c[MAX_M];
                for (int u = 0; u < U; ++u) {
                    cin[u] = row_buf[u][k] + col_res[u][k];
                    c[u] = cin[u];
                }
                pava_inc(c, ws, U);
                for (int u = 0; u < U; ++u) {
                    z[u][k] = c[u];
                    col_res[u][k] = cin[u] - c[u];
                }
            }
            double max_diff = 0.0;
            double min_step = 0.0;
            for (int u = 0; u < U; ++u) {
                for (int k = 0; k < K; ++k) {
                    double d = fabs(before[u][k] - z[u][k]);
                    if (d > max_diff) max_diff = d;
                    if (k > 0) {
                        double st = z[u][k] - z[u][k - 1];
                        if (st < min_step) min_step = st;
                    }
                }
            }
            if (max_diff <= 1e-10 && min_step >= -1e-10) break;
        }
        for (int u = 0; u < U; ++u) {
            for (int k = 1; k < K; ++k) {
                if (z[u][k] < z[u][k - 1]) z[u][k] = z[u][k - 1];
            }
        }

        int nk = 2 * K;
        double u_step[2 * MAX_K];
        u_step[0] = 0.0;
        for (int k = 0; k < K - 1; ++k) {
            double uv = (double)(k + 1) / (double)K;
            u_step[2 * k + 1] = uv;
            u_step[2 * k + 2] = uv;
        }
        u_step[nk - 1] = 1.0;

        double q_step[2 * MAX_K];
        int au = inverse[action];
        for (int k = 0; k < K; ++k) {
            q_step[2 * k] = z[au][k];
            q_step[2 * k + 1] = z[au][k];
        }
        score_step_knots(q_step, u_step, nk, obs, out_score4);

        for (int m = 0; m < M; ++m) {
            int um = inverse[m];
            for (int k = 0; k < K; ++k) {
                q_step[2 * k] = z[um][k];
                q_step[2 * k + 1] = z[um][k];
            }
            for (int l = 0; l < L; ++l) {
                q_interp[m][l] = generalized_inverse_exact(metric_levels[l], u_step, q_step, nk);
            }
        }
    } else {
        double raw_vals[MAX_T];
        int total_v = M * K + 1;
        for (int idx = 0; idx < M * K; ++idx) {
            raw_vals[idx] = (double)raw_q_row[idx];
        }
        raw_vals[M * K] = fl;
        for (int i = 1; i < total_v; ++i) {
            double v = raw_vals[i];
            int j = i - 1;
            while (j >= 0 && raw_vals[j] > v) {
                raw_vals[j + 1] = raw_vals[j];
                j--;
            }
            raw_vals[j + 1] = v;
        }
        double times[MAX_T];
        int T = 0;
        for (int i = 0; i < total_v; ++i) {
            if (T == 0 || raw_vals[i] != times[T - 1]) {
                times[T++] = raw_vals[i];
            }
        }

        double proj[MAX_M][MAX_T];
        int cnt[MAX_M];
        double ws_int[MAX_M];
        for (int u = 0; u < U; ++u) cnt[u] = 0;
        for (int m = 0; m < M; ++m) cnt[inverse[m]]++;
        for (int u = 0; u < U; ++u) ws_int[u] = (double)cnt[u];

        for (int t = 0; t < T; ++t) {
            double tt = times[t];
            if (tt < fl) {
                for (int u = 0; u < U; ++u) proj[u][t] = 0.0;
                continue;
            }
            double col[MAX_M];
            for (int u = 0; u < U; ++u) col[u] = 0.0;
            for (int m = 0; m < M; ++m) {
                int c = 0;
                for (int k = 0; k < K; ++k) {
                    if ((double)raw_q_row[m * K + k] <= tt) c++;
                }
                col[inverse[m]] += (double)c / (double)K;
            }
            for (int u = 0; u < U; ++u) col[u] /= ws_int[u];
            pava_dec(col, ws_int, U);
            for (int u = 0; u < U; ++u) {
                double v = col[u];
                if (v < 0.0) v = 0.0;
                if (v > 1.0) v = 1.0;
                proj[u][t] = v;
            }
        }

        int nk = 2 * T;
        double q_step[2 * MAX_T];
        double u_step[2 * MAX_T];
        for (int t = 0; t < T; ++t) {
            q_step[2 * t] = times[t];
            q_step[2 * t + 1] = times[t];
        }

        int au = inverse[action];
        u_step[0] = 0.0;
        for (int t = 0; t < T - 1; ++t) {
            u_step[2 * t + 1] = proj[au][t];
            u_step[2 * t + 2] = proj[au][t];
        }
        u_step[nk - 1] = proj[au][T - 1];
        score_step_knots(q_step, u_step, nk, obs, out_score4);

        for (int m = 0; m < M; ++m) {
            int um = inverse[m];
            u_step[0] = 0.0;
            for (int t = 0; t < T - 1; ++t) {
                u_step[2 * t + 1] = proj[um][t];
                u_step[2 * t + 2] = proj[um][t];
            }
            u_step[nk - 1] = proj[um][T - 1];
            for (int l = 0; l < L; ++l) {
                q_interp[m][l] = generalized_inverse_exact(metric_levels[l], u_step, q_step, nk);
            }
        }
    }

    int32_t inv = 0;
    int32_t pair_pts = 0;
    for (int a = 0; a < M; ++a) {
        for (int b = a + 1; b < M; ++b) {
            if (sizes_row[a] < sizes_row[b]) {
                pair_pts += L;
                for (int l = 0; l < L; ++l) {
                    if (q_interp[a][l] > q_interp[b][l]) inv++;
                }
            } else if (sizes_row[a] > sizes_row[b]) {
                pair_pts += L;
                for (int l = 0; l < L; ++l) {
                    if (q_interp[b][l] > q_interp[a][l]) inv++;
                }
            }
        }
    }
    int32_t cross = 0;
    int32_t floor_viol = 0;
    for (int m = 0; m < M; ++m) {
        for (int l = 0; l < L; ++l) {
            if (l > 0 && q_interp[m][l] < q_interp[m][l - 1]) cross++;
            if (q_interp[m][l] < fl) floor_viol++;
        }
    }
    out_counts6[0] = inv;
    out_counts6[1] = pair_pts;
    out_counts6[2] = cross;
    out_counts6[3] = M * (L - 1);
    out_counts6[4] = floor_viol;
    out_counts6[5] = M * L;
}

HD void eval_lgbm_row(
    const float *x_row,
    int n_boosters,
    const int32_t *booster_tree_offsets,
    const int32_t *tree_node_offsets,
    const int32_t *feat,
    const int32_t *left,
    const int32_t *right,
    const uint8_t *default_left,
    const double *val,
    float *out_row
) {
    for (int b = 0; b < n_boosters; ++b) {
        double acc = 0.0;
        int t_start = booster_tree_offsets[b];
        int t_end = booster_tree_offsets[b + 1];
        for (int t = t_start; t < t_end; ++t) {
            int node = tree_node_offsets[t];
            while (feat[node] >= 0) {
                double v = (double)x_row[feat[node]];
                int go_left = isnan(v) ? (int)default_left[node] : (v <= val[node]);
                node = go_left ? left[node] : right[node];
            }
            acc += val[node];
        }
        out_row[b] = (float)acc;
    }
}
"""

_CPU_WRAPPER = r"""
#ifdef _OPENMP
#include <omp.h>
#endif

void lgbm_predict_cpu(
    const float *x,
    int64_t n_rows,
    int32_t n_features,
    int32_t n_boosters,
    const int32_t *booster_tree_offsets,
    const int32_t *tree_node_offsets,
    const int32_t *feat,
    const int32_t *left,
    const int32_t *right,
    const uint8_t *default_left,
    const double *val,
    float *out
) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < n_rows; ++i) {
        eval_lgbm_row(
            x + i * (int64_t)n_features,
            n_boosters,
            booster_tree_offsets,
            tree_node_offsets,
            feat,
            left,
            right,
            default_left,
            val,
            out + i * (int64_t)n_boosters
        );
    }
}

void project_eval_cpu(
    const float *raw_q,
    const double *sizes,
    const double *floors,
    const int32_t *actions,
    const double *labels,
    int64_t n_rows,
    int32_t M,
    int32_t K,
    const double *metric_levels,
    int32_t L,
    int32_t space_mode,
    double *out_scores,
    int32_t *out_counts
) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32)
#endif
    for (int64_t i = 0; i < n_rows; ++i) {
        eval_projection_row(
            raw_q + i * (int64_t)(M * K),
            sizes + i * (int64_t)M,
            floors[i],
            actions[i],
            labels[i],
            M,
            K,
            metric_levels,
            L,
            space_mode,
            out_scores + i * 4,
            out_counts + i * 6
        );
    }
}
"""

_CUDA_WRAPPER = r"""
#include <cuda_runtime.h>

__global__ void lgbm_predict_kernel(
    const float *x,
    int64_t n_rows,
    int32_t n_features,
    int32_t n_boosters,
    const int32_t *booster_tree_offsets,
    const int32_t *tree_node_offsets,
    const int32_t *feat,
    const int32_t *left,
    const int32_t *right,
    const uint8_t *default_left,
    const double *val,
    float *out
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;
    eval_lgbm_row(
        x + i * (int64_t)n_features,
        n_boosters,
        booster_tree_offsets,
        tree_node_offsets,
        feat,
        left,
        right,
        default_left,
        val,
        out + i * (int64_t)n_boosters
    );
}

__global__ void project_eval_kernel(
    const float *raw_q,
    const double *sizes,
    const double *floors,
    const int32_t *actions,
    const double *labels,
    int64_t n_rows,
    int32_t M,
    int32_t K,
    const double *metric_levels,
    int32_t L,
    int32_t space_mode,
    double *out_scores,
    int32_t *out_counts
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;
    eval_projection_row(
        raw_q + i * (int64_t)(M * K),
        sizes + i * (int64_t)M,
        floors[i],
        actions[i],
        labels[i],
        M,
        K,
        metric_levels,
        L,
        space_mode,
        out_scores + i * 4,
        out_counts + i * 6
    );
}

extern "C" int lgbm_predict_cuda(
    const float *x,
    int64_t n_rows,
    int32_t n_features,
    int32_t n_boosters,
    const int32_t *booster_tree_offsets,
    const int32_t *tree_node_offsets,
    const int32_t *feat,
    const int32_t *left,
    const int32_t *right,
    const uint8_t *default_left,
    const double *val,
    float *out,
    void *stream_ptr
) {
    if (n_rows <= 0) return 0;
    int threads = 256;
    int blocks = (int)((n_rows + threads - 1) / threads);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    lgbm_predict_kernel<<<blocks, threads, 0, stream>>>(
        x, n_rows, n_features, n_boosters,
        booster_tree_offsets, tree_node_offsets,
        feat, left, right, default_left, val, out
    );
    return (int)cudaGetLastError();
}

extern "C" int project_eval_cuda(
    const float *raw_q,
    const double *sizes,
    const double *floors,
    const int32_t *actions,
    const double *labels,
    int64_t n_rows,
    int32_t M,
    int32_t K,
    const double *metric_levels,
    int32_t L,
    int32_t space_mode,
    double *out_scores,
    int32_t *out_counts,
    void *stream_ptr
) {
    if (n_rows <= 0) return 0;
    int threads = 128;
    int blocks = (int)((n_rows + threads - 1) / threads);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    project_eval_kernel<<<blocks, threads, 0, stream>>>(
        raw_q, sizes, floors, actions, labels, n_rows,
        M, K, metric_levels, L, space_mode,
        out_scores, out_counts
    );
    return (int)cudaGetLastError();
}
"""

_CPU_LIB = None
_CPU_TRIED = False
_CUDA_LIB = None
_CUDA_TRIED = False


def _configure_cpu_lib(lib):
    lib.lgbm_predict_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.lgbm_predict_cpu.restype = None
    lib.project_eval_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.project_eval_cpu.restype = None
    return lib


def _configure_cuda_lib(lib):
    lib.lgbm_predict_cuda.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.lgbm_predict_cuda.restype = ctypes.c_int
    lib.project_eval_cuda.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.project_eval_cuda.restype = ctypes.c_int
    return lib


def load_cpu_accel():
    global _CPU_LIB, _CPU_TRIED
    if _CPU_TRIED:
        return _CPU_LIB
    _CPU_TRIED = True
    src = _CORE_DEVICE_CODE + "\n" + _CPU_WRAPPER
    digest = hashlib.sha256(src.encode()).hexdigest()[:16]
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    out_path = Path(tempfile.gettempdir()) / f"monotcp_accel_cpu_{digest}{ext}"
    if out_path.is_file():
        try:
            _CPU_LIB = _configure_cpu_lib(ctypes.CDLL(str(out_path)))
            return _CPU_LIB
        except OSError:
            pass
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    c_path = out_path.with_suffix(".c")
    tmp_out = out_path.with_name(f"{out_path.stem}.{os.getpid()}{ext}")
    c_path.write_text(src, encoding="utf-8")
    flag_sets = (
        ["-O3", "-fopenmp", "-shared", "-fPIC", "-lm"],
        ["-O3", "-shared", "-fPIC", "-lm"],
    )
    for flags in flag_sets:
        cmd = [cc, *flags, str(c_path), "-o", str(tmp_out)]
        proc = subprocess.run(cmd, check=False, capture_output=True)
        if proc.returncode == 0 and tmp_out.is_file():
            try:
                tmp_out.replace(out_path)
                _CPU_LIB = _configure_cpu_lib(ctypes.CDLL(str(out_path)))
                return _CPU_LIB
            except OSError:
                pass
        tmp_out.unlink(missing_ok=True)
    return None


def load_cuda_accel(device):
    global _CUDA_LIB, _CUDA_TRIED
    if _CUDA_TRIED:
        return _CUDA_LIB
    _CUDA_TRIED = True
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    nvcc = shutil.which("nvcc")
    if not nvcc:
        for cand in ("/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"):
            if Path(cand).is_file():
                nvcc = cand
                break
    if not nvcc:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    src = _CORE_DEVICE_CODE + "\n" + _CUDA_WRAPPER
    digest = hashlib.sha256(f"{major}{minor}:{src}".encode()).hexdigest()[:16]
    out_path = Path(tempfile.gettempdir()) / f"monotcp_accel_cuda_{digest}.so"
    if out_path.is_file():
        try:
            _CUDA_LIB = _configure_cuda_lib(ctypes.CDLL(str(out_path)))
            return _CUDA_LIB
        except OSError:
            pass
    cu_path = out_path.with_suffix(".cu")
    tmp_out = out_path.with_name(f"{out_path.stem}.{os.getpid()}.so")
    cu_path.write_text(src, encoding="utf-8")
    arch_opts = (
        [f"-arch=sm_{major}{minor}"],
        ["-arch=native"],
        [],
    )
    for arch in arch_opts:
        cmd = [
            nvcc,
            "-O3",
            *arch,
            "-shared",
            "-Xcompiler",
            "-fPIC",
            str(cu_path),
            "-o",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True)
        if proc.returncode == 0 and tmp_out.is_file():
            try:
                tmp_out.replace(out_path)
                _CUDA_LIB = _configure_cuda_lib(ctypes.CDLL(str(out_path)))
                return _CUDA_LIB
            except OSError:
                pass
        tmp_out.unlink(missing_ok=True)
    return None


def compile_lgbm_ensemble(boosters):
    """Flatten a list of lightgbm.Booster objects into contiguous tree arrays.

    Returns None if any booster uses unsupported features (e.g., categoricals,
    non-'<=' splits, missing_type != 'None', or average_output=True), ensuring
    exact fallback to LightGBM's native predict().
    """
    booster_tree_offsets = [0]
    tree_node_offsets = []
    feat = []
    left = []
    right = []
    default_left = []
    val = []

    for booster in boosters:
        dump = booster.dump_model()
        if dump.get("average_output", False):
            return None
        for tree_info in dump["tree_info"]:
            tree_node_offsets.append(len(feat))

            def visit(node):
                idx = len(feat)
                feat.append(-1)
                left.append(-1)
                right.append(-1)
                default_left.append(1)
                val.append(0.0)
                if "split_index" in node:
                    if (
                        node.get("decision_type") != "<="
                        or node.get("missing_type", "None") != "None"
                    ):
                        return False
                    feat[idx] = int(node["split_feature"])
                    default_left[idx] = 1 if node.get("default_left", True) else 0
                    val[idx] = float(node["threshold"])
                    left_idx = len(feat)
                    if not visit(node["left_child"]):
                        return False
                    right_idx = len(feat)
                    if not visit(node["right_child"]):
                        return False
                    left[idx] = left_idx
                    right[idx] = right_idx
                else:
                    val[idx] = float(node["leaf_value"])
                return True

            if not visit(tree_info["tree_structure"]):
                return None
        booster_tree_offsets.append(len(tree_node_offsets))
    tree_node_offsets.append(len(feat))
    return {
        "n_boosters": len(boosters),
        "booster_tree_offsets": np.asarray(booster_tree_offsets, dtype=np.int32),
        "tree_node_offsets": np.asarray(tree_node_offsets, dtype=np.int32),
        "feat": np.asarray(feat, dtype=np.int32),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "default_left": np.asarray(default_left, dtype=np.uint8),
        "val": np.asarray(val, dtype=np.float64),
    }


def predict_lgbm_fast(x_tensor, compiled, device_cache):
    """Evaluate compiled LightGBM ensemble on GPU (CUDA) or CPU (OpenMP C).

    Returns a torch.Tensor of shape (N, n_boosters) on x_tensor.device, or None
    if no native accelerator is available.
    """
    n_rows, n_features = x_tensor.shape
    n_boosters = compiled["n_boosters"]
    if x_tensor.device.type == "cuda":
        cuda_lib = load_cuda_accel(x_tensor.device)
        if cuda_lib is not None:
            dev_key = str(x_tensor.device)
            gpu_arrays = device_cache.get(dev_key)
            if gpu_arrays is None:
                gpu_arrays = {
                    k: torch.as_tensor(v, device=x_tensor.device).contiguous()
                    for k, v in compiled.items()
                    if k != "n_boosters"
                }
                device_cache[dev_key] = gpu_arrays
            x_f32 = x_tensor.to(dtype=torch.float32).contiguous()
            out = torch.empty(
                (n_rows, n_boosters), dtype=torch.float32, device=x_tensor.device
            )
            stream_ptr = torch.cuda.current_stream(x_tensor.device).cuda_stream
            rc = cuda_lib.lgbm_predict_cuda(
                x_f32.data_ptr(),
                int(n_rows),
                int(n_features),
                int(n_boosters),
                gpu_arrays["booster_tree_offsets"].data_ptr(),
                gpu_arrays["tree_node_offsets"].data_ptr(),
                gpu_arrays["feat"].data_ptr(),
                gpu_arrays["left"].data_ptr(),
                gpu_arrays["right"].data_ptr(),
                gpu_arrays["default_left"].data_ptr(),
                gpu_arrays["val"].data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
            if rc == 0:
                return out.to(dtype=x_tensor.dtype)

    cpu_lib = load_cpu_accel()
    if cpu_lib is None:
        return None
    x_np = np.ascontiguousarray(x_tensor.detach().cpu().numpy(), dtype=np.float32)
    out_np = np.empty((n_rows, n_boosters), dtype=np.float32)
    cpu_lib.lgbm_predict_cpu(
        x_np.ctypes.data,
        int(n_rows),
        int(n_features),
        int(n_boosters),
        compiled["booster_tree_offsets"].ctypes.data,
        compiled["tree_node_offsets"].ctypes.data,
        compiled["feat"].ctypes.data,
        compiled["left"].ctypes.data,
        compiled["right"].ctypes.data,
        compiled["default_left"].ctypes.data,
        compiled["val"].ctypes.data,
        out_np.ctypes.data,
    )
    return torch.as_tensor(out_np, dtype=x_tensor.dtype, device=x_tensor.device)


def project_eval_fast(
    raw_q_tensor,
    sizes_tensor,
    floors_tensor,
    actions_tensor,
    labels_tensor,
    metric_levels,
    space,
    levels_cache=None,
):
    """Exact batch ladder projection + CRPS/pinball + ladder_structure counts.

    Returns (scores_np (N, 4) float64, counts_np (N, 6) int32) or None if
    unsupported dimensions or no native compiler is available.
    """
    n_rows, M, K = raw_q_tensor.shape
    L = len(metric_levels)
    if M > 10 or K > 12 or L > 72:
        return None
    space_mode = 0 if space == "quantile" else 1
    if n_rows == 0:
        return np.empty((0, 4), dtype=np.float64), np.empty((0, 6), dtype=np.int32)

    if raw_q_tensor.device.type == "cuda":
        cuda_lib = load_cuda_accel(raw_q_tensor.device)
        if cuda_lib is not None:
            dev = raw_q_tensor.device
            if levels_cache is not None and str(dev) in levels_cache:
                ml_gpu = levels_cache[str(dev)]
            else:
                ml_gpu = torch.as_tensor(
                    metric_levels, dtype=torch.float64, device=dev
                ).contiguous()
                if levels_cache is not None:
                    levels_cache[str(dev)] = ml_gpu
            rq = raw_q_tensor.to(dtype=torch.float32).contiguous()
            sz = sizes_tensor.to(dtype=torch.float64).contiguous()
            fl = floors_tensor.to(dtype=torch.float64).contiguous()
            ac = actions_tensor.to(dtype=torch.int32).contiguous()
            lb = labels_tensor.to(dtype=torch.float64).contiguous()
            out_scores = torch.empty((n_rows, 4), dtype=torch.float64, device=dev)
            out_counts = torch.empty((n_rows, 6), dtype=torch.int32, device=dev)
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            rc = cuda_lib.project_eval_cuda(
                rq.data_ptr(),
                sz.data_ptr(),
                fl.data_ptr(),
                ac.data_ptr(),
                lb.data_ptr(),
                int(n_rows),
                int(M),
                int(K),
                ml_gpu.data_ptr(),
                int(L),
                int(space_mode),
                out_scores.data_ptr(),
                out_counts.data_ptr(),
                stream_ptr,
            )
            if rc == 0:
                return out_scores.cpu().numpy(), out_counts.cpu().numpy()

    cpu_lib = load_cpu_accel()
    if cpu_lib is None:
        return None
    rq_np = np.ascontiguousarray(raw_q_tensor.detach().cpu().numpy(), dtype=np.float32)
    sz_np = np.ascontiguousarray(sizes_tensor.detach().cpu().numpy(), dtype=np.float64)
    fl_np = np.ascontiguousarray(floors_tensor.detach().cpu().numpy(), dtype=np.float64)
    ac_np = np.ascontiguousarray(actions_tensor.detach().cpu().numpy(), dtype=np.int32)
    lb_np = np.ascontiguousarray(labels_tensor.detach().cpu().numpy(), dtype=np.float64)
    ml_np = np.ascontiguousarray(metric_levels, dtype=np.float64)
    out_scores_np = np.empty((n_rows, 4), dtype=np.float64)
    out_counts_np = np.empty((n_rows, 6), dtype=np.int32)
    cpu_lib.project_eval_cpu(
        rq_np.ctypes.data,
        sz_np.ctypes.data,
        fl_np.ctypes.data,
        ac_np.ctypes.data,
        lb_np.ctypes.data,
        int(n_rows),
        int(M),
        int(K),
        ml_np.ctypes.data,
        int(L),
        int(space_mode),
        out_scores_np.ctypes.data,
        out_counts_np.ctypes.data,
    )
    return out_scores_np, out_counts_np
