// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: MIT
#pragma once

#include "PnamChecks.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cpugrad::pnam {

// Fixed-order Adam/AdamW: compile with FP contraction disabled for reference parity.
inline double grad_norm_sq(const float* g, size_t n, size_t* nonfinite_count) {
    double total = 0;
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        bad += !std::isfinite(g[i]);
        total += double(g[i]) * g[i];
    }
    if (nonfinite_count) *nonfinite_count = bad;
    return total;
}

inline double clip_scale(double norm_sq, double clip_val) {
    if (!(clip_val > 0) || !std::isfinite(norm_sq)) return 1.0;
    return std::min(1.0, clip_val / (std::sqrt(norm_sq) + 1e-6));
}

inline void adam_update(float* w, const float* g, float* m, float* v, size_t n,
                             double scale, int wide, int mode, float decay, float shrink,
                             float step_size, float bias2) {
    for (size_t i = 0; i < n; i++) {
        float wi = w[i];
        if (mode == 2) wi = wi * shrink;
        float mi = m[i] * 0.9f, vi = v[i] * 0.999f;
        if (wide) {
            double gi = double(g[i]) * scale;
            if (mode == 1) gi = gi + double(decay * wi);
            mi = float(double(mi) + 0.1 * gi);
            vi = float(double(vi) + (0.001 * gi) * gi);
        } else {
            float gi = g[i] * float(scale);
            if (mode == 1) gi = gi + decay * wi;
            mi = mi + 0.1f * gi;
            vi = vi + (0.001f * gi) * gi;
        }
        m[i] = mi;
        v[i] = vi;
        w[i] = wi - (step_size * mi) / (std::sqrt(vi / bias2) + 1e-8f);
    }
}

inline bool adam_grouped(float* const* weights, const float* const* grads,
    float* const* moments, float* const* variances, const size_t* sizes,
    const double* rates, size_t groups, size_t step, double decay,
    double clip, int use_clip, int wide_when_clipped, int adamw, int validate) {
    require_argument(weights && grads && moments && variances && sizes && rates && groups && step &&
            std::isfinite(decay) && (!use_clip || std::isfinite(clip)), "invalid grouped Adam arguments");
    double norm = 0.;
    size_t bad = 0;
    for (size_t i = 0; i < groups; ++i) {
        require_argument(weights[i] && grads[i] && moments[i] && variances[i] && sizes[i] && std::isfinite(rates[i]),
                "invalid grouped Adam operand");
        if (use_clip || validate) {
            size_t groupBad = 0;
            norm += grad_norm_sq(grads[i],sizes[i],&groupBad);
            bad += groupBad;
        }
    }
    if (validate && bad) return false;
    // Match the existing host update: clipping is applied before
    // coupled weight decay, while AdamW shrinks weights independently.
    const double scale = use_clip ? std::min(1.,clip/(std::sqrt(norm)+1e-6)) : 1.;
    const float bias2 = float(1.-std::pow(.999,double(step)));
    const double bias1 = 1.-std::pow(.9,double(step));
    const int mode = adamw ? 2 : decay != 0. ? 1 : 0;
    for (size_t i = 0; i < groups; ++i)
        adam_update(weights[i], grads[i], moments[i], variances[i], sizes[i],
            scale, wide_when_clipped && scale < 1., mode, float(decay),
            float(1.-rates[i]*decay), float(rates[i]/bias1), bias2);
    return true;
}

} // namespace cpugrad::pnam
