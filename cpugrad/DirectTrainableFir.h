// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstddef>

namespace cpugrad {
// Causal FIR with a fixed first tap of one. Tail weights follow time order.
// Forward intentionally accumulates in double so the former PNAM path
// retains its numerical behaviour.
inline void DirectFirForward(const float* raw, const float* tail, std::size_t taps,
                             std::size_t frames, float* output) {
    for (std::size_t frame = 0; frame < frames; ++frame) {
        double value = raw[frame + taps];
        for (std::size_t tap = 0; tap < taps; ++tap)
            value += double(tail[tap]) * raw[frame + taps - 1 - tap];
        output[frame] = float(value);
    }
}
// dRaw is overwritten, dTail accumulated (the caller sums windows).
inline void DirectFirBackward(const float* raw, const float* tail, std::size_t taps,
                              std::size_t frames, const float* error,
                              float* dRaw, float* dTail) {
    std::fill_n(dRaw, frames + taps, 0.f);
    for (std::size_t frame = 0; frame < frames; ++frame) {
        dRaw[frame + taps] += error[frame];
        for (std::size_t tap = 0; tap < taps; ++tap) {
            const auto offset = frame + taps - 1 - tap;
            dRaw[offset] += tail[tap] * error[frame];
            dTail[tap] += raw[offset] * error[frame];
        }
    }
}
}
