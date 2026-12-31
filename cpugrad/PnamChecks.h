// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace cpugrad::pnam {

inline void require_argument(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
inline size_t count_nonfinite(const float* v, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += !std::isfinite(v[i]);
    return bad;
}

} // namespace cpugrad::pnam
