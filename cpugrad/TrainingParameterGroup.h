// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "PnamChecks.h"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace cpugrad::pnam {

struct TrainingParameterGroup {
    std::vector<float*> params, moments, variances;
    std::vector<size_t> sizes;
    std::vector<float> packed, gradient;
    const float* direct = nullptr;
    std::vector<const float*> gradPtrs;
    bool bound = false;
    void bind(float* const* p, float* const* m, float* const* v,
              const size_t* n, size_t count, size_t expected) {
        require_argument(p && m && v && n && count && count <= 1024, "invalid native parametric group");
        size_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            require_argument(p[i] && m[i] && v[i] && n[i] && n[i] <= expected-total,
                    "native parametric group shape");
            total += n[i];
        }
        require_argument(total == expected, "native parametric parameter count mismatch");
        params.assign(p, p+count); moments.assign(m, m+count); variances.assign(v, v+count);
        sizes.assign(n, n+count);
        direct = nullptr;
        packed.resize(total); gradient.resize(total); gradPtrs.resize(count);
        size_t pos = 0;
        for (size_t i = 0; i < count; ++i) {
            gradPtrs[i] = gradient.data()+pos; pos += sizes[i];
        }
        bound = true;
    }
    void useContiguous(const float* data, size_t count) {
        require_argument(bound && data && count == gradient.size(), "native contiguous parameter count");
        size_t pos = 0;
        for (size_t i = 0; i < sizes.size(); ++i) {
            require_argument(params[i] == data+pos, "native contiguous parameter layout");
            pos += sizes[i];
        }
        direct = data;
    }
    const float* data() const { return direct ? direct : packed.data(); }
    void gather() {
        if (!direct) {
            size_t pos = 0;
            for (size_t i = 0; i < sizes.size(); ++i) {
                std::copy_n(params[i], sizes[i], packed.data()+pos); pos += sizes[i];
            }
        }
        std::fill(gradient.begin(), gradient.end(), 0.f);
    }
};

} // namespace cpugrad::pnam
