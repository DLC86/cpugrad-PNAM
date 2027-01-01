// SPDX-FileCopyrightText: 2027 DLC86 contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <vector>

namespace cpugrad::pnam {
// Accumulate independently normalized microbatch gradients before clipping/Adam.
class GradientAccumulator {
    std::vector<std::vector<float>> values;
public:
    explicit GradientAccumulator(const std::vector<size_t>& sizes) {
        for (auto size : sizes) values.emplace_back(size, 0.f);
    }
    void add(const std::vector<const float*>& gradients, float weight) {
        for (size_t i=0;i<values.size();++i)
            for (size_t j=0;j<values[i].size();++j)
                values[i][j] += weight*gradients[i][j];
    }
    std::vector<float*> mutable_pointers() {
        std::vector<float*> result;
        for (auto& value:values) result.push_back(value.data());
        return result;
    }
    std::vector<const float*> pointers() const {
        std::vector<const float*> result;
        for (const auto& value:values) result.push_back(value.data());
        return result;
    }
};
}
