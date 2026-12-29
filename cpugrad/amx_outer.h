// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
namespace paranam_amx {
bool accumulate(const float* rows, const float* columns, float* output,
                size_t frames, int nr, int nc) noexcept;
}
