// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "GpuAdam.h"
#include "PnamChecks.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <vector>

namespace gpugrad {

class GpuAdamSession {
public:
    GpuAdamSession(gpugrad::GpuDevice& device, const std::vector<size_t>& counts,
                   const std::vector<float>& scales)
        : context(device, 1, parameterCapacity(counts), stateCapacity(counts)) {
        cpugrad::pnam::require_argument(!counts.empty() && counts.size() == scales.size(),
                "GPU Adam needs matching non-empty parameter blocks and scales");
        size_t offset = 0;
        for (size_t i = 0; i < counts.size(); ++i) {
            cpugrad::pnam::require_argument(counts[i] > 0 && counts[i] <= std::numeric_limits<uint32_t>::max(),
                    "GPU Adam parameter block has an invalid size");
            cpugrad::pnam::require_argument(std::isfinite(scales[i]) && scales[i] >= 0.f,
                    "GPU Adam parameter block has an invalid learning-rate scale");
            weights.push_back(context.AllocateParameters(counts[i]));
            gradients.push_back(context.AllocateParameters(counts[i]));
            context.AddWeightGradient(weights.back(), gradients.back(), scales[i]);
            offsets.push_back(offset);
            offset += counts[i];
        }
        adam = std::make_unique<gpugrad::GpuAdam>(context);
    }

    void update(const float* w, const float* g, const float* scales, size_t step,
                float learningRate, float gradientScale, float decay, float* updated, bool decoupled = true) {
        cpugrad::pnam::require_argument(updated, "GPU Adam update has no destination");
        start(w, g, scales, step, learningRate, gradientScale, decay, decoupled);
        finish(updated);
    }

    void start(const float* w, const float* g, const float* scales, size_t step,
               float learningRate, float gradientScale, float decay, bool decoupled = true) {
        cpugrad::pnam::require_argument(!pending && w && g && scales && step > 0,
                "GPU Adam update has a missing argument");
        cpugrad::pnam::require_argument(std::isfinite(learningRate) && learningRate >= 0.f &&
                std::isfinite(gradientScale) && gradientScale >= 0.f &&
                std::isfinite(decay) && decay >= 0.f,
                "GPU Adam update has invalid settings");
        for (size_t i = 0; i < weights.size(); ++i) {
            const size_t n = weights[i].count;
            cpugrad::pnam::require_argument(std::isfinite(scales[i]) && scales[i] >= 0.f,
                    "GPU Adam update has an invalid learning-rate scale");
            std::copy_n(w + offsets[i], n, weights[i].host);
            std::copy_n(g + offsets[i], n, gradients[i].host);
        }
        context.ParametersChanged();
        context.Begin();
        adam->SetLearningRateScales(std::span<const float>(scales, weights.size()));
        adam->SetStep(step, learningRate, gradientScale, decay, .9f, .999f, 1e-8f, decoupled);
        adam->Record();
        context.RecordDownloadParameters();
        context.SubmitStart();
        pending = true;
    }

    void finish(float* updated) {
        cpugrad::pnam::require_argument(updated && pending, "GPU Adam needs a pending update and a destination");
        context.Finish();
        pending = false;
        for (size_t i = 0; i < weights.size(); ++i)
            std::copy_n(weights[i].host, weights[i].count, updated + offsets[i]);
    }

    void setState(const float* state) {
        cpugrad::pnam::require_argument(state && !pending, "GPU Adam state cannot be set while an update is pending");
        size_t offset = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            const size_t n = 2 * weights[i].count;
            adam->SetState(i, std::span<const float>(state + offset, n));
            offset += n;
        }
    }

    void getState(float* state) {
        cpugrad::pnam::require_argument(state && !pending, "GPU Adam state cannot be read while an update is pending");
        context.Begin();
        adam->RecordStateDownload();
        context.Submit();
        size_t offset = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto block = adam->ReadState(i);
            std::copy(block.begin(), block.end(), state + offset);
            offset += block.size();
        }
    }

private:
    static size_t parameterCapacity(const std::vector<size_t>& counts) {
        size_t total = 0;
        for (size_t n : counts) total += 2 * n;
        // GpuTrainingContext aligns every parameter block; leave ample room
        // for device-specific uniform-buffer alignment without changing data.
        return total + 512 * counts.size() + 16;
    }
    static size_t stateCapacity(const std::vector<size_t>& counts) {
        size_t total = 48;  // GpuAdam settings and alignment slack
        for (size_t n : counts) total += (2 * n + 15) & ~size_t(15);
        return total;
    }

    gpugrad::GpuTrainingContext context;
    std::vector<gpugrad::GpuParameters> weights, gradients;
    std::vector<size_t> offsets;
    std::unique_ptr<gpugrad::GpuAdam> adam;
    bool pending = false;
};

} // namespace gpugrad
