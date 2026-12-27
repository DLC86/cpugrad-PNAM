// SPDX-License-Identifier: GPL-3.0-only
// ParaNAM HyperA2 and FiLM on the gpugrad training context.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "GpuContext.h"

namespace gpugrad {

class GpuConditioner {
public:
    template <typename HyperTarget>
    GpuConditioner(gpugrad::GpuDevice& device, bool film, int count,
                          const std::vector<int>& widths, float slope,
                          const float* anchor, const HyperTarget* targets,
                          int numTargets, const int* gammaIndex, const int* gammaSlot,
                          int numGamma, const int* betaIndex, const int* betaSlot,
                          int numBeta)
        : film(film), count(count), widths(widths), slope(slope),
          netCount(parameterCount(widths)),
          context(device, 1, parameterCapacity(count, netCount), arenaCapacity(count, widths)),
          layerOffsets(makeLayerOffsets(widths)) {
        require(count > 0 && widths.size() >= 2 && widths.size() <= 9,
                "GPU conditioner needs a non-empty A2 vector and 1-8 layers");
        require(std::isfinite(slope) && slope >= 0.f,
                "GPU conditioner has an invalid activation slope");
        base = context.AllocateParameters(size_t(count));
        if (film) dBase = context.AllocateParameters(size_t(count));
        net = context.AllocateParameters(netCount);
        dNet = context.AllocateParameters(netCount);

        auto& arena = context.GetBufferArena();
        for (size_t i = 0; i < widths.size(); ++i)
            h.push_back(arena.Allocate(size_t(widths[i])));
        gh.assign(widths.size(), 0);
        for (size_t i = 1; i + 1 < widths.size(); ++i)
            gh[i] = arena.Allocate(size_t(widths[i]));
        controls = h.front();
        anchored = arena.Allocate(size_t(widths.back()));
        gradDelta = arena.Allocate(size_t(widths.back()));
        gradCoefficients = arena.Allocate(size_t(widths.back()));
        outputWeights = arena.Allocate(size_t(count));
        gradWeights = arena.Allocate(size_t(count));
        forwardTable = arena.Allocate(size_t(count) * 4);
        if (!film) backwardTable = arena.Allocate(size_t(widths.back()) * 5);

        std::vector<uint32_t> fwd(size_t(count) * 4, 0xffffffffu);
        if (film) {
            require(numGamma >= 0 && numBeta >= 0 &&
                    (numGamma == 0 || (gammaIndex && gammaSlot)) &&
                    (numBeta == 0 || (betaIndex && betaSlot)),
                    "GPU FiLM modulation table is missing");
            for (int i = 0; i < numGamma; ++i) {
                require(gammaIndex[i] >= 0 && gammaIndex[i] < count &&
                        gammaSlot[i] >= 0 && gammaSlot[i] < widths.back(),
                        "GPU FiLM gamma index is outside its table");
                fwd[4 * size_t(gammaIndex[i])] = uint32_t(gammaSlot[i]);
            }
            for (int i = 0; i < numBeta; ++i) {
                require(betaIndex[i] >= 0 && betaIndex[i] < count &&
                        betaSlot[i] >= 0 && betaSlot[i] < widths.back(),
                        "GPU FiLM beta index is outside its table");
                fwd[4 * size_t(betaIndex[i]) + 1] = uint32_t(betaSlot[i]);
            }
        } else {
            require(anchor && numTargets > 0 && targets,
                    "GPU HyperA2 needs an anchor and delta targets");
            require(size_t(widths.back()) == anchorCount(targets, numTargets),
                    "GPU HyperA2 targets do not cover the conditioner output");
            std::vector<uint32_t> bwd(size_t(widths.back()) * 5, 0xffffffffu);
            size_t pos = 0;
            for (int t = 0; t < numTargets; ++t) {
                const auto& target = targets[t];
                require((target.mode == 0 || target.mode == 1) && target.offset >= 0 &&
                        target.count > 0 && size_t(target.offset) + target.count <= size_t(count),
                        "GPU HyperA2 target is outside the A2 weight vector");
                if (target.mode == 0) {
                    for (int j = 0; j < target.count; ++j) {
                        const size_t weight = size_t(target.offset + j);
                        fwd[4 * weight] = uint32_t(pos + size_t(j));
                        fwd[4 * weight + 1] = 0xffffffffu;
                        fwd[4 * weight + 2] = 0;
                        fwd[4 * weight + 3] = 0;
                        const size_t out = pos + size_t(j);
                        bwd[5 * out] = uint32_t(weight);
                        bwd[5 * out + 1] = 1;
                        bwd[5 * out + 2] = 0xffffffffu;
                        bwd[5 * out + 3] = 0;
                        bwd[5 * out + 4] = 1;
                    }
                    pos += size_t(target.count);
                } else {
                    require(target.out > 0 && target.rank > 0 && target.rest > 0 &&
                            int64_t(target.out) * target.rest == target.count,
                            "GPU HyperA2 low-rank target shape is invalid");
                    const size_t uStart = pos;
                    const size_t vStart = pos + size_t(target.out) * target.rank;
                    for (int o = 0; o < target.out; ++o) {
                        for (int c = 0; c < target.rest; ++c) {
                            const size_t weight = size_t(target.offset) + size_t(o) * target.rest + c;
                            fwd[4 * weight] = uint32_t(uStart + size_t(o) * target.rank);
                            fwd[4 * weight + 1] = uint32_t(vStart + size_t(c));
                            fwd[4 * weight + 2] = uint32_t(target.rank);
                            fwd[4 * weight + 3] = uint32_t(target.rest);
                        }
                    }
                    for (int o = 0; o < target.out; ++o) {
                        for (int r = 0; r < target.rank; ++r) {
                            const size_t out = uStart + size_t(o) * target.rank + r;
                            bwd[5 * out] = uint32_t(size_t(target.offset) + size_t(o) * target.rest);
                            bwd[5 * out + 1] = 1;
                            bwd[5 * out + 2] = uint32_t(vStart + size_t(r) * target.rest);
                            bwd[5 * out + 3] = 1;
                            bwd[5 * out + 4] = uint32_t(target.rest);
                        }
                    }
                    for (int r = 0; r < target.rank; ++r) {
                        for (int c = 0; c < target.rest; ++c) {
                            const size_t out = vStart + size_t(r) * target.rest + c;
                            bwd[5 * out] = uint32_t(size_t(target.offset) + size_t(c));
                            bwd[5 * out + 1] = uint32_t(target.rest);
                            bwd[5 * out + 2] = uint32_t(uStart + size_t(r));
                            bwd[5 * out + 3] = uint32_t(target.rank);
                            bwd[5 * out + 4] = uint32_t(target.out);
                        }
                    }
                    pos += size_t(target.rank) * (target.out + target.rest);
                }
            }
            require(pos == size_t(widths.back()), "GPU HyperA2 target output count mismatch");
            context.UploadNow(backwardTable, bwd.data(), bwd.size());
            anchorOffset = arena.Allocate(size_t(widths.back()));
            context.UploadNow(anchorOffset, anchor, size_t(widths.back()));
        }
        context.UploadNow(forwardTable, fwd.data(), fwd.size());
    }

    void forward(const float* baseValues, const float* netValues,
                 const float* input, float* weights) {
        require(baseValues && netValues && input && weights,
                "GPU conditioner forward is missing an argument");
        setParameters(baseValues, netValues);
        context.SelectRecording(0);
        if (context.CanResubmit()) {
            context.SetHostWords(controls, input, size_t(widths.front()));
            context.Resubmit();
            context.GetHostWords(outputWeights, weights, size_t(count));
            forwarded = true;
            return;
        }
        context.Begin();
        context.RecordUpload(controls, input, size_t(widths.front()));
        recordMlpForward();
        if (!film) {
            dispatch(1, push(h.back(), anchorOffset, 0, anchored, 0, widths.back(), 0),
                     gpugrad::NumGroups(size_t(widths.back())), 1);
        }
        dispatch(2, push(h.back(), base.offset, anchored, outputWeights, forwardTable,
                         uint32_t(count), 0), gpugrad::NumGroups(size_t(count)), 1);
        context.RecordDownload(outputWeights, size_t(count));
        context.Submit();
        context.GetHostWords(outputWeights, weights, size_t(count));
        forwarded = true;
    }

    void backward(const float* gradWeightsIn, float* gradBaseOut, float* gradNetOut) {
        require(gradWeightsIn && gradBaseOut && gradNetOut,
                "GPU conditioner backward is missing an argument");
        require(forwarded, "GPU conditioner backward requires a matching forward");
        context.SelectRecording(1);
        if (context.CanResubmit()) {
            context.SetHostWords(gradWeights, gradWeightsIn, size_t(count));
            context.Resubmit();
        } else {
            context.Begin();
            context.RecordUpload(gradWeights, gradWeightsIn, size_t(count));
            if (film) {
                dispatch(10, push(gradWeights, base.offset, h.back(), dBase.offset,
                                  forwardTable, uint32_t(count), 0),
                         gpugrad::NumGroups(size_t(count)), 1);
                dispatch(9, push(gradWeights, base.offset, 0, gradCoefficients,
                                 forwardTable, uint32_t(count), 0), 1,
                         uint32_t(widths.back()));
                recordMlpBackward(gradCoefficients);
                context.RecordDownload(dBase.offset, size_t(count));
            } else {
                dispatch(3, push(gradWeights, 0, anchored, gradDelta, backwardTable,
                                 uint32_t(widths.back()), 0),
                         gpugrad::NumGroups(size_t(widths.back())), 1);
                recordMlpBackward(gradDelta);
            }
            context.RecordDownload(dNet.offset, netCount);
            context.Submit();
        }
        std::copy_n(film ? dBase.host : gradWeightsIn, size_t(count), gradBaseOut);
        std::copy_n(dNet.host, netCount, gradNetOut);
    }

private:
    static void require(bool valid, const char* message) {
        if (!valid) throw std::invalid_argument(message);
    }

    struct Push { uint32_t a, b, c, d, e, n, k; float slope; };

    static size_t parameterCount(const std::vector<int>& widths) {
        require(widths.size() >= 2 && widths.size() <= 9,
                "GPU conditioner needs 1-8 layers");
        size_t result = 0;
        for (int width : widths)
            require(width > 0 && width <= 65535, "GPU conditioner layer width is invalid");
        for (size_t i = 0; i + 1 < widths.size(); ++i)
            result += size_t(widths[i + 1]) * size_t(widths[i]) + size_t(widths[i + 1]);
        return result;
    }
    static size_t parameterCapacity(int count, size_t net) {
        require(count > 0, "GPU conditioner parameter count must be positive");
        return 2 * (size_t(count) + net) + 1024;
    }
    static size_t arenaCapacity(int count, const std::vector<int>& widths) {
        require(count > 0 && !widths.empty(), "GPU conditioner arena has invalid dimensions");
        size_t total = 8192 + size_t(count) * 12 + size_t(widths.back()) * 12;
        for (int width : widths) total += size_t(width) * 3;
        return total;
    }
    static std::vector<size_t> makeLayerOffsets(const std::vector<int>& widths) {
        std::vector<size_t> result(widths.size() - 1);
        for (size_t i = 1; i < widths.size() - 1; ++i)
            result[i] = result[i - 1] + size_t(widths[i]) * widths[i - 1] + widths[i];
        return result;
    }
    template <typename HyperTarget>
    static size_t anchorCount(const HyperTarget* targets, int numTargets) {
        require(targets && numTargets > 0, "GPU HyperA2 target table is missing");
        size_t result = 0;
        for (int i = 0; i < numTargets; ++i) {
            const auto& t = targets[i];
            require((t.mode == 0 && t.count > 0) ||
                    (t.mode == 1 && t.count > 0 && t.out > 0 && t.rank > 0 && t.rest > 0),
                    "GPU HyperA2 target dimensions are invalid");
            result += t.mode == 0 ? size_t(t.count)
                : size_t(t.rank) * (size_t(t.out) + size_t(t.rest));
        }
        return result;
    }
    static Push push(uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                     uint32_t e, uint32_t n, uint32_t k, float slope = 0.f) {
        return {a, b, c, d, e, n, k, slope};
    }
    void dispatch(uint32_t mode, const Push& pc, uint32_t x, uint32_t y) {
        context.Dispatch("hyper", {mode}, pc, x, y);
    }
    void setParameters(const float* baseValues, const float* netValues) {
        std::copy_n(baseValues, size_t(count), base.host);
        std::copy_n(netValues, netCount, net.host);
        context.ParametersChanged();
    }
    void recordMlpForward() {
        const size_t layers = widths.size() - 1;
        for (size_t l = 0; l < layers; ++l) {
            const uint32_t weightAt = net.offset + uint32_t(layerOffsets[l]);
            const uint32_t biasAt = weightAt + uint32_t(size_t(widths[l]) * widths[l + 1]);
            dispatch(0, push(weightAt, biasAt, h[l], h[l + 1],
                             l + 1 < layers ? 1u : 0u,
                             uint32_t(widths[l + 1]), uint32_t(widths[l]), slope),
                     gpugrad::NumGroups(size_t(widths[l + 1])), 1);
        }
    }
    void recordMlpBackward(uint32_t outputGradient) {
        const size_t layers = widths.size() - 1;
        for (size_t reverse = 0; reverse < layers; ++reverse) {
            const size_t l = layers - reverse - 1;
            const uint32_t weightAt = net.offset + uint32_t(layerOffsets[l]);
            const uint32_t gradient = (l + 1 == layers) ? outputGradient : gh[l + 1];
            const uint32_t gradientAt = dNet.offset + uint32_t(layerOffsets[l]);
            dispatch(4, push(gradient, 0, h[l], gradientAt, 0,
                             uint32_t(widths[l + 1]), uint32_t(widths[l])),
                     gpugrad::NumGroups(size_t(widths[l + 1]) * widths[l] + widths[l + 1]), 1);
            if (l > 0)
                dispatch(5, push(gradient, weightAt, h[l], gh[l], 0,
                                 uint32_t(widths[l + 1]), uint32_t(widths[l]), slope),
                         1, uint32_t(widths[l]));
        }
    }

    bool film;
    int count;
    std::vector<int> widths;
    float slope;
    size_t netCount;
    gpugrad::GpuTrainingContext context;
    std::vector<size_t> layerOffsets;
    gpugrad::GpuParameters base, dBase, net, dNet;
    std::vector<uint32_t> h, gh;
    uint32_t controls = 0, anchored = 0, gradDelta = 0, gradCoefficients = 0;
    uint32_t outputWeights = 0, gradWeights = 0, forwardTable = 0, backwardTable = 0;
    uint32_t anchorOffset = 0;
    bool forwarded = false;
};

}  // namespace gpugrad
