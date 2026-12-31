// SPDX-License-Identifier: MIT
// ParaNAM HyperA2 and FiLM on the gpugrad training context.
#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <span>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "GpuContext.h"
#include "GpuAdam.h"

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
          netCount(parameterCount(widths, slope)),
          context(device, 1, parameterCapacity(count, netCount), arenaCapacity(count, widths, slope)),
          layerOffsets(makeLayerOffsets(widths, slope)) {
        require(count > 0 && widths.size() >= 2 && widths.size() <= 9,
                "GPU conditioner needs a non-empty A2 vector and 1-8 layers");
        require(std::isfinite(slope) && (slope >= 0.f || (slope >= -14.f && std::floor(slope) == slope)),
                "GPU conditioner has an invalid activation code");
        base = context.AllocateParameters(size_t(count));
        dBase = context.AllocateParameters(size_t(count));
        net = context.AllocateParameters(netCount);
        dNet = context.AllocateParameters(netCount);

        auto& arena = context.GetBufferArena();
        for (size_t i = 0; i < widths.size(); ++i)
            h.push_back(arena.Allocate(size_t(widths[i])));
        gh.assign(widths.size(), 0);
        derivatives.assign(widths.size(), 0);
        for (size_t i = 1; i + 1 < widths.size(); ++i)
        {
            gh[i] = arena.Allocate(size_t(widths[i]));
            if (slope < 0.f) derivatives[i] = arena.Allocate(size_t(widths[i]) * (learnedCount(slope) ? 3 : 1));
        }
        controls = h.front();
        anchored = arena.Allocate(size_t(widths.back()));
        gradDelta = arena.Allocate(size_t(widths.back()));
        gradCoefficients = arena.Allocate(size_t(widths.back()));
        outputWeights = arena.Allocate(size_t(count));
        gradWeights = arena.Allocate(size_t(count));
        scratchGradient = arena.Allocate(size_t(count));
        normOffset = arena.Allocate(2);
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

    void EnableResident(const float* baseValues, const float* netValues,
                        const float* baseMoments, const float* netMoments) {
        require(!residentAdam && baseMoments && netMoments, "Invalid resident conditioner initialization");
        setParameters(baseValues, netValues);
        context.AddWeightGradient(base, dBase);
        context.AddWeightGradient(net, dNet);
        residentAdam = std::make_unique<GpuAdam>(context);
        residentAdam->SetState(0, std::span<const float>(baseMoments, 2 * size_t(count)));
        residentAdam->SetState(1, std::span<const float>(netMoments, 2 * netCount));
        context.Begin();
        context.Submit();
    }

    GpuTrainingContext& GetContext() { return context; }
    uint32_t GetWeightOffset() const { return outputWeights; }
    uint32_t GetGradientOffset() const { return gradWeights; }
    uint32_t GetScratchGradientOffset() const { return scratchGradient; }
    size_t GetWeightCount() const { return size_t(count); }
    size_t GetNetCount() const { return netCount; }

    void ForwardResident(const float* input) {
        require(residentAdam && input, "Resident conditioner is not initialized");
        context.SelectRecording(2);
        context.Begin();
        context.RecordUpload(controls, input, size_t(widths.front()));
        recordMlpForward();
        if (!film)
            dispatch(1, push(h.back(), anchorOffset, 0, anchored, 0, widths.back(), 0),
                     NumGroups(size_t(widths.back())), 1);
        dispatch(2, push(h.back(), base.offset, anchored, outputWeights, forwardTable,
                         uint32_t(count), 0), NumGroups(size_t(count)), 1);
        context.Submit();
        forwarded = true;
    }

    // The acoustic gradient has been copied to gradWeights on the GPU.
    double BackwardResident() {
        require(residentAdam && forwarded, "Resident backward requires a matching forward");
        context.SelectRecording(3);
        context.Begin();
        if (film) {
            dispatch(10, push(gradWeights, base.offset, h.back(), dBase.offset,
                              forwardTable, uint32_t(count), 0), NumGroups(size_t(count)), 1);
            dispatch(9, push(gradWeights, base.offset, 0, gradCoefficients,
                             forwardTable, uint32_t(count), 0), 1, uint32_t(widths.back()));
            recordMlpBackward(gradCoefficients);
        } else {
            // The base gradient is the acoustic gradient.
            context.RecordCopyFrom(context, gradWeights, dBase.offset, size_t(count));
            dispatch(3, push(gradWeights, 0, anchored, gradDelta, backwardTable,
                             uint32_t(widths.back()), 0), NumGroups(size_t(widths.back())), 1);
            recordMlpBackward(gradDelta);
        }
        struct { uint32_t base, baseCount, net, netCount, result; } push{
            dBase.offset, uint32_t(count), dNet.offset, uint32_t(netCount), normOffset };
        context.Dispatch("parametric_norm", {}, push, 1, 1);
        context.RecordDownload(normOffset, 2);
        context.Submit();
        std::array<float, 2> norm{};
        context.GetHostWords(normOffset, norm.data(), norm.size());
        preparedResident = true;
        return double(norm[0]) * double(norm[0]) * double(norm[1]);
    }

    void UpdateResident(size_t step, float learningRate, float netRate, float decay, float gradientScale = 1.f, bool decoupled = true) {
        require(residentAdam && preparedResident && step, "Resident update requires gradients");
        require(std::isfinite(netRate) && netRate >= 0.f && std::isfinite(learningRate) &&
                learningRate >= 0.f && std::isfinite(gradientScale) && gradientScale >= 0.f,
                "Resident update has an invalid learning rate or scale");
        context.SelectRecording(6);
        context.Begin();
        const float maximum = std::max(learningRate, netRate);
        const std::array<float, 2> scales{ maximum > 0 ? learningRate / maximum : 1.f,
                                          maximum > 0 ? netRate / maximum : 1.f };
        residentAdam->SetLearningRateScales(scales);
        residentAdam->SetStep(step, maximum, gradientScale, decay, .9f, .999f, 1e-8f, decoupled);
        residentAdam->Record();
        context.Submit();
        forwarded = false;
        preparedResident = false;
    }

    void SynchronizeResident(float* baseValues, float* netValues,
                             float* baseMoments, float* netMoments) {
        require(residentAdam && baseValues && netValues && baseMoments && netMoments,
                "Invalid resident synchronization");
        context.SelectRecording(4);
        context.Begin();
        context.RecordDownloadParameters();
        residentAdam->RecordStateDownload();
        context.Submit();
        std::copy_n(base.host, size_t(count), baseValues);
        std::copy_n(net.host, netCount, netValues);
        auto first = residentAdam->ReadState(0), second = residentAdam->ReadState(1);
        std::copy(first.begin(), first.end(), baseMoments);
        std::copy(second.begin(), second.end(), netMoments);
    }

private:
    static void require(bool valid, const char* message) {
        if (!valid) throw std::invalid_argument(message);
    }

    struct Push { uint32_t a, b, c, d, e, n, k; float slope; };

    static int learnedCount(float code) {
        switch (int(code)) {
        case -9: case -10: case -11: return 1;
        case -12: return 2;
        case -13: return 3;
        case -14: return 5;
        default: return 0;
        }
    }
    static size_t parameterCount(const std::vector<int>& widths, float slope) {
        require(widths.size() >= 2 && widths.size() <= 9,
                "GPU conditioner needs 1-8 layers");
        size_t result = 0;
        for (int width : widths)
            require(width > 0 && width <= 65535, "GPU conditioner layer width is invalid");
        for (size_t i = 0; i + 1 < widths.size(); ++i)
            result += size_t(widths[i + 1]) * size_t(widths[i]) + size_t(widths[i + 1]) + (i+2<widths.size()?learnedCount(slope):0);
        return result;
    }
    static size_t parameterCapacity(int count, size_t net) {
        require(count > 0, "GPU conditioner parameter count must be positive");
        return 2 * (size_t(count) + net) + 1024;
    }
    static size_t arenaCapacity(int count, const std::vector<int>& widths, float slope) {
        require(count > 0 && !widths.empty(), "GPU conditioner arena has invalid dimensions");
        size_t total = 16384 + size_t(count) * 14 + size_t(widths.back()) * 12 + 2 * parameterCount(widths, slope);
        for (int width : widths) total += size_t(width) * (learnedCount(slope)?6:4);
        return total;
    }
    static std::vector<size_t> makeLayerOffsets(const std::vector<int>& widths, float slope) {
        std::vector<size_t> result(widths.size() - 1);
        for (size_t i = 1; i < widths.size() - 1; ++i)
            result[i] = result[i - 1] + size_t(widths[i]) * widths[i - 1] + widths[i] + learnedCount(slope);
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
                             l + 1 < layers ? (slope < 0.f ? derivatives[l+1] + 1u : 1u) : 0u,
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
            if (l > 0) {
                const auto n = uint32_t(widths[l]);
                const auto nc = uint32_t(learnedCount(slope));
                const auto raw = nc ? derivatives[l]+2*n : 0u;
                dispatch(5, push(gradient, weightAt, slope < 0.f ? derivatives[l] : h[l], gh[l], raw,
                                 uint32_t(widths[l + 1]), n, slope), 1, n);
                if (nc)
                    dispatch(11, push(raw, weightAt-nc, derivatives[l]+n, gradientAt-nc, 0,
                                     n, nc, slope), gpugrad::NumGroups(nc), 1);
            }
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
    std::vector<uint32_t> h, gh, derivatives;
    uint32_t controls = 0, anchored = 0, gradDelta = 0, gradCoefficients = 0;
    uint32_t scratchGradient = 0, normOffset = 0;
    bool preparedResident = false;
    uint32_t outputWeights = 0, gradWeights = 0, forwardTable = 0, backwardTable = 0;
    uint32_t anchorOffset = 0;
    bool forwarded = false;
    std::unique_ptr<GpuAdam> residentAdam;
};

}  // namespace gpugrad
