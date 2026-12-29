// SPDX-FileCopyrightText: 2026 DLC86 and NAM contributors
// SPDX-License-Identifier: MIT
#pragma once

// A2 topology from the MIT ParaNAM model definition (nam/models/parametric/_hyper_a2.py,
// revision f1fc317e); the graph below is implemented using cpugrad's MIT graph API.
#include <array>
#include <cstddef>
#include <functional>
#include "GraphModel.h"

namespace cpugrad::pnam {
inline constexpr std::array<int, 23> A2Kernels = {
    6,6,6,6,6,6,6, 6,6,6,6,6,6,6, 15,15, 6,6,6,6,6,6,6
};
inline constexpr std::array<int, 23> A2Dilation = {
    1,3,7,17,41,101,239, 1,3,7,17,41,101,239, 1,13, 1,3,7,17,41,101,239
};

namespace detail {
template<class Backend, int Width, std::size_t Index,
         bool End = (Index == A2Kernels.size())>
struct A2Stages;
template<class Backend, int Width, std::size_t Index>
struct A2Stages<Backend, Width, Index, false> {
    GraphModuleT<typename Backend::template Conv1D<Width, Width,
        A2Kernels[Index], true, A2Dilation[Index]>> temporal;
    GraphModuleT<typename Backend::template Dense<1, Width, false>> control;
    GraphModuleT<typename Backend::template Activation<Width>> nonlinearity;
    GraphModuleT<typename Backend::template Dense<Width, Width, true>> residual;
    A2Stages<Backend, Width, Index + 1> following;

    explicit A2Stages(ActivationType type) : nonlinearity(type), following(type) {}
    template<class Visitor>
    void ForEach(Visitor& visitor) {
        visitor(*this);
        following.ForEach(visitor);
    }
};
template<class Backend, int Width, std::size_t Index>
struct A2Stages<Backend, Width, Index, true> {
    explicit A2Stages(ActivationType) {}
    template<class Visitor> void ForEach(Visitor&) {}
};
}

template<int Width, class Backend>
class A2Model final : public GraphModelT<Backend, 1, 1> {
public:
    explicit A2Model(ActivationType type) : stages(type) {
        this->AddModules(inputProjection);
        auto registerStage = [this](auto& stage) {
            // Serialized NAM weight order: temporal, conditioning, residual.
            this->AddModules(stage.temporal);
            this->AddModules(stage.control);
            this->AddModules(stage.residual);
        };
        stages.ForEach(registerStage);
        this->AddModules(outputProjection);
    }
    void SetHeadScale(float scale) { scale_ = scale; }

protected:
    ValueT<Backend, 1> Build(const ValueT<Backend, 1>& signal) override {
        auto state = inputProjection(signal);
        SumT<Backend, Width> accumulated;
        auto evaluate = [&](auto& stage) {
            auto conditioned = stage.temporal(state) + stage.control(signal);
            auto response = stage.nonlinearity(conditioned);
            accumulated += response;
            state = state + stage.residual(response);
        };
        stages.ForEach(evaluate);
        ValueT<Backend, Width> head = accumulated;
        head.GetNode()->FullPrecision = true;
        return outputProjection(head) * std::cref(scale_);
    }

private:
    GraphModuleT<typename Backend::template Dense<1, Width, false>> inputProjection;
    detail::A2Stages<Backend, Width, 0> stages;
    GraphModuleT<typename Backend::template AutoConv1D<Width, 1, 16, true>> outputProjection;
    float scale_ = 0.01f;
};
}
