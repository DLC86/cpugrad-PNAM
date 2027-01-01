// SPDX-FileCopyrightText: 2027 DLC86 contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cpugrad::pnam {
// Generic gradient norm tracking and exponential averaging. No model-specific
// dependencies; state is owned by the caller and can be checkpointed.
inline double ema_decay(size_t stepsPerEpoch) {
    return 1. - 1. / std::clamp(.25 * double(stepsPerEpoch), 50., 2000.);
}
inline void ema_update(float* shadow, const float* live, size_t count,
                       double decay, size_t updates) {
    const float rate = float(1. - std::min(decay, (2.+updates)/(11.+updates)));
    for (size_t j=0;j<count;++j) shadow[j] += rate*(live[j]-shadow[j]);
}
inline bool adaptive_clip(const std::vector<float*>& gradients,
                          const std::vector<size_t>& sizes,
                          const std::vector<size_t>& groups,
                          double* typical, size_t* seen, double fixed, bool useFixed) {
    std::array<double,2> norm{};
    std::array<bool,2> active{};
    for(size_t i=0;i<sizes.size();++i) {
        const auto group=groups[i];
        active[group]=true;
        for(size_t j=0;j<sizes[i];++j) {
            double g=gradients[i][j];
            norm[group]+=g*g;
        }
    }
    for(double n:norm) if(!std::isfinite(n))return false;
    std::array<float,2> scale{1.f,1.f};
    for(size_t group=0;group<2;++group) if(active[group]){
        const double n=std::sqrt(norm[group]);
        double cap=useFixed?fixed:n;
        if(seen[group]>=50)cap=std::min(cap,3.*typical[group]);
        scale[group]=float(n>0.?std::min(1.,cap/n):1.);
        if(n>0.){
            const double observed=std::max(std::min(n,cap),1e-30);
            const double observation=std::log(observed);
            typical[group]=seen[group]?std::exp(.98*std::log(typical[group])+.02*observation):observed;
            ++seen[group];
        }
    }
    for(size_t i=0;i<sizes.size();++i) if(scale[groups[i]]<1.f)
        for(size_t j=0;j<sizes[i];++j)gradients[i][j]*=scale[groups[i]];
    return true;
}
}
