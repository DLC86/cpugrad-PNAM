// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: MIT
#pragma once

#include "PnamChecks.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cpugrad::pnam {

// Settings may be any struct exposing the fields used below, including this
// standalone type and compatible application-owned ABI structures.
struct WaveformLossSettings {
    int mode;
    double dual_raw_weight, dual_pre_emphasis, segment_esr_min_rms_db;
    double rms_level_weight, waveform_scale, dual_waveform_scale, rms_level_min_rms_dbfs;
};
inline constexpr int kLossCoefficientCount = 8;
enum LossMode { Loss_MSE=0, Loss_SEGMENT_ESR=1, Loss_DUAL_FILE_ESR=2, Loss_DUAL_FILE_ESR_LEVEL=3 };
// ---- Waveform/level output gradient for one window ------------------------
// Adds coeffs[6] * (waveform + level) gradient into dOut (frames), given
// pred/target. The MR-STFT term (coeffs[3]) is handled separately.
inline void waveform_gradient(const float* pred, const float* target, size_t frames,
                       const float* coeffs, float* dOut) {
    const double whole = coeffs[6];
    const float c0 = float(coeffs[0] * whole);
    const float c1 = float(coeffs[1] * whole);
    const float pre = coeffs[2];
    for (size_t i = 0; i < frames; i++) {
        const float e = pred[i] - target[i];
        float g = c0 * e;
        if (c1 != 0.f) {
            // h[i] = e[i] - pre*e[i-1]; dOut += c1 * (h[i] - pre*h[i+1])
            float h = e - (i ? pre * (pred[i - 1] - target[i - 1]) : 0.f);
            // Pre-emphasis has frames-1 samples: h[0] is not in the loss.
            float term = i ? h : 0.f;
            if (i + 1 < frames) {
                const float eNext = pred[i + 1] - target[i + 1];
                term -= pre * (eNext - pre * e);
            }
            g += c1 * term;
        }
        dOut[i] += g;
    }
    if (coeffs[4] != 0.f) {
        // RMS level: huber-clipped dB error, as fast_cpu_loss.waveform_gradient.
        double predPower = 0;
        for (size_t i = 0; i < frames; i++) predPower += double(pred[i]) * pred[i];
        predPower = predPower / double(frames) + 1e-14;
        const double targetPower = std::pow(10.0, double(coeffs[5]) / 10.0);
        const double errorDb = 10.0 * (std::log10(predPower) - std::log10(targetPower));
        const double huber = std::clamp(errorDb / 3.0, -1.0, 1.0);
        const double factor = double(coeffs[4]) * whole * huber / predPower;
        for (size_t i = 0; i < frames; i++) dOut[i] += float(factor * pred[i]);
    }
}

// Level-loss gradient only (added to dOut), one window.
inline void level_gradient(const float* pred, size_t frames, const float* coeffs, float* dOut) {
    if (coeffs[4] == 0.f) return;
    double predPower = 0;
    for (size_t i = 0; i < frames; i++) predPower += double(pred[i]) * pred[i];
    predPower = predPower / double(frames) + 1e-14;
    const double targetPower = std::pow(10.0, double(coeffs[5]) / 10.0);
    const double errorDb = 10.0 * (std::log10(predPower) - std::log10(targetPower));
    const double huber = std::clamp(errorDb / 3.0, -1.0, 1.0);
    const double factor = double(coeffs[4]) * coeffs[6] * huber / predPower;
    for (size_t i = 0; i < frames; i++) dOut[i] += float(factor * pred[i]);
}

inline size_t scheduled_count(const uint32_t* positions,size_t capacity) {
    size_t count=0;
    while(count<capacity && positions[count]!=UINT32_MAX)++count;
    require_argument(count>0,"empty native scheduled batch");
    for(size_t i=count;i<capacity;++i)require_argument(positions[i]==UINT32_MAX,"invalid native short batch padding");
    return count;
}
inline void native_batch_coefficients(const float* base,float* coeffs,size_t count,size_t capacity,
        size_t frames,int dynamicLoss,double floorDbfs,double levelWeight,
        const float* targets,const uint32_t* positions) {
    for(size_t i=0;i<count;++i){
        auto* co=coeffs+i*kLossCoefficientCount;
        std::copy_n(base,kLossCoefficientCount,co);
        co[0]*=float(double(capacity)/count);co[1]*=float(double(capacity)/count);
    }
    if(!dynamicLoss)return;
    require_argument(targets && positions,"dynamic loss requires capture target");
    const double threshold=std::pow(10.,floorDbfs/10.)*frames;
    std::vector<double> power(count,0.);
    size_t eligible=0;
    for(size_t i=0;i<count;++i){
        const auto* y=targets+positions[i];
        for(size_t j=0;j<frames;++j)power[i]+=double(y[j])*y[j];
        if(power[i]+(dynamicLoss==Loss_DUAL_FILE_ESR_LEVEL?1e-14*frames:0.)>=threshold)++eligible;
    }
    const double divisor=double(std::max(size_t(1),eligible));
    for(size_t i=0;i<count;++i){
        auto* co=coeffs+i*kLossCoefficientCount;
        if(dynamicLoss==Loss_SEGMENT_ESR)
            co[0]=power[i]>=threshold?float(2./(power[i]+1e-12)/divisor):0.f;
        else{
            co[4]=power[i]+1e-14*frames>=threshold?float(levelWeight*20./(3.*std::log(10.)*frames*divisor)):0.f;
            co[5]=float(10.*std::log10(power[i]/frames+2e-14));
        }
    }
}

template<class LossSettings>
inline void waveform_coefficients(const float* targets, int batch, int frames,
                                       const LossSettings* settings,
                                       const double* energies,
                                       const uint8_t* synthetic, float* coeffs) {
    require_argument(targets && settings && coeffs && batch > 0 && frames > 0,
            "pnam_waveform_coefficients: invalid argument");
    require_argument(settings->mode >= Loss_MSE && settings->mode <= Loss_DUAL_FILE_ESR_LEVEL,
            "pnam_waveform_coefficients: unknown waveform loss mode");
    const bool dual = settings->mode >= Loss_DUAL_FILE_ESR;
    require_argument(!dual || energies, "dual-file ESR coefficients need per-window energies");
    std::fill_n(coeffs, size_t(batch) * kLossCoefficientCount, 0.f);
    for (int w = 0; w < batch; w++) coeffs[w * kLossCoefficientCount + 6] = 1.f;

    auto isSynthetic = [&](int w) { return synthetic && synthetic[w]; };
    if (settings->mode == Loss_SEGMENT_ESR) {
        std::vector<double> power(batch);
        int eligible = 0;
        const double floorPower = double(frames) * std::pow(10.0, settings->segment_esr_min_rms_db / 10.0);
        for (int w = 0; w < batch; w++) {
            double p = 0;
            const float* t = targets + size_t(w) * frames;
            for (int i = 0; i < frames; i++) p += double(t[i]) * t[i];
            power[w] = p;
            eligible += !isSynthetic(w) && p >= floorPower;
        }
        // An all-ineligible real batch has zero ESR gradient; a mute-only
        // batch still has its ordinary MSE gradient. No zero denominator.
        const int divisor = std::max(1, eligible);
        for (int w = 0; w < batch; w++) {
            float& c0 = coeffs[w * kLossCoefficientCount];
            if (isSynthetic(w)) c0 = float(2.0 / (double(batch) * frames));
            else if (power[w] >= floorPower)
                c0 = float(2.0 / (power[w] + 1e-12) / divisor);
        }
        return;
    }
    // Level eligibility spans the batch, as in waveform_coefficients.
    int levelEligible = 0;
    std::vector<double> meanPower(batch, 0);
    if (settings->mode == Loss_DUAL_FILE_ESR_LEVEL) {
        const double floorMean = std::pow(10.0, settings->rms_level_min_rms_dbfs / 10.0);
        for (int w = 0; w < batch; w++) {
            double p = 0;
            const float* t = targets + size_t(w) * frames;
            for (int i = 0; i < frames; i++) p += double(t[i]) * t[i];
            meanPower[w] = p / frames;
            levelEligible += !isSynthetic(w) && meanPower[w] >= floorMean;
        }
    }
    for (int w = 0; w < batch; w++) {
        float* c = coeffs + w * kLossCoefficientCount;
        if (isSynthetic(w) || settings->mode == Loss_MSE) {
            const double scale = (isSynthetic(w) && settings->mode != Loss_MSE)
                                     ? 1.0 : settings->waveform_scale;
            c[0] = float(2.0 * scale / (double(batch) * frames));
            continue;
        }
        const double scale = settings->waveform_scale * settings->dual_waveform_scale;
        const double raw = energies[2 * w], emph = energies[2 * w + 1];
        require_argument(raw > 0 && emph > 0 && std::isfinite(raw) && std::isfinite(emph),
                "dual-file ESR energies must be positive and finite");
        c[0] = float(2.0 * settings->dual_raw_weight * scale / (raw * double(batch) * frames));
        c[1] = float(2.0 * scale / (emph * double(batch) * (frames - 1)));
        c[2] = float(settings->dual_pre_emphasis);
        if (settings->mode == Loss_DUAL_FILE_ESR_LEVEL && levelEligible > 0) {
            const double floorMean = std::pow(10.0, settings->rms_level_min_rms_dbfs / 10.0);
            c[5] = float(10.0 * std::log10(meanPower[w] + 1e-14));
            if (meanPower[w] >= floorMean)
                c[4] = float(settings->rms_level_weight * 20.0 /
                             (3.0 * std::log(10.0) * frames * levelEligible));
        }
    }
    return;
}

inline void capture_loss_scales(const float* target, int frames,
                                     int rms_normalization, double rms_exponent,
                                     int snr_weighted, double noise_power,
                                     int synthetic, int synthetic_mute_reference_rms,
                                     double* out) {
    require_argument(target && out && frames > 0, "pnam_capture_loss_scales: invalid argument");
    double total = 0;
    for (int i = 0; i < frames; i++) total += double(target[i]) * target[i];
    total /= frames;
    const double reference = std::pow(10.0, -18.0 / 10.0);
    if (synthetic && synthetic_mute_reference_rms) total = reference;
    require_argument(std::isfinite(total), "capture loss scales: non-finite target power");
    double rms = 1.0;
    if (rms_normalization)
        rms = std::pow(reference / std::max(total, std::pow(10.0, -58.0 / 10.0)),
                       rms_exponent / 2.0);
    double reliability = 1.0;
    if (snr_weighted && !synthetic && noise_power >= 0) {
        require_argument(std::isfinite(noise_power), "capture loss scales: invalid noise power");
        reliability = total > 0 ? std::max(0.0, 1.0 - noise_power / total)
                                : (noise_power > 0 ? 0.0 : 1.0);
    }
    out[0] = rms * std::max(0.1, reliability);
    out[1] = std::max(0.2, std::sqrt(reliability));
    return;
}

} // namespace cpugrad::pnam
