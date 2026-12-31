// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <utility>

namespace cpugrad::pnam {

template <typename T>
void fft_inplace(std::vector<std::complex<T>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    const double pi = 3.14159265358979323846;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double angle = 2 * pi / double(len) * (inverse ? 1 : -1);
        const std::complex<double> wlen(std::cos(angle), std::sin(angle));
        for (size_t i = 0; i < n; i += len) {
            // Recur the twiddle in double even for the float32 FFT:
            // multiplying it in float drifts the phase over len/2 steps
            // (~40x the spectrum error of correctly rounded twiddles at
            // len=2048), and the MRSTFT derivative's 1/magnitude^2
            // factor amplifies that drift at the window edges.  The
            // data path stays in T; only the twiddle is rounded from
            // the double recurrence.
            std::complex<double> w(1, 0);
            for (size_t k = 0; k < len / 2; k++) {
                const std::complex<T> twiddle(T(w.real()), T(w.imag()));
                const std::complex<T> u = a[i + k];
                const std::complex<T> v = a[i + k + len / 2] * twiddle;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse)
        for (auto& v : a) v /= T(n);
}

// Real FFT of n samples -> bins 0..n/2 (re/im split), and its normalized
// inverse, in double or float precision.
struct RealFft {
    size_t n;
    bool fast;
    RealFft(size_t n_, bool fast_) : n(n_), fast(fast_) {}
    void forward(const float* time, float* re, float* im) const {
        if (fast) run<float>(const_cast<float*>(time), re, im, false);
        else run<double>(const_cast<float*>(time), re, im, false);
    }
    void inverse(const float* re, const float* im, float* time) const {
        if (fast) run<float>(time, const_cast<float*>(re), const_cast<float*>(im), true);
        else run<double>(time, const_cast<float*>(re), const_cast<float*>(im), true);
    }
    template <typename T>
    void run(float* time, float* re, float* im, bool inverse) const {
        std::vector<std::complex<T>> a(n);
        if (inverse) {
            for (size_t k = 0; k <= n / 2; k++) a[k] = {T(re[k]), T(im[k])};
            for (size_t k = 1; k < n / 2; k++) a[n - k] = std::conj(a[k]);
            fft_inplace(a, true);
            for (size_t i = 0; i < n; i++) time[i] = float(a[i].real());
        } else {
            for (size_t i = 0; i < n; i++) a[i] = {T(time[i]), T(0)};
            fft_inplace(a, false);
            for (size_t k = 0; k <= n / 2; k++) {
                re[k] = float(a[k].real());
                im[k] = float(a[k].imag());
            }
        }
    }
};

inline constexpr size_t kResolutions[3][3] = {{1024, 120, 600}, {2048, 240, 1200}, {512, 50, 240}};

struct SpectralResolution {
    size_t fft, hop, pad, count, bins;
    std::vector<float> window, scaled, padded, frame, re, im;
    std::vector<float> spectrumRe, spectrumIm, goal, centered;
    std::vector<float> goalRe, goalIm, residualDiff;
    RealFft engine;
    float floorPower = 0.f;
    bool residual = false;

    SpectralResolution(size_t samples, size_t n, size_t step, size_t length, bool fast)
        : fft(n), hop(step), pad(n / 2), count(samples / step + 1), bins(n / 2 + 1),
          window(n, 0.f), scaled(n), padded(samples + n), frame(n), re(bins), im(bins),
          spectrumRe(count * bins), spectrumIm(count * bins), goal(count * bins),
          centered(samples + n), engine(n, fast) {
        const double pi = 3.14159265358979323846;
        const size_t left = (n - length) / 2;
        for (size_t i = 0; i < length; i++)
            window[left + i] = float(.5 - .5 * std::cos(2 * pi * double(i) / double(length)));
        for (size_t i = 0; i < n; i++) scaled[i] = window[i] * float(n / 2);
    }
    void enableResidual() {
        goalRe.assign(goal.size(), 0.f);
        goalIm.assign(goal.size(), 0.f);
        residualDiff.assign(goal.size(), 0.f);
        residual = true;
    }
    void padSignal(const float* x, size_t samples) {
        std::copy_n(x, samples, padded.data() + pad);
        for (size_t i = 0; i < pad; i++) {
            padded[i] = x[pad - i];
            padded[pad + samples + i] = x[samples - 2 - i];
        }
    }
    void transform(size_t f) {
        const float* start = padded.data() + f * hop;
        for (size_t k = 0; k < fft; k++) frame[k] = start[k] * window[k];
        engine.forward(frame.data(), re.data(), im.data());
    }
    void prepareTarget(const float* target, size_t samples) {
        padSignal(target, samples);
        for (size_t f = 0; f < count; f++) {
            transform(f);
            for (size_t b = 0; b < bins; b++) {
                const size_t i = f * bins + b;
                if (residual) {
                    goalRe[i] = re[b];
                    goalIm[i] = im[b];
                    goal[i] = float(std::sqrt(std::max(double(re[b]) * re[b] + double(im[b]) * im[b], 1e-8)));
                } else {
                    goal[i] = std::max(std::sqrt(re[b] * re[b] + im[b] * im[b]), 1e-4f);
                }
            }
        }
    }
    void forward(const float* pred, const float* target, size_t samples, double* sums) {
        padSignal(pred, samples);
        if (residual) {
            for (size_t i = 0; i < samples; i++) padded[pad + i] -= target[i];
            for (size_t i = 0; i < pad; i++) {
                padded[i] = padded[2 * pad - i];
                padded[pad + samples + i] = padded[pad + samples - 2 - i];
            }
        }
        double error = 0, energy = 0;
        for (size_t f = 0; f < count; f++) {
            transform(f);
            for (size_t b = 0; b < bins; b++) {
                const size_t i = f * bins + b;
                float difference;
                if (residual) {
                    const double tr = goalRe[i], ti = goalIm[i], dr = re[b], di = im[b];
                    const double pr = tr + dr, pi = ti + di;
                    const double pe = pr * pr + pi * pi, te = tr * tr + ti * ti;
                    const double pm = std::sqrt(std::max(pe, 1e-8));
                    const double tm = std::sqrt(std::max(te, 1e-8));
                    difference = residualDiff[i] = float(
                        pe >= 1e-8 && te >= 1e-8
                            ? (2 * (tr * dr + ti * di) + dr * dr + di * di) / (pm + tm)
                            : pm - tm);
                    spectrumRe[i] = float(pr);
                    spectrumIm[i] = float(pi);
                } else {
                    spectrumRe[i] = re[b];
                    spectrumIm[i] = im[b];
                    const float magnitude = std::sqrt(std::max(re[b] * re[b] + im[b] * im[b], 1e-8f));
                    difference = magnitude - goal[i];
                }
                error += double(difference) * difference;
                energy += double(goal[i]) * goal[i];
            }
        }
        sums[0] = error;
        sums[1] = energy;
    }
    // Log-magnitude L1 sum for this window (for loss reporting).
    double logMagSum() const {
        double total = 0;
        for (size_t i = 0; i < goal.size(); i++) {
            const double p = std::max(double(spectrumRe[i]) * spectrumRe[i] +
                                          double(spectrumIm[i]) * spectrumIm[i], 1e-8);
            const double t = std::max(double(goal[i]) * goal[i], 1e-8);
            total += std::abs(std::log(std::sqrt(t + floorPower)) -
                              std::log(std::sqrt(p + floorPower)));
        }
        return total;
    }
    void backward(double norm, double goalNorm, double size, float* grad, size_t samples) {
        std::fill(centered.begin(), centered.end(), 0.f);
        const float inverseSize = float(1.0 / size);
        const float convergence = norm ? float(1.0 / (norm * goalNorm)) : 0.f;
        for (size_t f = 0; f < count; f++) {
            for (size_t b = 0; b < bins; b++) {
                const size_t i = f * bins + b;
                const float energy = spectrumRe[i] * spectrumRe[i] + spectrumIm[i] * spectrumIm[i];
                const float magnitude = std::sqrt(std::max(energy, 1e-8f));
                const float difference = residual ? residualDiff[i] : magnitude - goal[i];
                float derivative = float((difference > 0) - (difference < 0)) / magnitude * inverseSize;
                if (floorPower > 0.f) {
                    const float power = magnitude * magnitude;
                    derivative *= power / (power + floorPower);
                }
                if (norm) derivative += difference * convergence;
                derivative = energy < 1e-8f ? 0.f : derivative / magnitude;
                const float pair = (b == 0 || b == bins - 1) ? 2.f : 1.f;
                re[b] = spectrumRe[i] * derivative * pair;
                im[b] = spectrumIm[i] * derivative * pair;
            }
            engine.inverse(re.data(), im.data(), frame.data());
            float* out = centered.data() + f * hop;
            for (size_t k = 0; k < fft; k++) out[k] += frame[k] * scaled[k];
        }
        for (size_t i = 0; i < samples; i++) grad[i] += centered[pad + i];
        for (size_t j = 0; j < pad; j++) {
            grad[1 + j] += centered[pad - 1 - j];
            grad[samples - pad - 1 + j] += centered[samples + 2 * pad - 1 - j];
        }
    }
};

struct SpectralCacheImpl {
    struct Entry {
        std::vector<float> samples;
        std::vector<std::vector<float>> goals, real, imag;
        bool fast = false, residual = false;
        size_t bytes() const {
            size_t n = samples.size() * sizeof(float);
            for (const auto* v : {&goals, &real, &imag})
                for (const auto& g : *v) n += g.size() * sizeof(float);
            return n;
        }
    };
    using EntryPtr = std::shared_ptr<const Entry>;
    size_t budget, used = 0, hits = 0, misses = 0;
    std::mutex mutex;
    std::list<std::pair<uint64_t, EntryPtr>> lru;
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, EntryPtr>>::iterator> lookup;
    explicit SpectralCacheImpl(size_t budget_) : budget(budget_) {}
    static uint64_t key(const float* target, size_t n, bool fast, bool residual) {
        uint64_t h = 14695981039346656037ull ^ (uint64_t(fast) | (uint64_t(residual) << 1) |
                                                (uint64_t(n) << 8));
        for (size_t i = 0; i < n; i++) {
            uint32_t bits;
            std::memcpy(&bits, target + i, sizeof(bits));
            h = (h ^ bits) * 1099511628211ull;
        }
        return h;
    }
    EntryPtr find(uint64_t hash, const float* samples, size_t n, bool fast, bool residual) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = lookup.find(hash);
        if (it != lookup.end()) {
            const auto& e = it->second->second;
            if (e->fast == fast && e->residual == residual && e->samples.size() == n &&
                !std::memcmp(e->samples.data(), samples, n * sizeof(float))) {
                hits++;
                lru.splice(lru.begin(), lru, it->second);
                return e;
            }
        }
        misses++;
        return {};
    }
    void insert(uint64_t hash, EntryPtr e) {
        std::lock_guard<std::mutex> lock(mutex);
        const size_t bytes = e->bytes();
        if (bytes > budget) return;
        auto found = lookup.find(hash);
        if (found != lookup.end()) {
            used -= found->second->second->bytes();
            lru.erase(found->second);
            lookup.erase(found);
        }
        while (!lru.empty() && used > budget - bytes) {
            used -= lru.back().second->bytes();
            lookup.erase(lru.back().first);
            lru.pop_back();
        }
        lru.emplace_front(hash, std::move(e));
        lookup[hash] = lru.begin();
        used += bytes;
    }
};

} // namespace cpugrad::pnam
