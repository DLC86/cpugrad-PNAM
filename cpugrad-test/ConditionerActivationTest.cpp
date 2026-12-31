// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT

#include "ConditionerActivation.h"
#include <array>
#include <cstdio>
#include <limits>

using namespace cpugrad::conditioner;

static bool close(float a, float b, const char* derivative, float code, float x)
{
    if (std::isfinite(a) && std::isfinite(b) && std::abs(a-b) <= .002f * (1.f+std::abs(a)))
        return true;
    std::fprintf(stderr, "%s for code %g, input %g: %g != %g\n", derivative, code, x, a, b);
    return false;
}

int main()
{
    const std::array<float, 16> codes{.01f,0.f,-1.f,-2.f,-3.f,-4.f,-5.f,-6.f,-7.f,-8.f,
                                      -9.f,-10.f,-11.f,-12.f,-13.f,-14.f};
    constexpr float step = .001f;
    const std::array<int, 16> counts{0,0,0,0,0,0,0,0,0,0,1,1,1,2,3,5};
    for (size_t i=0; i<codes.size(); ++i) {
        const float code = codes[i];
        if (!validCode(code) || learnedCount(code)!=counts[i]) return 1;
        // Avoid ReLU/PReLU/ELU/spline knots, where a centered finite difference
        // is not the selected one-sided derivative.
        for (float x : {-2.7f,-1.34f,-.41f,.28f,1.63f,2.4f}) {
            if (counts[i] == 0) {
                const auto [v, dx] = fixed(x,code);
                if (!std::isfinite(v) || !close(dx,(fixed(x+step,code).first-fixed(x-step,code).first)/(2*step),"input",code,x))
                    return 2;
            } else {
                std::array<float,5> p{.31f,-.22f,.13f,.06f,-.17f};
                const auto a = learned(x,code,p.data());
                if (!std::isfinite(a.value) || !close(a.dx,(learned(x+step,code,p.data()).value-learned(x-step,code,p.data()).value)/(2*step),"input",code,x))
                    return 3;
                for (int j=0; j<counts[i]; ++j) {
                    const float saved=p[j];
                    p[j]=saved+step;
                    const float plus=learned(x,code,p.data()).value;
                    p[j]=saved-step;
                    const float minus=learned(x,code,p.data()).value;
                    p[j]=saved;
                    if (!close(a.dp[j],(plus-minus)/(2*step),"coefficient",code,x)) return 4;
                }
            }
        }
    }
    for (float bad : {-15.f,-9.5f,-.1f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()})
        if (validCode(bad) || learnedCount(bad) != 0) return 5;
    if (!validCode(std::numeric_limits<float>::max()) || learnedCount(std::numeric_limits<float>::max()) != 0) return 6;
    if (fixed(-2.f,.01f).first != -.02f || fixed(2.f,.01f).second != 1.f ||
        fixed(-2.f,0.f).second != 0.f) return 7;
    return 0;
}
