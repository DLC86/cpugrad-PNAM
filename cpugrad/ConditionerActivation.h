// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT
// ParaNAM's standalone hidden activation math, including all input and
// learned-coefficient derivatives. Codes match gpugrad/shaders/hyper.comp.
// No dependency on the GPL trainer or its CPU conditioner/MLP implementation.
#pragma once
#include <algorithm>
#include <cmath>
#include <utility>

namespace cpugrad::conditioner {

// Callers validate the activation code using validCode before evaluation.
// Nonnegative codes are slope values, not integer activation IDs.
// Wire-compatible conditioner activation codes: nonnegative values are the
// historical LeakyReLU slope; -1..-8 fixed, -9..-14 learned activations.
inline bool validCode(float code) {
    return std::isfinite(code) && (code >= 0 || (code >= -14 && std::floor(code) == code));
}
inline std::pair<float,float> fixed(float x, float code) {
    if (code >= 0) return {x > 0 ? x : code*x, x > 0 ? 1.f : code};
    const auto sigmoid = [](float t) { const float e = std::exp(-std::abs(t)); return t >= 0 ? 1.f/(1.f+e) : e/(1.f+e); };
    const auto softplus = [](float t) { return std::max(t,0.f)+std::log1p(std::exp(-std::abs(t))); };
    switch (int(code)) {
    case -1: { float s=sigmoid(x); return {x*s,s+x*s*(1-s)}; }
    case -2: return {softplus(x),sigmoid(x)};
    case -3: { float t=std::tanh(.7978845608028654f*(x+.044715f*x*x*x)); return {.5f*x*(1+t),.5f*(1+t+x*(1-t*t)*.7978845608028654f*(1+3*.044715f*x*x))}; }
    case -4: { float t=std::tanh(x); return {t,1-t*t}; }
    case -5: {
        constexpr float a=2.45550750702956f,b=.893229853513558f,c=.821226666969744f,e=2.44506634652299f,f=.814642734961073f;
        const float ax=std::abs(x),x2=x*x,p=a+a*ax+(b+c*ax)*x2,g=ax+f*x2,d=e+(e+x2)*g;
        const float dn=a+2*a*ax+3*b*x2+4*c*x2*ax,xdd=2*x2*g+(e+x2)*(ax+2*f*x2);
        return {x*p/d,(dn*d-p*xdd)/(d*d)};
    }
    case -6: { float t=std::tanh(softplus(x)); return {x*t,t+x*(1-t*t)*sigmoid(x)}; }
    case -7: return x>0 ? std::pair<float,float>{x,1.f} : std::pair<float,float>{std::expm1(x),std::exp(x)};
    case -8: return {std::sin(x),std::cos(x)};
    default: return {0.f,0.f}; // invalid codes rejected at creation
    }
}

// Activation IDs -9 through -14. Coefficients are layer-shared and serialized
// after each hidden bias, before the next linear layer. Readout has none.
inline int learnedCount(float code) {
    // Called while constructing parameter storage, even before validating the
    // activation. Avoid converting NaN, infinity, or huge positive slopes to int.
    if (!(code >= -14.f && code <= -9.f) || std::floor(code) != code) return 0;
    switch (int(code)) {
    case -9: case -10: case -11: return 1;
    case -12: return 2;
    case -13: return 3;
    case -14: return 5;
    default: return 0;
    }
}
inline float sigmoid(float x) { const float e=std::exp(-std::abs(x)); return x>=0?1/(1+e):e/(1+e); }
inline float softplus(float x) { return std::max(x,0.f)+std::log1p(std::exp(-std::abs(x))); }
struct Eval { float value=0, dx=0, dp[5]={}; };
inline Eval learned(float x, float code, const float* p) {
    Eval r;
    switch (int(code)) {
    case -9:
        r.value=x>0?x:p[0]*x; r.dx=x>0?1:p[0]; r.dp[0]=x>0?0:x; break;
    case -10: case -11: case -12: {
        const float raw=p[code==-12?1:0], b=.1f+softplus(raw), db=sigmoid(raw);
        if(code==-10) {
            const float s=sigmoid(b*x), q=s*(1-s);
            r.value=x*s; r.dx=s+b*x*q; r.dp[0]=x*x*q*db;
        } else if(code==-11) {
            const float s=sigmoid(b*x);
            r.value=softplus(b*x)/b; r.dx=s; r.dp[0]=(x*s-r.value)*db/b;
        } else {
            const float t=std::tanh(b*x), q=1-t*t;
            r.value=p[0]*t; r.dx=p[0]*b*q; r.dp[0]=t; r.dp[1]=p[0]*x*q*db;
        }
        break;
    }
    case -13: {
        const float a=std::abs(p[2]), d=1+a*x*x;
        r.value=(p[0]*x+p[1])/d; r.dx=(p[0]-r.value*2*a*x)/d;
        r.dp[0]=x/d; r.dp[1]=1/d; r.dp[2]=-r.value*((p[2]>0)-(p[2]<0))*x*x/d;
        break;
    }
    case -14:
        r.value=x; r.dx=1;
        for(int j=0;j<5;++j) {
            const float t=x-float(j-2);
            r.dp[j]=std::max(t,0.f); r.value+=p[j]*r.dp[j];
            if(t>0) r.dx+=p[j];
        }
        break;
    }
    return r;
}

}  // namespace cpugrad::conditioner
