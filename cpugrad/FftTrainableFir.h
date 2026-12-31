// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "DirectTrainableFir.h"
#include "PnamChecks.h"
#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

namespace cpugrad::pnam {

struct FftTrainableFir {
    size_t frames, tail, n=1;
    std::vector<std::complex<double>> signal, filter, error, work, roots;
    std::vector<size_t> reverse;
    std::vector<float> raw, weights;
    bool valid=false, direct=false;
    FftTrainableFir(size_t f,size_t t):frames(f),tail(t) {
        while(n<frames+2*tail)n*=2;
        signal.resize(n);filter.resize(n);error.resize(n);work.resize(n);
        roots.resize(n/2);reverse.resize(n);
        constexpr double pi=3.14159265358979323846;
        for(size_t k=0;k<n/2;++k)roots[k]=std::polar(1.,-2*pi*double(k)/double(n));
        for(size_t i=1,j=0;i<n;++i){
            size_t bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;reverse[i]=j;
        }
        raw.resize(frames+tail);weights.resize(tail);
    }
    void transform(std::vector<std::complex<double>>& a,bool inverse) const {
        for(size_t i=1;i<n;++i)if(i<reverse[i])std::swap(a[i],a[reverse[i]]);
        for(size_t len=2;len<=n;len<<=1){
            const size_t stride=n/len;
            for(size_t i=0;i<n;i+=len)for(size_t k=0;k<len/2;++k){
                const auto w=inverse?std::conj(roots[k*stride]):roots[k*stride];
                const auto u=a[i+k],v=a[i+k+len/2]*w;
                a[i+k]=u+v;a[i+k+len/2]=u-v;
            }
        }
        if(inverse)for(auto& v:a)v/=double(n);
    }
    void forward(const float* x,const float* w,float* out) {
        std::copy_n(x,raw.size(),raw.data());std::copy_n(w,tail,weights.data());
        direct=count_nonfinite(x,raw.size()) || count_nonfinite(w,tail);
        if(direct)cpugrad::DirectFirForward(x,w,tail,frames,out);
        else {
            std::fill(signal.begin(),signal.end(),std::complex<double>{});
            std::fill(filter.begin(),filter.end(),std::complex<double>{});
            for(size_t i=0;i<raw.size();++i)signal[i]=x[i];
            filter[0]=1.;for(size_t i=0;i<tail;++i)filter[i+1]=w[i];
            transform(signal,false);transform(filter,false);
            for(size_t i=0;i<n;++i)work[i]=signal[i]*filter[i];
            transform(work,true);
            for(size_t i=0;i<frames;++i)out[i]=float(work[i+tail].real());
        }
        valid=true;
    }
    void backward(const float* grad,float* dx,float* dh) {
        require_argument(valid,"trainable IR FFT backward requires forward");
        if(direct || count_nonfinite(grad,frames)) {
            std::fill_n(dh,tail,0.f);
            cpugrad::DirectFirBackward(raw.data(),weights.data(),tail,frames,grad,dx,dh);
            return;
        }
        std::fill(error.begin(),error.end(),std::complex<double>{});
        for(size_t i=0;i<frames;++i)error[i]=grad[i];
        transform(error,false);
        for(size_t i=0;i<n;++i)work[i]=error[i]*std::conj(filter[i]);
        transform(work,true);
        for(size_t i=0;i<tail;++i)dx[i]=float(work[n-tail+i].real());
        for(size_t i=0;i<frames;++i)dx[tail+i]=float(work[i].real());
        for(size_t i=0;i<n;++i)work[i]=signal[i]*std::conj(error[i]);
        transform(work,true);
        for(size_t i=0;i<tail;++i)dh[i]=float(work[tail-1-i].real());
    }
};

} // namespace cpugrad::pnam
