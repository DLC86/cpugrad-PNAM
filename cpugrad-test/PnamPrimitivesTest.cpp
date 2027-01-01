// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT
#include "PnamAdam.h"
#include "PnamTrainingPolicy.h"
#include "PnamWaveformLoss.h"
#include "PnamBatchMrStft.h"
#include "TrainingParameterGroup.h"
#include "FftTrainableFir.h"
#include <iostream>
#include <limits>

using namespace cpugrad::pnam;
#define CHECK(x) do { if (!(x)) { std::cerr << "Failed at line " << __LINE__ << ": " #x "\n"; return 1; } } while (0)
int main() {
    float shadow=0.f, live=1.f;
    ema_update(&shadow,&live,1,ema_decay(200),0);
    CHECK(std::abs(shadow-9.f/11.f)<1e-6);
    float ga=1.f, gb=2.f;
    double typical[2]{}; size_t seen[2]{};
    for(size_t i=0;i<50;++i)CHECK(adaptive_clip({&ga,&gb},{1,1},{0,1},typical,seen,0,false));
    ga=100.f;gb=2.f;
    CHECK(adaptive_clip({&ga,&gb},{1,1},{0,1},typical,seen,0,false));
    CHECK(std::abs(ga-3.f)<1e-5 && gb==2.f && seen[0]==51 && seen[1]==51);
    ga=std::numeric_limits<float>::quiet_NaN();
    CHECK(!adaptive_clip({&ga,&gb},{1,1},{0,1},typical,seen,0,false) && seen[1]==51);
    float w[2]{1,-2}, g[2]{3,4}, m[2]{}, v[2]{};
    size_t bad=99;
    CHECK(grad_norm_sq(g,2,&bad)==25 && bad==0);
    CHECK(std::abs(clip_scale(25,2)-.4)<1e-6);
    float* wp[]{w}, *mp[]{m}, *vp[]{v}; const float* gp[]{g};
    size_t sizes[]{2}; double rates[]{.01};
    CHECK(adam_grouped(wp,gp,mp,vp,sizes,rates,1,1,0,2,1,1,0,1));
    CHECK(std::abs(w[0]-.99f)<1e-6 && std::abs(w[1]+2.01f)<1e-6);
    g[1]=std::numeric_limits<float>::quiet_NaN();
    float saved=w[0];
    CHECK(!adam_grouped(wp,gp,mp,vp,sizes,rates,1,2,0,2,1,1,0,1) && w[0]==saved);
    TrainingParameterGroup group;
    group.bind(wp,mp,vp,sizes,1,2); group.gather();
    CHECK(group.data()[0]==w[0] && group.gradient[0]==0);
    group.useContiguous(w,2); CHECK(group.data()==w);
    WaveformLossSettings settings{}; settings.mode=Loss_MSE; settings.waveform_scale=1.;
    float target[]{1,2,3}, pred[]{2,1,3}, coeff[8]{}, grad[3]{};
    waveform_coefficients(target,1,3,&settings,nullptr,nullptr,coeff);
    waveform_gradient(pred,target,3,coeff,grad);
    CHECK(grad[0]==coeff[0] && grad[1]==-coeff[0] && grad[2]==0);
    settings.mode=Loss_SEGMENT_ESR; settings.segment_esr_min_rms_db=-58.;
    float silence[3]{}; uint8_t muted[]{1};
    waveform_coefficients(silence,1,3,&settings,nullptr,nullptr,coeff);
    CHECK(coeff[0]==0.f);
    waveform_coefficients(silence,1,3,&settings,nullptr,muted,coeff);
    CHECK(std::abs(coeff[0]-2.f/3.f)<1e-7f);
    double scales[2]; capture_loss_scales(target,3,0,1,0,0,0,0,scales);
    CHECK(scales[0]==1 && scales[1]==1);
    float x[]{1,2,3,4,5}, h[]{.2f,-.3f}, y[3]{}, direct[3]{}, dx[5]{}, dxRef[5]{}, dh[2]{}, dhRef[2]{};
    FftTrainableFir fir(3,2); fir.forward(x,h,y);
    cpugrad::DirectFirForward(x,h,2,3,direct);
    for(int i=0;i<3;i++) CHECK(std::abs(y[i]-direct[i])<1e-6);
    fir.backward(pred,dx,dh); cpugrad::DirectFirBackward(x,h,2,3,pred,dxRef,dhRef);
    for(int i=0;i<5;i++) CHECK(std::abs(dx[i]-dxRef[i])<1e-6);
    for(int i=0;i<2;i++) CHECK(std::abs(dh[i]-dhRef[i])<1e-6);
    for(bool fast : {false,true}) for(bool residual : {false,true}) {
        std::vector<float> signal(1200), out(1200);
        for(size_t i=0;i<signal.size();i++) signal[i]=std::sin(float(i)*.07f);
        SpectralResolution r(signal.size(),512,50,240,fast);
        if(residual) r.enableResidual();
        r.prepareTarget(signal.data(),signal.size());
        double sums[2]{}; r.forward(signal.data(),signal.data(),signal.size(),sums);
        CHECK(sums[0]<1e-8 && sums[1]>0);
        r.backward(0,std::sqrt(sums[1]),double(r.goal.size()),out.data(),signal.size());
        for(float f:out) CHECK(std::isfinite(f) && std::abs(f)<1e-5);
        SpectralCacheImpl cache(1<<20);
        auto entry=std::make_shared<SpectralCacheImpl::Entry>();
        entry->samples=signal; entry->fast=fast; entry->residual=residual;
        auto key=SpectralCacheImpl::key(signal.data(),signal.size(),fast,residual);
        CHECK(!cache.find(key,signal.data(),signal.size(),fast,residual));
        cache.insert(key,entry); CHECK(cache.find(key,signal.data(),signal.size(),fast,residual)==entry);
        CHECK(cache.hits==1 && cache.misses==1);
    }
    return 0;
}
