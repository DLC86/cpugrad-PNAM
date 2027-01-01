<!--
SPDX-FileCopyrightText: 2026 DLC86 contributors
SPDX-License-Identifier: MIT
-->

# ParaNAM additions

The MIT license applies to the ParaNAM additions in this tree, including the AMX helper, direct causal FIR, generic resident parameter/gradient operations, A2 model topology, and GPU conditioner. The A2 topology is based on the MIT ParaNAM model definition at [f1fc317e](https://github.com/DLC86/ParaNAM-Trainer/tree/f1fc317e).

The repository maintainer confirmed permission from IllusionFpv to distribute the adapted HyperA2 Vulkan shader (`gpugrad/shaders/hyper.comp`) under MIT, including the earlier shader contribution [f10c0ff1](https://github.com/DLC86/ParaNAM-Trainer/commit/f10c0ff1). Existing upstream copyright notices are retained. The maintainer has also authorized MIT distribution of the current fused RMS level-loss implementation introduced in [3682662d](https://github.com/DLC86/cpugrad-PNAM/commit/3682662d). It applies the same RMS loss mathematical objective as the earlier ParaNAM Vulkan shader ([170a04b9](https://github.com/DLC86/ParaNAM-Trainer/commit/170a04b9)), using gpugrad's distinct buffer layout and direct gradient accumulation. The earlier shader itself retains its original license.

The standalone CPU hidden activation primitives in `cpugrad/ConditionerActivation.h` are the original ParaNAM activation and derivative implementations introduced for the MIT GPU conditioner in [ca9a2fbb](https://github.com/DLC86/cpugrad-PNAM/commit/ca9a2fbb) and [7a05221d](https://github.com/DLC86/cpugrad-PNAM/commit/7a05221d), with the corresponding CPU arithmetic first implemented in PNAM-Engine. The repository maintainer authorized publishing these independent primitives under MIT. This does **not** transfer or relicense PNAM-Engine's pre-existing CPU MLP, HyperA2/FiLM orchestration, or trainer code derived from Bolt or nam-cpu-trainer; those remain GPL in PNAM-Engine.

## Independent training primitives migrated from PNAM-Engine

The maintainer authorized MIT distribution of the independent ParaNAM contributions below, including IllusionFpv's original ParaNAM contributions with his permission. Copyright attribution is retained in each new header. These are extracted from PNAM-Engine revision [742c67d9](https://github.com/DLC86/PNAM-Engine/commit/742c67d9), not from Bolt or nam-cpu-trainer:

- `PnamAdam.h`: scalar fixed-order optimizer originating in ParaNAM Trainer [dd4e7b325](https://github.com/DLC86/ParaNAM-Trainer/commit/dd4e7b325), grouped update and norm/clipping.
- `PnamWaveformLoss.h`: original ParaNAM waveform/level loss, dynamic batch coefficients and capture weighting ([98e33401](https://github.com/DLC86/ParaNAM-Trainer/commit/98e33401), [170a04b9](https://github.com/DLC86/ParaNAM-Trainer/commit/170a04b9), [dcc90808](https://github.com/DLC86/ParaNAM-Trainer/commit/dcc90808)).
- `PnamBatchMrStft.h`: ParaNAM batch-compatible spectral resolution, residual transform and bounded target cache ([75abfd32](https://github.com/DLC86/ParaNAM-Trainer/commit/75abfd32), [8c6a426](https://github.com/DLC86/ParaNAM-Trainer/commit/8c6a426)). This is distinct from the existing single-window MR-STFT implementation.
- `FftTrainableFir.h` and `TrainingParameterGroup.h`: independently implemented FFT FIR and reusable parameter packing ([a161159](https://github.com/DLC86/PNAM-Engine/commit/a161159), [34bc826](https://github.com/DLC86/PNAM-Engine/commit/34bc826)).
- `GpuAdamSession.h`: host-side session wrapping the existing MIT gpugrad optimizer ([17d51ee](https://github.com/DLC86/ParaNAM-Trainer/commit/17d51ee)).

The GPL ABI, Bolt-derived Eigen Adam path, CPU conditioner MLP, model control and training orchestration stay in PNAM-Engine. The extracted math retains operation order; compile fixed-order arithmetic with FP contraction disabled for reference parity.

The independently implemented `PnamGradientAccumulator.h` combines normalized microbatch gradients before one optimizer update. It contains no Bolt or nam-cpu-trainer source.

The generic EMA and adaptive gradient norm tracking in `PnamTrainingPolicy.h` are an independent implementation of mathematical training strategies discussed by Popstar. No Popstar, Bolt or nam-cpu-trainer source was copied into these primitives.

The optional Vulkan per-window parameter storage and independent gradient reduction are original extensions to the MIT gpugrad convolution and graph primitives. Shared-weight graphs retain their existing specialization.
