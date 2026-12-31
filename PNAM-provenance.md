<!--
SPDX-FileCopyrightText: 2026 DLC86 contributors
SPDX-License-Identifier: MIT
-->

# ParaNAM additions

The MIT license applies to the ParaNAM additions in this tree, including the AMX helper, direct causal FIR, generic resident parameter/gradient operations, A2 model topology, and GPU conditioner. The A2 topology is based on the MIT ParaNAM model definition at [f1fc317e](https://github.com/DLC86/ParaNAM-Trainer/tree/f1fc317e).

The repository maintainer confirmed permission from IllusionFpv to distribute the adapted HyperA2 Vulkan shader (`gpugrad/shaders/hyper.comp`) under MIT, including the earlier shader contribution [f10c0ff1](https://github.com/DLC86/ParaNAM-Trainer/commit/f10c0ff1). Existing upstream copyright notices are retained. The maintainer has also authorized MIT distribution of the current fused RMS level-loss implementation introduced in [3682662d](https://github.com/DLC86/cpugrad-PNAM/commit/3682662d). It applies the same RMS loss mathematical objective as the earlier ParaNAM Vulkan shader ([170a04b9](https://github.com/DLC86/ParaNAM-Trainer/commit/170a04b9)), using gpugrad's distinct buffer layout and direct gradient accumulation. The earlier shader itself retains its original license.
