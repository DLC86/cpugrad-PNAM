// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// The kernels' SPIR-V, built into the program. The .spv.inc files are made from shaders/*.comp by the build (glslc's
// "-mfmt=num" output: the words as a list of numbers).

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>

namespace gpugrad
{
	struct ShaderCode
	{
		const uint32_t* words;
		size_t numWords;
	};

	namespace spirv
	{
		inline constexpr uint32_t adam_update[] = {
#include "adam_update.spv.inc"
		};

		inline constexpr uint32_t activation_h16[] = {
#include "activation_h16.spv.inc"
		};

		inline constexpr uint32_t conv_forward_h16[] = {
#include "conv_forward_h16.spv.inc"
		};

		inline constexpr uint32_t conv_input_grad_h16[] = {
#include "conv_input_grad_h16.spv.inc"
		};

		inline constexpr uint32_t conv_weight_grad_h16[] = {
#include "conv_weight_grad_h16.spv.inc"
		};

		inline constexpr uint32_t elementwise_h16[] = {
#include "elementwise_h16.spv.inc"
		};

		inline constexpr uint32_t activation[] = {
#include "activation.spv.inc"
		};

		inline constexpr uint32_t conv_forward_packed[] = {
#include "conv_forward_packed.spv.inc"
		};
#if __has_include("conv_forward_coop.spv.inc")
		inline constexpr uint32_t conv_forward_coop[] = {
#include "conv_forward_coop.spv.inc"
		};
#endif
		inline constexpr uint32_t conv_forward[] = {
#include "conv_forward.spv.inc"
		};

		inline constexpr uint32_t conv_input_grad_packed[] = {
#include "conv_input_grad_packed.spv.inc"
		};
#if __has_include("conv_input_grad_coop.spv.inc")
		inline constexpr uint32_t conv_input_grad_coop[] = {
#include "conv_input_grad_coop.spv.inc"
		};
#endif
		inline constexpr uint32_t conv_input_grad[] = {
#include "conv_input_grad.spv.inc"
		};

		inline constexpr uint32_t conv_weight_grad[] = {
#include "conv_weight_grad.spv.inc"
		};

		inline constexpr uint32_t fft_forward[] = {
#include "fft_forward.spv.inc"
		};

		inline constexpr uint32_t fft_inverse[] = {
#include "fft_inverse.spv.inc"
		};

		inline constexpr uint32_t gather_windows_reference[] = {
#include "gather_windows_reference.spv.inc"
		};

		inline constexpr uint32_t gather_windows[] = {
#include "gather_windows.spv.inc"
		};

		inline constexpr uint32_t hyper[] = {
#include "hyper.spv.inc"
		};

		inline constexpr uint32_t mse_loss_reference[] = {
#include "mse_loss_reference.spv.inc"
		};

		inline constexpr uint32_t mse_loss[] = {
#include "mse_loss.spv.inc"
		};
		inline constexpr uint32_t trainable_fir[] = {
#include "trainable_fir.spv.inc"
		};
		inline constexpr uint32_t resident_weights[] = {
#include "resident_weights.spv.inc"
		};
		inline constexpr uint32_t parametric_norm[] = {
#include "parametric_norm.spv.inc"
		};
		inline constexpr uint32_t level_loss[] = {
#include "level_loss.spv.inc"
		};
#include "external_shader_arrays.inc"

		inline constexpr uint32_t waveform_loss_reference[] = {
#include "waveform_loss_reference.spv.inc"
		};

		inline constexpr uint32_t waveform_loss[] = {
#include "waveform_loss.spv.inc"
		};

		inline constexpr uint32_t elementwise[] = {
#include "elementwise.spv.inc"
		};

		inline constexpr uint32_t mrstft_frame[] = {
#include "mrstft_frame.spv.inc"
		};

		inline constexpr uint32_t mrstft_overlap_add[] = {
#include "mrstft_overlap_add.spv.inc"
		};

		inline constexpr uint32_t mrstft_spectra_reference[] = {
#include "mrstft_spectra_reference.spv.inc"
		};

		inline constexpr uint32_t mrstft_spectra[] = {
#include "mrstft_spectra.spv.inc"
		};

		inline constexpr uint32_t mrstft_norms[] = {
#include "mrstft_norms.spv.inc"
		};

		inline constexpr uint32_t mrstft_gradient_reference[] = {
#include "mrstft_gradient_reference.spv.inc"
		};

		inline constexpr uint32_t mrstft_gradient[] = {
#include "mrstft_gradient.spv.inc"
		};

		inline constexpr uint32_t reduce_partials[] = {
#include "reduce_partials.spv.inc"
		};
	}

	inline ShaderCode GetShaderCode(const std::string& name)
	{
#define GPUGRAD_SHADER(shader) if (name == #shader) return { spirv::shader, std::size(spirv::shader) };

		GPUGRAD_SHADER(activation_h16)
		GPUGRAD_SHADER(adam_update)
		GPUGRAD_SHADER(conv_forward_h16)
		GPUGRAD_SHADER(conv_input_grad_h16)
		GPUGRAD_SHADER(conv_weight_grad_h16)
		GPUGRAD_SHADER(elementwise_h16)
		GPUGRAD_SHADER(activation)
		GPUGRAD_SHADER(conv_forward)
#if __has_include("conv_forward_coop.spv.inc")
		GPUGRAD_SHADER(conv_forward_coop)
#endif
		GPUGRAD_SHADER(conv_forward_packed)
		GPUGRAD_SHADER(conv_input_grad)
#if __has_include("conv_input_grad_coop.spv.inc")
		GPUGRAD_SHADER(conv_input_grad_coop)
#endif
		GPUGRAD_SHADER(conv_input_grad_packed)
		GPUGRAD_SHADER(conv_weight_grad)
		GPUGRAD_SHADER(elementwise)
		GPUGRAD_SHADER(fft_forward)
		GPUGRAD_SHADER(fft_inverse)
		GPUGRAD_SHADER(gather_windows)
		GPUGRAD_SHADER(gather_windows_reference)
		GPUGRAD_SHADER(hyper)
		GPUGRAD_SHADER(mse_loss)
		GPUGRAD_SHADER(mse_loss_reference)
		GPUGRAD_SHADER(waveform_loss)
		GPUGRAD_SHADER(waveform_loss_reference)
		GPUGRAD_SHADER(level_loss)
#include "external_shader_lookup.inc"
		GPUGRAD_SHADER(parametric_norm)
		GPUGRAD_SHADER(resident_weights)
		GPUGRAD_SHADER(trainable_fir)
		GPUGRAD_SHADER(mrstft_frame)
		GPUGRAD_SHADER(mrstft_overlap_add)
		GPUGRAD_SHADER(mrstft_spectra)
		GPUGRAD_SHADER(mrstft_spectra_reference)
		GPUGRAD_SHADER(mrstft_norms)
		GPUGRAD_SHADER(mrstft_gradient)
		GPUGRAD_SHADER(mrstft_gradient_reference)
		GPUGRAD_SHADER(reduce_partials)

#undef GPUGRAD_SHADER

		throw std::runtime_error("No GPU kernel named " + name);
	}
}
