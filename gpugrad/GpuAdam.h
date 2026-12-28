// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "GpuContext.h"

namespace gpugrad
{
	// Device-side Adam/AdamW for the context's registered gradient blocks.
	// Construct after the model has registered all its parameters. Reserve
	// StateFloats() arena words in addition to the model's normal requirement.
	// Record after Backward(), before Submit(). Do not mark the host parameter
	// copy changed between steps unless replacing the device weights. Upload
	// initial weights in a separate Begin()/Submit() before recording a step
	// that will be resubmitted. Otherwise the recording would re-upload them.
	class GpuAdam
	{
	public:
		static size_t StateFloats(const std::vector<GradientBlock>& blocks)
		{
			size_t n = 16; // settings, including alignment
			for (const auto& b : blocks) n += (2 * b.weights.count + 15) & ~size_t(15);
			return n;
		}

		explicit GpuAdam(GpuTrainingContext& context) : context(context)
		{
			auto& arena = context.GetBufferArena();
			settingsOffset = arena.Allocate(16);
			for (const auto& block : context.GetGradientBlocks())
			{
				if (block.weights.count != block.dWeights.count ||
				    block.weights.count > std::numeric_limits<uint32_t>::max())
					throw std::invalid_argument("Invalid GPU Adam gradient block");
				const uint32_t offset = arena.Allocate(2 * block.weights.count);
				blocks.push_back({ block, offset });
				std::vector<float> zero(2 * block.weights.count, 0.f);
				context.UploadNow(offset, zero.data(), zero.size());
			}
		}

		// timestep is one-based. Updating it only changes the upload's host
		// staging words, so an otherwise identical command can be resubmitted.
		void SetStep(size_t timestep, float learningRate, float scale = 1.f,
			float decay = 0.f, float beta1 = .9f, float beta2 = .999f, float epsilon = 1e-8f,
            bool decoupled = true)
		{
			if (!timestep || !(beta1 >= 0.f && beta1 < 1.f) ||
			    !(beta2 >= 0.f && beta2 < 1.f) || !(epsilon > 0.f))
				throw std::invalid_argument("Invalid GPU Adam settings");
			settings = { learningRate, beta1, beta2, epsilon, decay, scale,
				1.f - float(std::pow(beta1, timestep)), 1.f - float(std::pow(beta2, timestep)), decoupled ? 1.f : 0.f };
			context.SetHostWords(settingsOffset, settings.data(), settings.size());
			configured = true;
		}

		// Per-block scales may change with independent learning-rate schedules.
		// Keep the base learning rate in SetStep() and update these before Record().
		void SetLearningRateScales(std::span<const float> scales)
		{
			if (scales.size() != blocks.size())
				throw std::invalid_argument("Invalid GPU Adam learning-rate scale count");
			for (size_t i = 0; i < scales.size(); ++i)
			{
				if (!std::isfinite(scales[i]) || scales[i] < 0.f)
					throw std::invalid_argument("Invalid GPU Adam learning-rate scale");
				blocks[i].block.learningRateScale = scales[i];
			}
		}

		void Record()
		{
			if (!configured) throw std::logic_error("GPU Adam needs SetStep()");
			context.RecordReduceGradients();
			context.RecordUpload(settingsOffset, settings.data(), settings.size());
			for (const auto& entry : blocks)
			{
				const auto& b = entry.block;
				if (!b.weights.count) continue;
				struct { uint32_t weights, gradients, firstMoment, secondMoment, count, settings;
					float learningRateScale; } push = {
					b.weights.offset, b.dWeights.offset, entry.offset,
					entry.offset + uint32_t(b.weights.count), uint32_t(b.weights.count), settingsOffset,
					b.learningRateScale };
				context.Dispatch("adam_update", { 0 }, push, NumGroups(b.weights.count), 1);
			}
		}

		// Backward accumulates into the gradient blocks. Clear them on the GPU
		// without invalidating the device-resident weights or the recording.
		void RecordZeroGradients()
		{
			for (const auto& entry : blocks)
			{
				const auto& b = entry.block;
				if (!b.weights.count) continue;
				struct { uint32_t weights, gradients, firstMoment, secondMoment, count, settings;
					float learningRateScale; } push = {
					b.weights.offset, b.dWeights.offset, entry.offset,
					entry.offset + uint32_t(b.weights.count), uint32_t(b.weights.count), settingsOffset,
					b.learningRateScale };
				context.Dispatch("adam_update", { 1 }, push, NumGroups(b.weights.count), 1);
			}
		}

		// A checkpoint stores [first, second] moments for each block. These
		// operations must be called between submissions, or within a recording
		// respectively. ReadState() is valid after the download has completed.
		void SetState(size_t index, std::span<const float> moments)
		{
			const auto& b = blocks.at(index);
			if (moments.size() != 2 * b.block.weights.count)
				throw std::invalid_argument("Invalid GPU Adam state size");
			context.UploadNow(b.offset, moments.data(), moments.size());
		}

		void RecordStateDownload()
		{
			for (const auto& b : blocks) context.RecordDownload(b.offset, 2 * b.block.weights.count);
		}

		std::vector<float> ReadState(size_t index)
		{
			const auto& b = blocks.at(index);
			std::vector<float> result(2 * b.block.weights.count);
			context.GetHostWords(b.offset, result.data(), result.size());
			return result;
		}

	private:
		struct Block { GradientBlock block; uint32_t offset; };
		GpuTrainingContext& context;
		std::vector<Block> blocks;
		std::array<float, 9> settings{};
		uint32_t settingsOffset = 0;
		bool configured = false;
	};
}
