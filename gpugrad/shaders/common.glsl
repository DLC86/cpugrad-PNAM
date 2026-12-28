// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// Shared by the gpugrad kernels. All memory is one storage buffer ("arena"), addressed by float offsets in push
// constants. A span's element (window, col, channel) is at offset + window * windowStride + col * channels + channel.
// Kernels that work per sample run one thread per column, with gl_WorkGroupID.y = window.

#ifdef HALF
#extension GL_EXT_shader_16bit_storage : require
#endif

#define GROUP_SIZE 64
#define MAX_SUBGROUPS 8			// GROUP_SIZE / the smallest supported subgroup size (8)

// A kernel can define LOCAL_SIZE before including this, for a workgroup size other than GROUP_SIZE
#ifndef LOCAL_SIZE
#define LOCAL_SIZE GROUP_SIZE
#endif

layout(local_size_x = LOCAL_SIZE) in;

layout(std430, binding = 0) buffer Arena
{
	float arena[];
};

// Same as writing to arena[]. A kernel that uses the read-only views below, but not Load4() or Store4(), has to write with
// this: on Macs, MoltenVK casts all the views from the first one the kernel mentions (functions here come before main()),
// and Metal won't compile a cast from a restrict view to one that isn't.
void Store(uint offset, float value)
{
	arena[offset] = value;
}

// The arena's memory as vec4s: Load4() and Store4() read and write 4 floats at once, from an offset that is a multiple
// of 4 (kernels have VEC specialization constants for this, which the host sets only when every offset involved is)
layout(std430, binding = 0) buffer Arena4
{
	vec4 arena4[];
};

vec4 Load4(uint offset)
{
	return arena4[offset >> 2];
}

void Store4(uint offset, vec4 value)
{
	arena4[offset >> 2] = value;
}

// Operands of the kernels that read or write activations and layer gradients. In their 16-bit builds (HALF, names
// ending in _h16) each operand has a format, 2 bits of FORMATS: 0 fp32, 1 fp16 (activations), 2 bf16 (gradients, whose
// values are too small for fp16). The offsets of a 16-bit operand are in 16-bit elements. Otherwise they're just the
// plain accesses.
#ifdef HALF
layout(std430, binding = 0) buffer ArenaF16 { float16_t f16Arena[]; };
layout(std430, binding = 0) buffer ArenaF16x4 { f16vec4 f16Arena4[]; };
layout(std430, binding = 0) buffer ArenaU16 { uint16_t u16Arena[]; };
layout(std430, binding = 0) buffer ArenaU16x4 { u16vec4 u16Arena4[]; };

float FromBf16(uint bits) { return uintBitsToFloat(bits << 16); }

uint ToBf16(float value)	// round to nearest, ties to even
{
	const uint bits = floatBitsToUint(value);

	return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

float LoadAs(uint format, uint offset)
{
	if (format == 1)
		return float(f16Arena[offset]);

	if (format == 2)
		return FromBf16(uint(u16Arena[offset]));

	return arena[offset];
}

void StoreAs(uint format, uint offset, float value)
{
	if (format == 1)
		f16Arena[offset] = float16_t(value);
	else if (format == 2)
		u16Arena[offset] = uint16_t(ToBf16(value));
	else
		arena[offset] = value;
}

vec4 Load4As(uint format, uint offset)
{
	if (format == 1)
		return vec4(f16Arena4[offset >> 2]);

	if (format == 2)
	{
		const uvec4 bits = uvec4(u16Arena4[offset >> 2]);

		return vec4(FromBf16(bits.x), FromBf16(bits.y), FromBf16(bits.z), FromBf16(bits.w));
	}

	return arena4[offset >> 2];
}

void Store4As(uint format, uint offset, vec4 value)
{
	if (format == 1)
		f16Arena4[offset >> 2] = f16vec4(value);
	else if (format == 2)
		u16Arena4[offset >> 2] = u16vec4(uvec4(ToBf16(value.x), ToBf16(value.y), ToBf16(value.z), ToBf16(value.w)));
	else
		arena4[offset >> 2] = value;
}
#define FORMAT_CONSTANT(id) layout(constant_id = id) const uint FORMATS = 0;
#define FORMAT(i) ((FORMATS >> (2 * (i))) & 3u)
#else
#define LoadAs(format, offset) arena[offset]
#define StoreAs(format, offset, value) arena[offset] = (value)
#define Load4As(format, offset) Load4(offset)
#define Store4As(format, offset, value) Store4(offset, value)
#define FORMAT_CONSTANT(id)
#endif

// The arena's memory read-only and not aliased: for memory a kernel reads but doesn't write (such as weights and
// tables), so the compiler can treat those reads as constant for the kernel and needn't keep them in order with its
// stores (on AMD, weights every thread reads at the same address then load through the scalar unit; on NVIDIA, the
// read-only cache path). Only for memory no thread of the kernel writes.
layout(std430, binding = 0) readonly restrict buffer ArenaReadOnly
{
	float readOnlyArena[];
};

layout(std430, binding = 0) readonly restrict buffer ArenaReadOnly4
{
	vec4 readOnlyArena4[];
};

float LoadReadOnly(uint offset)
{
	return readOnlyArena[offset];
}

vec4 LoadReadOnly4(uint offset)
{
	return readOnlyArena4[offset >> 2];
}

// The arena's memory as uints, for tables of offsets
layout(std430, binding = 0) readonly buffer ArenaWords
{
	uint arenaWords[];
};

// Read-only data, such as the training data (GpuTrainingContext::SetData())
layout(std430, binding = 1) readonly buffer Data
{
	float data[];
};

// Resident FP16 offsets carry bit 31 and address individual half samples.
// Streamed samples and cached FFT spectra keep their ordinary FP32 addresses.
layout(std430, binding = 1) readonly buffer DataWords
{
	uint dataWords[];
};
#ifdef AUDIO_FORMAT_ID
layout(constant_id = AUDIO_FORMAT_ID) const bool AUDIO_MAY_BE_HALF = true;
#else
const bool AUDIO_MAY_BE_HALF = true;
#endif
float LoadAudio(uint offset)
{
	if (!AUDIO_MAY_BE_HALF || (offset & 0x80000000u) == 0u)
		return data[offset];
	uint index = offset & 0x7fffffffu;
	vec2 values = unpackHalf2x16(dataWords[index >> 1]);
	return values[index & 1u];
}
