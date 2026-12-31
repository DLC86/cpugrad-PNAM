# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.19)

set(CMAKE_CXX_STANDARD 20)

project(cpugrad VERSION 0.0.1)

# Only by default when cpugrad is built on its own, not as part of another project
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
	set(CPUGRAD_TOP_LEVEL ON)
else()
	set(CPUGRAD_TOP_LEVEL OFF)
endif()

option(CPUGRAD_BUILD_TESTS "Build the cpugrad test programs" ${CPUGRAD_TOP_LEVEL})

set(BUILD_NAMCORE OFF CACHE BOOL "") 
set(BUILD_RTNEURAL OFF CACHE BOOL "") 

add_subdirectory(deps/NeuralAudio NeuralAudio)

set(SOURCES
	cpugrad/ModelTrainer.h
	cpugrad/BackpropModel.h
	cpugrad/Activation.h
	cpugrad/ConditionerActivation.h
	cpugrad/PnamChecks.h
	cpugrad/PnamWaveformLoss.h
	cpugrad/PnamAdam.h
	cpugrad/PnamBatchMrStft.h
	cpugrad/FftTrainableFir.h
	cpugrad/TrainingParameterGroup.h
	cpugrad/Dense.h
	cpugrad/Conv1D.h
	cpugrad/CpuBackend.h
	cpugrad/Graph.h
	cpugrad/GraphStep.h
	cpugrad/GraphFusion.h
	cpugrad/GraphPlan.h
	cpugrad/GraphOps.h
	cpugrad/GraphModel.h
	cpugrad/GraphCpu.h
	cpugrad/FftConv1D.h
	cpugrad/ImpulseResponse.h
	cpugrad/DirectTrainableFir.h
	cpugrad/PnamA2.h
	cpugrad/PaddedWeights.h
	cpugrad/OuterProduct.h
	cpugrad/Loss.h
	cpugrad/MrStft.h
	cpugrad/Dataset.h
	cpugrad/Optimizer.h
	cpugrad/BatchBuffer.h
	cpugrad/Platform.h
	cpugrad/WorkerPool.h)

# Header-only
add_library(cpugrad INTERFACE ${SOURCES})
target_compile_features(cpugrad INTERFACE cxx_std_20)

# cpugrad's own folder has to come first: NeuralAudio has headers with the same names (Dense.h, Conv1D.h, Activation.h)
target_include_directories(cpugrad INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/cpugrad ${CMAKE_CURRENT_SOURCE_DIR}/deps/NeuralAudio/NeuralAudio)

# AudioDsp, for FFTs, comes with NeuralAudio
target_link_libraries(cpugrad INTERFACE NeuralAudio)

source_group(cpugrad FILES ${SOURCES})

# gpugrad: the GPU (Vulkan) backend. Needs the Vulkan SDK (glslc, to compile the kernels, which are built into the
# program). AUTO builds it when the SDK is found (on Windows, with the VULKAN_SDK environment variable set); ON makes a
# missing SDK an error. Whether it was built: if (TARGET gpugrad).
#
# macOS: Vulkan runs on MoltenVK, from LunarG's macOS Vulkan SDK. Before configuring, run the SDK's setup-env.sh (it
# sets VULKAN_SDK and puts glslc on the path). At run time the program uses libMoltenVK.dylib from its own folder if it's
# there (copy it from the SDK's lib folder to ship it), otherwise an installed Vulkan loader or MoltenVK (see
# gpugrad/GpuVulkan.h).
set(CPUGRAD_GPU AUTO CACHE STRING "Build gpugrad, the Vulkan GPU backend: AUTO (when the Vulkan SDK is found), ON or OFF")
set_property(CACHE CPUGRAD_GPU PROPERTY STRINGS AUTO ON OFF)

set(GPUGRAD_BUILD OFF)

if (CPUGRAD_GPU STREQUAL "AUTO")
	find_package(Vulkan QUIET COMPONENTS glslc)

	if (Vulkan_FOUND)
		set(GPUGRAD_BUILD ON)

		message(STATUS "cpugrad: Vulkan SDK found, building the GPU backend")
	else()
		message(STATUS "cpugrad: no Vulkan SDK (with glslc) found, building without the GPU backend")
	endif()
elseif (CPUGRAD_GPU)
	find_package(Vulkan REQUIRED COMPONENTS glslc)

	set(GPUGRAD_BUILD ON)
endif()

if (GPUGRAD_BUILD)

	set(GPUGRAD_SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/gpugrad/shaders)
	set(GPUGRAD_SPIRV_DIR ${CMAKE_CURRENT_BINARY_DIR}/gpugrad-spirv)
	set(GPUGRAD_SHADERS activation adam_update conv_forward conv_input_grad conv_weight_grad elementwise fft_forward fft_inverse gather_windows hyper mse_loss waveform_loss level_loss parametric_norm resident_weights trainable_fir mrstft_frame mrstft_overlap_add mrstft_spectra mrstft_norms mrstft_gradient reduce_partials)

	file(MAKE_DIRECTORY ${GPUGRAD_SPIRV_DIR})

	set(GPUGRAD_SPIRV)

	# Conventional convolutions use the exact upstream sources and common ABI.
	# Packed/cooperative variants below retain the independently optimized shaders.
	foreach(shader IN LISTS GPUGRAD_SHADERS)
		set(source ${GPUGRAD_SHADER_DIR}/${shader}.comp)
		set(shader_includes -I ${GPUGRAD_SHADER_DIR})
		if(shader STREQUAL "conv_forward" OR shader STREQUAL "conv_input_grad")
			set(source ${GPUGRAD_SHADER_DIR}/reference/${shader}.comp)
			set(shader_includes -I ${GPUGRAD_SHADER_DIR}/reference -I ${GPUGRAD_SHADER_DIR})
		endif()
		set(output ${GPUGRAD_SPIRV_DIR}/${shader}.spv.inc)

		add_custom_command(
			OUTPUT ${output}
			COMMAND ${Vulkan_GLSLC_EXECUTABLE} --target-env=vulkan1.2 -O -mfmt=num ${shader_includes} -o ${output} ${source}
			DEPENDS ${source} ${GPUGRAD_SHADER_DIR}/reference/common.glsl ${GPUGRAD_SHADER_DIR}/common.glsl ${GPUGRAD_SHADER_DIR}/weights.glsl ${GPUGRAD_SHADER_DIR}/fft.glsl
			COMMENT "Compiling ${shader}.comp")

		list(APPEND GPUGRAD_SPIRV ${output})
	endforeach()

	# Unmodified upstream resident-FP32 kernels, with the original compact offset ABI.
	foreach(shader IN ITEMS gather_windows mse_loss waveform_loss mrstft_spectra mrstft_gradient)
		set(source ${GPUGRAD_SHADER_DIR}/reference/${shader}.comp)
		set(output ${GPUGRAD_SPIRV_DIR}/${shader}_reference.spv.inc)
		add_custom_command(
			OUTPUT ${output}
			COMMAND ${Vulkan_GLSLC_EXECUTABLE} --target-env=vulkan1.2 -O -mfmt=num -I ${GPUGRAD_SHADER_DIR}/reference -I ${GPUGRAD_SHADER_DIR} -o ${output} ${source}
			DEPENDS ${source} ${GPUGRAD_SHADER_DIR}/reference/common.glsl ${GPUGRAD_SHADER_DIR}/fft.glsl
			COMMENT "Compiling upstream ${shader}.comp")
		list(APPEND GPUGRAD_SPIRV ${output})
	endforeach()

	# 16-bit builds of the kernels that read or write activations and layer gradients (GpuTrainingContext::SetHalfMemory())
	foreach(shader IN ITEMS activation conv_forward conv_input_grad conv_weight_grad elementwise)
		set(source ${GPUGRAD_SHADER_DIR}/${shader}.comp)
		set(shader_includes -I ${GPUGRAD_SHADER_DIR})
		if(shader STREQUAL "conv_forward" OR shader STREQUAL "conv_input_grad")
			set(source ${GPUGRAD_SHADER_DIR}/reference/${shader}.comp)
			set(shader_includes -I ${GPUGRAD_SHADER_DIR}/reference -I ${GPUGRAD_SHADER_DIR})
		endif()
		set(output ${GPUGRAD_SPIRV_DIR}/${shader}_h16.spv.inc)

		add_custom_command(
			OUTPUT ${output}
			COMMAND ${Vulkan_GLSLC_EXECUTABLE} --target-env=vulkan1.2 -O -mfmt=num -DHALF ${shader_includes} -o ${output} ${source}
			DEPENDS ${source} ${GPUGRAD_SHADER_DIR}/reference/common.glsl ${GPUGRAD_SHADER_DIR}/common.glsl ${GPUGRAD_SHADER_DIR}/weights.glsl
			COMMENT "Compiling ${shader}.comp (16-bit)")

		list(APPEND GPUGRAD_SPIRV ${output})
	endforeach()

	foreach(shader IN ITEMS conv_forward conv_input_grad)
		set(source ${GPUGRAD_SHADER_DIR}/${shader}.comp)
		set(output ${GPUGRAD_SPIRV_DIR}/${shader}_packed.spv.inc)
		add_custom_command(
			OUTPUT ${output}
			COMMAND ${Vulkan_GLSLC_EXECUTABLE} --target-env=vulkan1.2 -O -mfmt=num -DHALF -DPACKED -I ${GPUGRAD_SHADER_DIR} -o ${output} ${source}
			DEPENDS ${source} ${GPUGRAD_SHADER_DIR}/common.glsl ${GPUGRAD_SHADER_DIR}/weights.glsl
			COMMENT "Compiling ${shader}.comp (packed FP16)")
		list(APPEND GPUGRAD_SPIRV ${output})
	endforeach()
	# The conventional backend can still build with older Vulkan SDKs.
	execute_process(
		COMMAND ${Vulkan_GLSLC_EXECUTABLE} --target-env=vulkan1.2 -DHALF -DCOOPERATIVE
			-I ${GPUGRAD_SHADER_DIR} -o ${GPUGRAD_SPIRV_DIR}/coop-probe.spv
			${GPUGRAD_SHADER_DIR}/conv_forward.comp
		RESULT_VARIABLE coop_compiler
		OUTPUT_QUIET ERROR_QUIET)
	if(coop_compiler STREQUAL "0")
		foreach(shader IN ITEMS conv_forward conv_input_grad)
			set(source ${GPUGRAD_SHADER_DIR}/${shader}.comp)
			set(output ${GPUGRAD_SPIRV_DIR}/${shader}_coop.spv.inc)
			add_custom_command(
				OUTPUT ${output}
				COMMAND ${Vulkan_GLSLC_EXECUTABLE} --target-env=vulkan1.2 -O -mfmt=num -DHALF -DCOOPERATIVE -I ${GPUGRAD_SHADER_DIR} -o ${output} ${source}
				DEPENDS ${source} ${GPUGRAD_SHADER_DIR}/common.glsl ${GPUGRAD_SHADER_DIR}/weights.glsl
				COMMENT "Compiling ${shader}.comp (cooperative matrix)")
			list(APPEND GPUGRAD_SPIRV ${output})
		endforeach()
	else()
		file(REMOVE ${GPUGRAD_SPIRV_DIR}/conv_forward_coop.spv.inc
			${GPUGRAD_SPIRV_DIR}/conv_input_grad_coop.spv.inc)
	endif()

	# Optional application-owned shader extensions. cpugrad does not ship their
	# sources or binary words by default; the consumer supplies explicit paths.
	set(CPUGRAD_EXTERNAL_SHADERS "" CACHE STRING "Additional compute shader source paths")
	file(WRITE ${GPUGRAD_SPIRV_DIR}/external_shader_arrays.inc "")
	file(WRITE ${GPUGRAD_SPIRV_DIR}/external_shader_lookup.inc "")
	set(external_names "")
	foreach(source IN LISTS CPUGRAD_EXTERNAL_SHADERS)
		get_filename_component(source "${source}" ABSOLUTE)
		get_filename_component(shader "${source}" NAME_WE)
		if(NOT EXISTS "${source}" OR NOT shader MATCHES "^[A-Za-z_][A-Za-z0-9_]*$" OR shader IN_LIST GPUGRAD_SHADERS OR shader IN_LIST external_names)
			message(FATAL_ERROR "Invalid or duplicate external gpugrad shader: ${source}")
		endif()
		list(APPEND external_names "${shader}")
		set(output ${GPUGRAD_SPIRV_DIR}/external_${shader}.spv.inc)
		add_custom_command(
			OUTPUT ${output}
			COMMAND ${Vulkan_GLSLC_EXECUTABLE} --target-env=vulkan1.2 -O -mfmt=num -I ${GPUGRAD_SHADER_DIR} -o ${output} ${source}
			DEPENDS ${source} ${GPUGRAD_SHADER_DIR}/common.glsl ${GPUGRAD_SHADER_DIR}/weights.glsl ${GPUGRAD_SHADER_DIR}/fft.glsl
			COMMENT "Compiling application shader ${shader}.comp")
		list(APPEND GPUGRAD_SPIRV ${output})
		file(APPEND ${GPUGRAD_SPIRV_DIR}/external_shader_arrays.inc "inline constexpr uint32_t external_${shader}[] = {\n#include \"external_${shader}.spv.inc\"\n};\n")
		file(APPEND ${GPUGRAD_SPIRV_DIR}/external_shader_lookup.inc "if (name == \"${shader}\") return {spirv::external_${shader}, std::size(spirv::external_${shader})};\n")
	endforeach()

	add_custom_target(gpugrad-shaders DEPENDS ${GPUGRAD_SPIRV})

	set(GPUGRAD_SOURCES
		gpugrad/GpuVulkan.h
		gpugrad/GpuDevice.h
		gpugrad/GpuShaders.h
		gpugrad/GpuPipelines.h
		gpugrad/GpuSpan.h
		gpugrad/GpuArena.h
		gpugrad/GpuAdam.h
		gpugrad/GpuAdamSession.h
		gpugrad/GpuConditioner.h
		gpugrad/GpuContext.h
		gpugrad/GpuOps.h
		gpugrad/GpuModel.h
		gpugrad/GpuConvKernels.h
		gpugrad/GpuConv1D.h
		gpugrad/GpuDense.h
		gpugrad/GpuActivation.h
		gpugrad/GpuBackend.h
		gpugrad/GpuGraph.h
		gpugrad/GpuMrStft.h
		gpugrad/GpuMiniBatchTrainer.h)

	# Header-only, like cpugrad
	add_library(gpugrad INTERFACE ${GPUGRAD_SOURCES})
	add_dependencies(gpugrad gpugrad-shaders)
	target_include_directories(gpugrad INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/gpugrad ${CMAKE_CURRENT_SOURCE_DIR}/cpugrad ${GPUGRAD_SPIRV_DIR})
	target_link_libraries(gpugrad INTERFACE cpugrad)

	# The Vulkan loader is only needed when the GPU is first used, so a program built with gpugrad still starts (and
	# trains on the CPU) on a machine without one: GpuDevice loads it first (LoadVulkan, in GpuVulkan.h), and throws if
	# it's missing. Windows delay-loads it; Linux and macOS open it at run time (dlopen), so it isn't linked at all.
	if ((CMAKE_SYSTEM_NAME STREQUAL "Linux") OR APPLE)
		target_include_directories(gpugrad INTERFACE ${Vulkan_INCLUDE_DIRS})
		target_link_libraries(gpugrad INTERFACE ${CMAKE_DL_LIBS})
	else()
		target_link_libraries(gpugrad INTERFACE Vulkan::Vulkan)
	endif()

	if (MSVC)
		target_link_options(gpugrad INTERFACE /DELAYLOAD:vulkan-1.dll)
		target_link_libraries(gpugrad INTERFACE delayimp)
	endif()

	source_group(gpugrad FILES ${GPUGRAD_SOURCES})
endif()

if (CPUGRAD_BUILD_TESTS)
	enable_testing()
	add_subdirectory(cpugrad-test cpugrad-test)
endif()
