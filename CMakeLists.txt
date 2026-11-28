cmake_minimum_required(VERSION 3.24)
project(glass LANGUAGES CXX)

option(GLASS_BUILD_CUDA "Build optional CUDA extension" OFF)
option(GLASS_BUILD_PYTHON_CUDA "Build native Python CUDA module" OFF)
option(GLASS_BUILD_WBPP_CUDA "Build independent WBPP parity CUDA primitives" OFF)
option(GLASS_WBPP_PER_THREAD_COMPUTE "Enable budgeted independent WBPP preparation streams" OFF)
set(GLASS_CUDA_RUNTIME_LIBRARY "Shared" CACHE STRING "CUDA runtime linkage for the native module")
set_property(CACHE GLASS_CUDA_RUNTIME_LIBRARY PROPERTY STRINGS Shared Static)
option(GLASS_CUDA_ALLOW_UNSUPPORTED_COMPILER "Pass --allow-unsupported-compiler to NVCC" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerWarnings)

if(GLASS_BUILD_CUDA OR GLASS_BUILD_PYTHON_CUDA OR GLASS_BUILD_WBPP_CUDA)
  enable_language(CUDA)
endif()

if(GLASS_BUILD_WBPP_CUDA)
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  find_package(CUDAToolkit REQUIRED)
  pybind11_add_module(_glass_wbpp_native MODULE
    cpp/src/wbpp_parity_bindings.cpp
    cpp/cuda/wbpp_parity_kernels.cu
    cpp/src/wbpp_psf_bindings.cpp
    cpp/cuda/wbpp_psf_kernels.cu
    cpp/src/wbpp_cosmetic_bindings.cpp
    cpp/cuda/wbpp_cosmetic_kernels.cu
    cpp/src/wbpp_calibration_extensions_bindings.cpp
    cpp/cuda/wbpp_calibration_extensions_kernels.cu
    cpp/src/wbpp_dark_optimization_bindings.cpp
    cpp/cuda/wbpp_dark_optimization_kernels.cu
    cpp/src/wbpp_cosmetic_template_bindings.cpp
    cpp/cuda/wbpp_cosmetic_template_kernels.cu
    cpp/src/wbpp_linear_pattern_bindings.cpp
    cpp/cuda/wbpp_linear_pattern_kernels.cu
    cpp/src/wbpp_large_scale_rejection_bindings.cpp
    cpp/cuda/wbpp_large_scale_rejection_kernels.cu
    cpp/src/wbpp_drizzle_integration_bindings.cpp
    cpp/cuda/wbpp_drizzle_integration_kernels.cu
    cpp/src/wbpp_fast_integration_bindings.cpp
    cpp/cuda/wbpp_fast_integration_kernels.cu
    cpp/src/wbpp_fast_registration_bindings.cpp
    cpp/cuda/wbpp_fast_registration_kernels.cu
    cpp/src/wbpp_ln_estimator_bindings.cpp
    cpp/cuda/wbpp_ln_estimator_kernels.cu
    cpp/src/wbpp_star_detector_bindings.cpp
    cpp/cuda/wbpp_star_detector_kernels.cu
    cpp/src/wbpp_masters_bindings.cpp
    cpp/cuda/wbpp_masters_kernels.cu
    cpp/src/wbpp_registration_bindings.cpp
    cpp/cuda/wbpp_registration_kernels.cu
    cpp/src/wbpp_warp_bindings.cpp
    cpp/cuda/wbpp_warp_kernels.cu
    cpp/src/wbpp_warp_grid_bindings.cpp
    cpp/cuda/wbpp_warp_grid_kernels.cu
    cpp/src/wbpp_final_integration_bindings.cpp
    cpp/cuda/wbpp_final_integration_kernels.cu
    cpp/src/wbpp_final_integration_expanded_bindings.cpp
    cpp/src/wbpp_final_input_cache.cpp
    cpp/src/wbpp_device_tensor.cpp
    cpp/src/wbpp_measurement_workspace.cpp
    cpp/cuda/wbpp_final_integration_expanded_kernels.cu
    cpp/src/wbpp_measurement_bindings.cpp
    cpp/cuda/wbpp_measurement_kernels.cu
  )
  target_include_directories(_glass_wbpp_native PRIVATE cpp/include)
  if(GLASS_CUDA_RUNTIME_LIBRARY STREQUAL "Static")
    target_link_libraries(_glass_wbpp_native PRIVATE CUDA::cudart_static)
  else()
    target_link_libraries(_glass_wbpp_native PRIVATE CUDA::cudart)
  endif()
  target_compile_features(_glass_wbpp_native PRIVATE cxx_std_17)
  set_target_properties(_glass_wbpp_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src"
    CUDA_RUNTIME_LIBRARY "${GLASS_CUDA_RUNTIME_LIBRARY}"
    CUDA_SEPARABLE_COMPILATION OFF
  )
  # The reference algorithms use double precision with separate operations.
  target_compile_options(_glass_wbpp_native PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/fp:strict>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:preprocessor>
  )
  if(GLASS_WBPP_PER_THREAD_COMPUTE)
    target_compile_definitions(_glass_wbpp_native PRIVATE
      CUDA_API_PER_THREAD_DEFAULT_STREAM=1 GLASS_WBPP_PER_THREAD_COMPUTE=1)
    target_compile_options(_glass_wbpp_native PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
  endif()
  if(GLASS_CUDA_ALLOW_UNSUPPORTED_COMPILER)
    target_compile_options(_glass_wbpp_native PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--allow-unsupported-compiler>
    )
  endif()
  glass_enable_warnings(_glass_wbpp_native)
endif()

if(GLASS_BUILD_CUDA)
  add_subdirectory(cpp)
endif()

if(GLASS_BUILD_PYTHON_CUDA)
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  find_package(CUDAToolkit REQUIRED)

  pybind11_add_module(_glass_cuda_native MODULE
    cpp/src/native_bindings.cpp
    cpp/cuda/smoke_add_kernels.cu
    cpp/cuda/calibration_kernels.cu
    cpp/cuda/master_frame_kernels.cu
    cpp/cuda/warp_kernels.cu
    cpp/cuda/local_norm_kernels.cu
    cpp/cuda/integration_kernels.cu
    cpp/cuda/star_detect_kernels.cu
    cpp/cuda/registration_kernels.cu
  )
  target_include_directories(_glass_cuda_native PRIVATE cpp/include)
  target_link_libraries(_glass_cuda_native PRIVATE CUDA::cudart)
  target_compile_features(_glass_cuda_native PRIVATE cxx_std_17)
  set_target_properties(_glass_cuda_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src"
    CUDA_RUNTIME_LIBRARY "${GLASS_CUDA_RUNTIME_LIBRARY}"
    CUDA_SEPARABLE_COMPILATION OFF
  )
  if(GLASS_CUDA_ALLOW_UNSUPPORTED_COMPILER)
    target_compile_options(_glass_cuda_native PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--allow-unsupported-compiler>
    )
  endif()
  glass_enable_warnings(_glass_cuda_native)
endif()
