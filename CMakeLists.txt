cmake_minimum_required(VERSION 3.16)
project(fork_join_splat LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SPLAT_NATIVE "Tune for the build machine (-march=native / -mcpu=native)" ON)

find_package(Threads REQUIRED)
include(CheckCXXCompilerFlag)

# ---------------------------------------------------------------------------
# Shared flags + per-element math (project_one, eval_sh, blend_pixel, I/O).
# seq and par BOTH link this, so their floating-point results can match exactly.
# -ffp-contract=off: no FMA fusion, so seq and par round the same way on one machine.
# It does not make different machines agree: std::exp comes from each system's libm (SPEC.md).
# Never add -ffast-math here (SPEC rule).
# ---------------------------------------------------------------------------
add_library(splat_common INTERFACE)
target_include_directories(splat_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(splat_common INTERFACE -Wall -Wextra -ffp-contract=off -fno-fast-math)

if(SPLAT_NATIVE)
  check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
  check_cxx_compiler_flag(-mcpu=native  HAS_MCPU_NATIVE)
  if(HAS_MARCH_NATIVE)
    target_compile_options(splat_common INTERFACE -march=native)
  elseif(HAS_MCPU_NATIVE)
    target_compile_options(splat_common INTERFACE -mcpu=native)
  endif()
endif()

# ---------------------------------------------------------------------------
# ParlayLib (header-only, vendored in third_party/). Only render_par and render_orbit link it:
# the sequential baseline must stay an independent std::sort implementation.
# ---------------------------------------------------------------------------
add_library(parlay INTERFACE)
target_include_directories(parlay SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/parlaylib/include)
target_link_libraries(parlay INTERFACE Threads::Threads)

# stb_image_write (single header, vendored in third_party/). Used only for the PNG preview.
add_library(stb INTERFACE)
target_include_directories(stb SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb/include)

# I/O shared by both renderers: scene, cameras, CLI, image files.
# None of it is timed as part of rendering.
add_library(splat_io STATIC
  src/common/ply.cpp
  src/common/camera.cpp
  src/common/image_io.cpp
  src/common/cli.cpp)
target_link_libraries(splat_io PUBLIC splat_common PRIVATE stb)

add_executable(render_seq src/seq/main.cpp)
target_link_libraries(render_seq PRIVATE splat_io)

# The ParlayLib pipeline (variant a), shared by render_par and render_orbit.
add_library(splat_par STATIC src/par/render.cpp)
target_include_directories(splat_par PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(splat_par PUBLIC splat_io parlay)

add_executable(render_par src/par/main.cpp)
target_link_libraries(render_par PRIVATE splat_par splat_io parlay)

# 360-degree orbit fitted to cameras.json, one PNG per frame (scripts/make_video.sh -> mp4).
add_executable(render_orbit src/orbit/main.cpp)
target_link_libraries(render_orbit PRIVATE splat_par splat_io parlay)

add_executable(check tools/check.cpp)
target_link_libraries(check PRIVATE splat_io)
