# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

cmake_minimum_required(VERSION 3.24)
project(ps5_mariachii LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MARIACHII_PUBLIC_BUILD "Build with distribution defaults and compile sibling libraries from source" OFF)
option(MARIACHII_TESTER_BUILD "Enable closed dev-tester telemetry & bug-report pipeline" OFF)
set(MARIACHII_TESTER_REQUIRED_HOST "" CACHE STRING
    "Optional compile-time required hostname for tester.ini server_url (empty = unpinned)")
if(MARIACHII_PUBLIC_BUILD)
    set(MARIACHII_TESTER_BUILD OFF CACHE BOOL "Disabled in public builds" FORCE)
    set(MARIACHII_TESTER_REQUIRED_HOST "" CACHE STRING "Disabled in public builds" FORCE)
endif()
option(MARIACHII_PS5_SAMPLE "Keep frame pointers for PC sampling" OFF)
set(MARIACHII_PGO_MODE "off" CACHE STRING "PGO mode: off, gen, or use")
set(MARIACHII_PGO_PROFILE "" CACHE FILEPATH "Path to merged .profdata file when MARIACHII_PGO_MODE=use")

set(PS5_VULKAN_DIR "${CMAKE_SOURCE_DIR}/../PS5_Vulkan" CACHE PATH "Path to PS5_Vulkan repo")
set(PS5_PAYLOAD_SDK "$ENV{PS5_PAYLOAD_SDK}" CACHE PATH "Path to PS5 Payload SDK")
set(MARIACHII_RADV_DIR "" CACHE PATH "Path to RADV release directory (lib/libvulkan_radeon.ps5.a + include/)")

if(NOT MARIACHII_RADV_DIR)
    if(EXISTS "${CMAKE_SOURCE_DIR}/build/deps/radv-release/lib/libvulkan_radeon.ps5.a")
        set(MARIACHII_RADV_DIR "${CMAKE_SOURCE_DIR}/build/deps/radv-release")
    elseif(EXISTS "${CMAKE_SOURCE_DIR}/.deps/radv-release/lib/libvulkan_radeon.ps5.a")
        set(MARIACHII_RADV_DIR "${CMAKE_SOURCE_DIR}/.deps/radv-release")
    elseif(EXISTS "${CMAKE_SOURCE_DIR}/../PS5_Mariachii_deps/radv-release/lib/libvulkan_radeon.ps5.a")
        set(MARIACHII_RADV_DIR "${CMAKE_SOURCE_DIR}/../PS5_Mariachii_deps/radv-release")
    endif()
endif()

set(MARIACHII_RADV_ARCHIVE "${MARIACHII_RADV_DIR}/lib/libvulkan_radeon.ps5.a" CACHE FILEPATH "Path to RADV static archive")
set(_mariachii_dev_deps "${CMAKE_SOURCE_DIR}/../PS5_Mariachii_deps")
if(EXISTS "${CMAKE_SOURCE_DIR}/sources/zstd/build/cmake/CMakeLists.txt")
    set(_mariachii_zstd_src "${CMAKE_SOURCE_DIR}/sources/zstd")
else()
    set(_mariachii_zstd_src "${_mariachii_dev_deps}/cpm/zstd/33618c8")
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/sources/opus/CMakeLists.txt")
    set(_mariachii_opus_src "${CMAKE_SOURCE_DIR}/sources/opus")
else()
    set(_mariachii_opus_src "${_mariachii_dev_deps}/cpm/opus/a3f0ec02b3")
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/sources/spirv-headers/include/spirv/unified1/spirv.hpp")
    set(_mariachii_spirv_inc "${CMAKE_SOURCE_DIR}/sources/spirv-headers/include")
else()
    set(_mariachii_spirv_inc "${_mariachii_dev_deps}/cpm/spirv-headers/vulkan-sdk-1.4.341.0/include")
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/sources/stb/stb_image.h")
    set(_mariachii_stb_inc "${CMAKE_SOURCE_DIR}/sources/stb")
else()
    set(_mariachii_stb_inc "${_mariachii_dev_deps}/stb")
endif()
set(MARIACHII_ZSTD_SRC "${_mariachii_zstd_src}" CACHE PATH "Path to zstd sources")
set(MARIACHII_OPUS_SRC "${_mariachii_opus_src}" CACHE PATH "Path to opus sources")
set(MARIACHII_SPIRV_HEADERS_INC "${_mariachii_spirv_inc}" CACHE PATH "Path to SPIRV-Headers include directory")
set(MARIACHII_STB_INC "${_mariachii_stb_inc}" CACHE PATH "Path to stb headers")
set(MARIACHII_ZSTD_LIB "${_mariachii_dev_deps}/lib/libzstd.a")
set(MARIACHII_PORTS_PREFIX "${_mariachii_dev_deps}/pacbrew/opt/ps5-payload-sdk/target/user/homebrew"
    CACHE PATH "Console image, font, compression and XML libraries")
set(MARIACHII_ZSTD_INC "${MARIACHII_PORTS_PREFIX}/include")
set(MARIACHII_FFMPEG_PREFIX "${_mariachii_dev_deps}/ps5-prefix" CACHE PATH "FFmpeg and dav1d prefix for relinking")
set(MARIACHII_RUNTIME_PREFIX "" CACHE PATH "Optional replacement LLVM runtime installation for relinking")
set(MARIACHII_PORTS_LIB "${MARIACHII_PORTS_PREFIX}/lib")
set(MARIACHII_CURL_DIR "${CMAKE_SOURCE_DIR}/build/artwork-http/install"
    CACHE PATH "Home curl + mbedTLS prefix")
set(MARIACHII_OPUS_INC "${MARIACHII_OPUS_SRC}/include")

include(ui/overlay_version.cmake)
execute_process(COMMAND git -C "${CMAKE_SOURCE_DIR}" rev-parse --short=12 HEAD
                OUTPUT_VARIABLE MARIACHII_GIT_REV
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE _git_rev_rc
                ERROR_QUIET)
if(NOT _git_rev_rc EQUAL 0 OR NOT MARIACHII_GIT_REV)
    set(MARIACHII_GIT_REV "source")
endif()
set(MARIACHII_NATIVE_SOURCES
    shader/native/atomics.cpp
    shader/native/descriptor.cpp
    shader/native/exits.cpp
    shader/native/float.cpp
    shader/native/flow.cpp
    shader/native/graphics.cpp
    shader/native/images.cpp
    shader/native/index_set.cpp
    shader/native/integer.cpp
    shader/native/link.cpp
    shader/native/matrix.cpp
    shader/native/maxwell.cpp
    shader/native/maxwell_mem.cpp
    shader/native/maxwell_alu.cpp
    shader/native/memory.cpp
    shader/native/mesh.cpp
    shader/native/module.cpp
    shader/native/pairs.cpp
    shader/native/patch.cpp
    shader/native/primitive.cpp
    shader/native/program.cpp
    shader/native/warp.cpp
)

include("${CMAKE_CURRENT_SOURCE_DIR}/state/sources.cmake")
add_executable(mariachii-ps5
    ${state_sources}
    platform/ps5/log.cpp
    platform/memory_account.cpp
    platform/hot_loader.cpp
    platform/mcrash.cpp
    platform/ps5/clock.cpp
    platform/ps5/fast_mem.cpp
    platform/ps5/heap_fallback.cpp
    platform/ps5/video_out.cpp
    platform/ps5/flip_observer.cpp
    platform/ps5/audio_out.cpp
    audio/audren_mixer.cpp
    video/nx2_vdec.cpp
    video/host1x_cdma.cpp
    video/host1x_nvdec.cpp
    video/host1x_vic.cpp
    video/host1x_video.cpp
    memory/guest_memory.cpp
    memory/guest_memory_fault.cpp
    memory/guest_memory_residency.cpp
    memory/guest_memory_swap.cpp
    memory/guest_memory_burst.cpp
    memory/guest_memory_packer.cpp
    memory/page_codec.cpp
    cpu/jit_memory.cpp
    cpu/x64_emitter.cpp
    cpu/a64_jit.cpp
    cpu/a64_jit_int.cpp
    cpu/a64_jit_mem_atomic.cpp
    cpu/a64_jit_fp_scalar.cpp
    cpu/a64_jit_simd_fp.cpp
    cpu/a64_jit_simd_int.cpp
    cpu/a64_jit_simd_shift.cpp
    cpu/a64_jit_simd_ldst.cpp
    cpu/a64_jit_tier2.cpp
    kernel/ipc_hle.cpp
    kernel/ipc_hid.cpp
    kernel/ipc_gpu_va.cpp
    kernel/ipc_save_fs.cpp
    kernel/ipc_audio.cpp
    kernel/ipc_nvdrv.cpp
    kernel/ipc_nvdrv_nx2.cpp
    kernel/ipc_vi.cpp
    kernel/ipc_video.cpp
    kernel/ipc_fs.cpp
    kernel/ipc_am.cpp
    kernel/ipc_sys.cpp
    kernel/ipc_account_net.cpp
    kernel/ipc_gpu_submit.cpp
    kernel/ipc_hle_state.cpp
    kernel/mboot.cpp
    kernel/pad_features.cpp
    kernel/ipc_pad.cpp
    kernel/software_keyboard.cpp
    kernel/ipc_hle_gpu.cpp
    kernel/ipc_hle_gpu_render.cpp
    kernel/vertex_preflight.cpp
    kernel/microkernel.cpp
    kernel/microkernel_sync.cpp
    kernel/microkernel_debug.cpp
    kernel/microkernel_mem.cpp
    kernel/microkernel_svc.cpp
    kernel/guest_pause.cpp
    loader/nro_loader.cpp
    loader/nso_loader.cpp
    loader/zbic_decompress.cpp
    loader/npdm.cpp
    loader/nup_archive.cpp
    loader/nup_archive_stream.cpp
    loader/zstd_seek.cpp
    loader/multi_nso_loader.cpp
    loader/pfs0_romfs.cpp
    loader/virtual_romfs.cpp
    loader/system_archive.cpp
    gpu/vk_context.cpp
    gpu/ubo_ring.cpp
    gpu/mme64.cpp
    gpu/mme64_jit.cpp
    gpu/tegra_swizzle.cpp
    gpu/texture_cache.cpp
    gpu/texture_cache_history.cpp
    gpu/texture_cache_astc.cpp
    gpu/texture_cache_upload.cpp
    gpu/texture_cache_sparse.cpp
    gpu/texture_cache_volume.cpp
    gpu/texture_cache_dirty.cpp
    gpu/texture_cache_sampler.cpp
    gpu/texture_codec.cpp
    gpu/nvn2_hle.cpp
    gpu/parallel_recorder_init.cpp
    gpu/parallel_recorder_invalidation.cpp
    gpu/parallel_recorder_present.cpp
    gpu/parallel_recorder_pipeline_compile.cpp
    gpu/parallel_recorder_bindless.cpp
    gpu/parallel_recorder_rt.cpp
    gpu/parallel_recorder_depth_volume.cpp
    gpu/parallel_recorder_image_history.cpp
    gpu/parallel_recorder_image_copies.cpp
    gpu/image_registry.cpp
    gpu/parallel_recorder_ssbo.cpp
    gpu/parallel_recorder_storage_ranges.cpp
    gpu/parallel_recorder_storage_sync.cpp
    gpu/parallel_recorder_storage_readback.cpp
    gpu/parallel_recorder_resolve.cpp
    gpu/parallel_recorder_resolve_buffers.cpp
    gpu/parallel_recorder_resolve_completion.cpp
    gpu/parallel_recorder_resolve_presync.cpp
    gpu/parallel_recorder_resolve_tex.cpp
    gpu/parallel_recorder_promotions.cpp
    gpu/parallel_recorder_resolve_cs.cpp
    gpu/parallel_recorder_compute_workers.cpp
    gpu/parallel_recorder_compute_bindings.cpp
    gpu/parallel_recorder_draws.cpp
    gpu/parallel_recorder_workers.cpp
    gpu/parallel_recorder_worker_bindings.cpp
    gpu/parallel_recorder_frame.cpp
    gpu/parallel_recorder_frame_passes.cpp
    gpu/parallel_recorder_frame_compute.cpp
    gpu/parallel_recorder_frame_copies.cpp
    gpu/parallel_recorder_frame_submit.cpp
    gpu/debug_server.cpp
    gpu/mframe.cpp
    gpu/stage1_front.cpp
    gpu/stage1_channel.cpp
    gpu/stage1_pass_emit.cpp
    gpu/stage1_vb_ranges.cpp
    gpu/stage1_compute_dma.cpp
    gpu/stage1_maxwell3d.cpp
    gpu/stage1_fermi2d_dma.cpp
    gpu/stage1_gpfifo.cpp
    gpu/lxtrace_stream.cpp
    shader/spirv_builder.cpp
    shader/nx2_sass_compiler.cpp
    shader/spirv_cache.cpp
    shader/launch_shader_prep.cpp
    shader/compiler_registry.cpp
    shader/heap_access.cpp
    ${MARIACHII_NATIVE_SOURCES}
    shader/pipeline_cache.cpp
    shader/pipeline_cache_compute.cpp
    shader/pipeline_cache_gpl.cpp
    ui/config.cpp
    ui/library.cpp
    ui/application_titles.cpp
    ui/game_db.cpp
    ui/interface_language.cpp
    ui/title_font.cpp
    ui/artwork.cpp
    ui/home_images.cpp
    ui/artwork_catalog.cpp
    ui/artwork_http.cpp
    ui/events.cpp
    ui/ui_renderer.cpp
    ui/perf_overlay.cpp
    ui/quick_menu.cpp
    ui/quick_store.cpp
    ui/quick_view.cpp
    ui/jardin_keyboard.cpp
    ui/jardin_keyboard_view.cpp
    ui/frontend.cpp
    ui/studio.cpp
    ui/menu_audio.cpp
    ui/menu_sounds.cpp
    ui/players.cpp
    ui/menu_jobs.cpp
    ui/memories.cpp
    ui/menu_extras.cpp
    ui/play_diary.cpp
    ui/save_store.cpp
    ui/menu_motion.cpp
    ui/menu.cpp
    ui/menu_view.cpp
    src/phase1_tests.cpp
    src/phase3_tests.cpp
    src/phase4_tests.cpp
    src/live_bringup.cpp
    src/live_state_backend.cpp
    src/quick_session.cpp
    src/main.cpp
)

include("${CMAKE_CURRENT_SOURCE_DIR}/shader/compiler.cmake")
mariachii_compiler(mariachii-ps5 FALSE)

if(MARIACHII_TESTER_BUILD AND NOT MARIACHII_PUBLIC_BUILD)
    target_sources(mariachii-ps5 PRIVATE
        platform/tester_client.cpp
        platform/tester_client_bundle.cpp
        platform/tester_client_upload.cpp
        src/report_capture.cpp)
    target_compile_definitions(mariachii-ps5 PRIVATE MARIACHII_TESTER_BUILD=1)
    if(NOT "${MARIACHII_TESTER_REQUIRED_HOST}" STREQUAL "")
        target_compile_definitions(mariachii-ps5 PRIVATE
            "MARIACHII_TESTER_REQUIRED_HOST=\"${MARIACHII_TESTER_REQUIRED_HOST}\"")
    endif()
endif()

target_include_directories(mariachii-ps5 PRIVATE
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/platform/ps5"
    "${MARIACHII_RADV_DIR}/include"
    "${MARIACHII_FFMPEG_PREFIX}/include"
    "${MARIACHII_CURL_DIR}/include"
    "${MARIACHII_ZSTD_SRC}/lib"
    "${MARIACHII_ZSTD_INC}"
    "${MARIACHII_OPUS_INC}"
    "${MARIACHII_STB_INC}"
)

target_include_directories(mariachii-ps5 SYSTEM PRIVATE
    "${MARIACHII_ZSTD_INC}/freetype2"
    "${MARIACHII_ZSTD_INC}/fribidi")
target_compile_definitions(mariachii-ps5 PRIVATE "MARIACHII_GIT_REV=\"${MARIACHII_GIT_REV}\"")
if(MARIACHII_PUBLIC_BUILD)
    target_compile_definitions(mariachii-ps5 PRIVATE MARIACHII_PUBLIC_BUILD=1)
    include(platform/ps5/cmake/source-libraries.cmake)
else()
    # The cached audio archive may retain absolute paths in assertions.
    # Use the same editable source as the public build, including hardening.
    file(REAL_PATH "${MARIACHII_OPUS_SRC}" opus_source)
    set(OPUS_PACKAGE_VERSION "0.0.0-a3f0ec02b3")
    add_subdirectory("${opus_source}" external/opus EXCLUDE_FROM_ALL)
    target_compile_options(opus PRIVATE "-ffile-prefix-map=${opus_source}=opus")
    set(MARIACHII_OPUS_LIB opus)

    set(MARIACHII_ZBIC_ZSTD_DIR
        "${_mariachii_dev_deps}/cpm/zbic/11b08f2712264bbed731545085cbd9702096ceb7/src"
        CACHE PATH "Path to hexkyz/zstd zstd.c for ZBIC decompression")
    set_property(SOURCE loader/zbic_decompress.cpp APPEND PROPERTY
        INCLUDE_DIRECTORIES "${MARIACHII_ZBIC_ZSTD_DIR}"
    )
endif()
# hexkyz/zstd FSE_readNCount_bic reads U32 bicCounter[] through short*; guard against TBAA miscompilation (e.g. under PGO).
set_property(SOURCE loader/zbic_decompress.cpp APPEND PROPERTY
    COMPILE_OPTIONS -fno-strict-aliasing
)
target_link_libraries(mariachii-ps5 PRIVATE
    "${MARIACHII_ZSTD_LIB}"
    "${MARIACHII_FFMPEG_PREFIX}/lib/libavcodec.a"
    "${MARIACHII_FFMPEG_PREFIX}/lib/libswscale.a"
    "${MARIACHII_FFMPEG_PREFIX}/lib/libavutil.a"
    "${MARIACHII_FFMPEG_PREFIX}/lib/libdav1d.a"
    "${MARIACHII_OPUS_LIB}"
    "${MARIACHII_CURL_DIR}/lib/libcurl.a"
    "${MARIACHII_CURL_DIR}/lib/libmbedtls.a"
    "${MARIACHII_CURL_DIR}/lib/libmbedx509.a"
    "${MARIACHII_CURL_DIR}/lib/libmbedcrypto.a"
    "${MARIACHII_PORTS_LIB}/libfreetype.a"
    "${MARIACHII_PORTS_LIB}/libfribidi.a"
    "${MARIACHII_PORTS_LIB}/libpng16.a"
    "${MARIACHII_PORTS_LIB}/libbz2.a"
    "${MARIACHII_PORTS_LIB}/libexpat.a"
    "${MARIACHII_PORTS_LIB}/libminizip.a"
)

set_property(SOURCE loader/zstd_seek.cpp APPEND PROPERTY
    INCLUDE_DIRECTORIES "${MARIACHII_ZSTD_SRC}/lib;${MARIACHII_ZSTD_SRC}/lib/common;${MARIACHII_ZSTD_SRC}/lib/decompress"
)
set_property(SOURCE shader/heap_access.cpp ${MARIACHII_NATIVE_SOURCES} APPEND PROPERTY
    INCLUDE_DIRECTORIES "${MARIACHII_SPIRV_HEADERS_INC}"
)

target_compile_options(mariachii-ps5 PRIVATE
    -O3
    -march=znver2
    -ffunction-sections
    -fdata-sections
    -Wall
    -Wextra
    -Wno-unused-parameter
    $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>
)

if(MARIACHII_PS5_SAMPLE)
    target_compile_options(mariachii-ps5 PRIVATE -fno-omit-frame-pointer)
endif()

if(MARIACHII_PGO_MODE STREQUAL "gen")
    target_compile_options(mariachii-ps5 PRIVATE -fprofile-generate)
    target_compile_definitions(mariachii-ps5 PRIVATE MARIACHII_PGO_GEN=1)
elseif(MARIACHII_PGO_MODE STREQUAL "use" AND EXISTS "${MARIACHII_PGO_PROFILE}")
    target_compile_options(mariachii-ps5 PRIVATE
        "-fprofile-use=${MARIACHII_PGO_PROFILE}"
        -Wno-profile-instr-unprofiled
        -Wno-profile-instr-out-of-date
        -Wno-backend-plugin
    )
endif()

set(runtime_args "")
if(MARIACHII_RUNTIME_PREFIX)
    foreach(runtime c++ c++abi unwind clang_rt.builtins-x86_64)
        set(library "${MARIACHII_RUNTIME_PREFIX}/lib/lib${runtime}.a")
        if(NOT EXISTS "${library}")
            message(FATAL_ERROR "Incomplete runtime prefix. Missing ${library}")
        endif()
        set_property(TARGET mariachii-ps5 APPEND PROPERTY LINK_DEPENDS "${library}")
    endforeach()
    set(runtime_args " --runtime-dir \"${MARIACHII_RUNTIME_PREFIX}/lib\"")
endif()
set_property(TARGET mariachii-ps5 APPEND PROPERTY LINK_DEPENDS "${CMAKE_SOURCE_DIR}/tools/link-title.sh")
set_target_properties(mariachii-ps5 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LINK_DEPENDS "${MARIACHII_RADV_ARCHIVE}"
    RULE_LAUNCH_LINK
        "${CMAKE_SOURCE_DIR}/tools/link-title.sh \"${PS5_VULKAN_DIR}\" \"${PS5_PAYLOAD_SDK}\" \"${MARIACHII_RADV_ARCHIVE}\"${runtime_args} --"
)
