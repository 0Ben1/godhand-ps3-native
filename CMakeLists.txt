cmake_minimum_required(VERSION 3.21)

project(GodHandPS3 LANGUAGES C CXX ASM)

if(NOT DEFINED PS3 OR NOT PS3)
    message(FATAL_ERROR
        "Configure GodHandPS3 with the PS3 toolchain file:\n"
        "  cmake -S ps3-port -B ps3-port/build -G Ninja -DCMAKE_TOOLCHAIN_FILE=ps3-port/toolchain/ps3.cmake")
endif()

# Enforce GNU C++20 (-std=gnu++20; NEVER strict -std=c++20 on powerpc64-ps3-elf).
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# -----------------------------------------------------------------------------
# Build Options
# -----------------------------------------------------------------------------
option(GH_PS3_ALL_MODULES "Link all 81 SNR2 overlay modules (OFF = bring-up subset: mcport, event, r000)" OFF)
option(GH_PS3_BUILD_GAME_CODE "Compile & link all 10,599 base recompiled EE functions" ON)
option(GH_PS3_OPT_CODEGEN "Run Pass 12 EE codegen optimizer into build/generated_opt" ON)
option(GH_PS3_ENABLE_PCH "Use precompiled headers for generated game code & overlay modules" ON)
option(GH_PS3_UNITY_BUILD "Batch generated game .cpp files via CMake UNITY_BUILD (reduces ar/process overhead)" ON)
set(GH_PS3_UNITY_BATCH_SIZE 32 CACHE STRING "Files per unity batch when GH_PS3_UNITY_BUILD=ON")
set(GH_PS3_HUGE_SOURCE_BYTES 400000 CACHE STRING "Generated files larger than this compile at -O1 in a 1-job pool")
set(GH_PS3_COMPILE_JOBS 4 CACHE STRING "Max concurrent ppu-g++ jobs for generated code (fits 7.5 GiB host RAM)")
set(GH_PS3_HUGE_JOBS 1 CACHE STRING "Max concurrent ppu-g++ jobs for huge (>400 KiB) generated files")
set(GH_PS3_MAX_FRAMES 0 CACHE STRING "Optional headless RPCS3 frame limit baked into binary (0 = unlimited)")
set(GH_PS3_TIME_LIMIT_SECONDS 0 CACHE STRING "Optional headless RPCS3 wall-clock limit in seconds (0 = unlimited)")

# Ninja job pools keep peak memory comfortably under 7.5 GiB RAM.
set_property(GLOBAL APPEND PROPERTY JOB_POOLS
    gh_codegen=${GH_PS3_COMPILE_JOBS}
    gh_huge=${GH_PS3_HUGE_JOBS}
)

# -----------------------------------------------------------------------------
# Directory Layout
# -----------------------------------------------------------------------------
set(PS3_PORT_DIR           "${CMAKE_CURRENT_SOURCE_DIR}")
set(PS3_PORT_RUNTIME_DIR   "${PS3_PORT_DIR}/runtime")
set(PS3_PORT_RSX_DIR       "${PS3_PORT_DIR}/rsx")
set(PS3_PORT_PLATFORM_DIR  "${PS3_PORT_DIR}/platform")
set(PS3_PORT_SPU_DIR       "${PS3_PORT_DIR}/spu")
set(PS3_PORT_TOOLS_DIR     "${PS3_PORT_DIR}/tools")
set(PS3_PORT_GENERATED_DIR "${PS3_PORT_DIR}/generated")
set(PS3_PORT_MODULES_DIR   "${PS3_PORT_GENERATED_DIR}/modules")

set(UPSTREAM_GH_DIR        "${PS3_PORT_DIR}/upstream/godhand-recomp")
set(UPSTREAM_IOP_DIR       "${UPSTREAM_GH_DIR}/runtime/ps2xIOP")
set(UPSTREAM_RT_DIR        "${UPSTREAM_GH_DIR}/runtime/ps2xRuntime")
set(UPSTREAM_SRC_DIR       "${UPSTREAM_GH_DIR}/src")

set(PS3_THREAD_SHIM        "${PS3_PORT_RUNTIME_DIR}/ps3_std_thread_shim.h")
set(PS3_C99_COMPAT_SHIM    "${PS3_PORT_PLATFORM_DIR}/ps3_c99_compat.h")

if(NOT EXISTS "${PS3_THREAD_SHIM}")
    message(FATAL_ERROR "Missing PS3 std::thread shim: ${PS3_THREAD_SHIM}")
endif()

# Common C++ flags applied to all targets:
#   - Force-include ps3_std_thread_shim.h before <thread>/<mutex>/<condition_variable>
#   - Force-include ps3_c99_compat.h so newlib C99 math (std::lround, std::nearbyintf, ...) is visible in std::
#   - 1 MiB PPU thread stack for GameThread (deep recompiled PS2 call stacks)
#   - Note: NEVER pass -Os to ppu-g++ 13.2.0 (triggers rs6000_savres_routine_name ICE
#     at config/rs6000/rs6000-logue.cc:2278). Use size-tuned -O2 instead.
set(GH_PS3_COMMON_CXX_DEFS
    -DPS3_STD_THREAD_STACK_SIZE=0x100000
    -D__PS3__
    -DPS2X_PS3=1
    -D_GLIBCXX11_USE_C99_STDIO
    -D_GLIBCXX11_USE_C99_STDLIB
)

set(GH_PS3_COMMON_CXX_FLAGS
    "SHELL:-include \"${PS3_THREAD_SHIM}\""
    "SHELL:-include \"${PS3_C99_COMPAT_SHIM}\""
    ${GH_PS3_COMMON_CXX_DEFS}
)

# Fast -O2 codegen flags for generated EE/overlay code (uses inline 4-insn fast-RAM
# + cold ps3SlowMem* + local scalar GPR promotion + -freorder-blocks-and-partition
# splitting cold slow paths into .text.unlikely + hardware COP1 FPU: zero GCC 13 ICE).
set(GH_PS3_CODEGEN_OPT_FLAGS
    -O2
    -freorder-blocks-and-partition
    -fno-asynchronous-unwind-tables
    -fno-math-errno
    -fno-trapping-math
    -w
)

set(GH_PS3_HUGE_OPT_FLAGS
    -O2
    -freorder-blocks-and-partition
    -fno-asynchronous-unwind-tables
    -fno-math-errno
    -fno-trapping-math
    -w
)

# -----------------------------------------------------------------------------
# 0b. Cell SPU Embedded Worker Toolchain Setup & SPE 1 SPU2 Audio Synthesizer ELF
# -----------------------------------------------------------------------------
set(SPU_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/spu")
file(MAKE_DIRECTORY "${SPU_BUILD_DIR}")

set(PS3_SPU_CXX  "${PS3DEV}/spu/bin/spu-g++")
set(PS3_SPU_CC   "${PS3DEV}/spu/bin/spu-gcc")
set(PS3_SPU_SIZE "${PS3DEV}/spu/bin/spu-size")

set(SPU_SPU2_SRC     "${PS3_PORT_SPU_DIR}/spu_spu2_worker.cpp")
set(SPU_SPU2_HDR     "${PS3_PORT_SPU_DIR}/spu_spu2_shared.h")
set(SPU_SPU2_SPU_OBJ "${SPU_BUILD_DIR}/spu_spu2_worker.spu.o")
set(SPU_SPU2_ELF     "${SPU_BUILD_DIR}/spu_spu2_worker.elf")
set(SPU_SPU2_ASM     "${SPU_BUILD_DIR}/spu_spu2_worker_elf.s")
set(SPU_SPU2_PPU_OBJ "${SPU_BUILD_DIR}/spu_spu2_worker_elf.o")

add_custom_command(
    OUTPUT "${SPU_SPU2_SPU_OBJ}"
    COMMAND "${PS3_SPU_CXX}" -std=gnu++17 -O3 -fno-exceptions -fno-rtti -mdual-nops
            -ffunction-sections -fdata-sections -Wall -Wextra -Wno-unused-parameter
            "-I${PSL1GHT}/spu/include" "-I${PS3_PORT_SPU_DIR}"
            -c "${SPU_SPU2_SRC}" -o "${SPU_SPU2_SPU_OBJ}"
    DEPENDS "${SPU_SPU2_SRC}" "${SPU_SPU2_HDR}"
    COMMENT "spu-g++ spu_spu2_worker.spu.o"
    VERBATIM
)
add_custom_command(
    OUTPUT "${SPU_SPU2_ELF}"
    COMMAND "${PS3_SPU_CC}" -Wl,--gc-sections "${SPU_SPU2_SPU_OBJ}"
            "-L${PSL1GHT}/spu/lib" -lsputhread -o "${SPU_SPU2_ELF}"
    COMMAND "${PS3_SPU_SIZE}" "${SPU_SPU2_ELF}"
    DEPENDS "${SPU_SPU2_SPU_OBJ}"
    COMMENT "spu-gcc link spu_spu2_worker.elf"
    VERBATIM
)
add_custom_command(
    OUTPUT "${SPU_SPU2_ASM}"
    COMMAND "${PS3_BIN2S}" -a 64 "${SPU_SPU2_ELF}" > "${SPU_SPU2_ASM}"
    DEPENDS "${SPU_SPU2_ELF}"
    COMMENT "bin2s spu_spu2_worker.elf"
)
add_custom_command(
    OUTPUT "${SPU_SPU2_PPU_OBJ}"
    COMMAND "${CMAKE_ASM_COMPILER}" -o "${SPU_SPU2_PPU_OBJ}" "${SPU_SPU2_ASM}"
    DEPENDS "${SPU_SPU2_ASM}"
    COMMENT "ppu-as spu_spu2_worker_elf.o"
    VERBATIM
)
set_source_files_properties("${SPU_SPU2_PPU_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# -----------------------------------------------------------------------------
# 1a-2. Cell SPU (SPE 2) IOP MIPS-I R3000A Offload Engine Embedded ELF
# -----------------------------------------------------------------------------
set(SPU_IOP_SRC     "${PS3_PORT_SPU_DIR}/spu_iop_worker.cpp")
set(SPU_IOP_HDR     "${PS3_PORT_SPU_DIR}/spu_iop_shared.h")
set(SPU_IOP_SPU_OBJ "${SPU_BUILD_DIR}/spu_iop_worker.spu.o")
set(SPU_IOP_ELF     "${SPU_BUILD_DIR}/spu_iop_worker.elf")
set(SPU_IOP_ASM     "${SPU_BUILD_DIR}/spu_iop_worker_elf.s")
set(SPU_IOP_PPU_OBJ "${SPU_BUILD_DIR}/spu_iop_worker_elf.o")

add_custom_command(
    OUTPUT "${SPU_IOP_SPU_OBJ}"
    COMMAND "${PS3_SPU_CXX}" -std=gnu++17 -O3 -fno-exceptions -fno-rtti -mdual-nops
            -ffunction-sections -fdata-sections -Wall -Wextra -Wno-unused-parameter
            "-I${PSL1GHT}/spu/include" "-I${PS3_PORT_SPU_DIR}"
            -c "${SPU_IOP_SRC}" -o "${SPU_IOP_SPU_OBJ}"
    DEPENDS "${SPU_IOP_SRC}" "${SPU_IOP_HDR}"
    COMMENT "spu-g++ spu_iop_worker.spu.o"
    VERBATIM
)
add_custom_command(
    OUTPUT "${SPU_IOP_ELF}"
    COMMAND "${PS3_SPU_CC}" -Wl,--gc-sections "${SPU_IOP_SPU_OBJ}"
            "-L${PSL1GHT}/spu/lib" -lsputhread -o "${SPU_IOP_ELF}"
    COMMAND "${PS3_SPU_SIZE}" "${SPU_IOP_ELF}"
    DEPENDS "${SPU_IOP_SPU_OBJ}"
    COMMENT "spu-gcc link spu_iop_worker.elf"
    VERBATIM
)
add_custom_command(
    OUTPUT "${SPU_IOP_ASM}"
    COMMAND "${PS3_BIN2S}" -a 64 "${SPU_IOP_ELF}" > "${SPU_IOP_ASM}"
    DEPENDS "${SPU_IOP_ELF}"
    COMMENT "bin2s spu_iop_worker.elf"
)
add_custom_command(
    OUTPUT "${SPU_IOP_PPU_OBJ}"
    COMMAND "${CMAKE_ASM_COMPILER}" -o "${SPU_IOP_PPU_OBJ}" "${SPU_IOP_ASM}"
    DEPENDS "${SPU_IOP_ASM}"
    COMMENT "ppu-as spu_iop_worker_elf.o"
    VERBATIM
)
set_source_files_properties("${SPU_IOP_PPU_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# -----------------------------------------------------------------------------
# 1. ps2_iop (Big-Endian-patched PS2 IOP R3000A + SPU2 + SIO2 + SIF)
# -----------------------------------------------------------------------------
add_library(ps2_iop STATIC
    "${UPSTREAM_IOP_DIR}/src/ps2_path.cpp"
    "${UPSTREAM_IOP_DIR}/src/iop_module_manager.cpp"
    "${UPSTREAM_IOP_DIR}/src/iop_subsystem.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/iop_emulator.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/core/iop_cpu.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/core/iop_kernel.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/core/iop_memory.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/devices/iop_dualshock2.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/devices/iop_memcard.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/devices/iop_sio2.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/devices/iop_spu2.cpp"
    "${PS3_PORT_SPU_DIR}/ppu_spu_spu2.cpp"
    "${SPU_SPU2_PPU_OBJ}"
    "${PS3_PORT_SPU_DIR}/ppu_spu_iop.cpp"
    "${SPU_IOP_PPU_OBJ}"
    "${UPSTREAM_IOP_DIR}/src/emulator/services/iop_module_loader.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/services/iop_rpc.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_cdvd.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_heaplib.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_imports.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_intrman.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_ioman.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_loadcore.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_stdio.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_sysclib.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_sysmem.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_timrman.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/imports/iop_vblank.cpp"
    "${UPSTREAM_IOP_DIR}/src/modules/dbcman.cpp"
    "${UPSTREAM_IOP_DIR}/src/modules/libsd.cpp"
    "${UPSTREAM_IOP_DIR}/src/modules/mcserv.cpp"
)
target_include_directories(ps2_iop
    PUBLIC  "${UPSTREAM_IOP_DIR}/include"
    PRIVATE "${UPSTREAM_IOP_DIR}/src" "${PS3_PORT_RUNTIME_DIR}" "${PS3_PORT_PLATFORM_DIR}" "${PS3_PORT_SPU_DIR}"
)
target_compile_options(ps2_iop PRIVATE -O2 -mminimal-toc ${GH_PS3_COMMON_CXX_FLAGS} -Wno-unused-parameter)
set_source_files_properties(
    "${UPSTREAM_IOP_DIR}/src/iop_subsystem.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/iop_emulator.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/core/iop_cpu.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/core/iop_memory.cpp"
    "${UPSTREAM_IOP_DIR}/src/emulator/devices/iop_spu2.cpp"
    "${PS3_PORT_SPU_DIR}/ppu_spu_spu2.cpp"
    "${PS3_PORT_SPU_DIR}/ppu_spu_iop.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno;-fno-trapping-math"
)

# -----------------------------------------------------------------------------
# 1b. Cell SPU (SPE 0) Streaming VIF1 + 4-VU1-Override Embedded ELF
# -----------------------------------------------------------------------------
set(SPU_VIF_VU1_SRC "${PS3_PORT_SPU_DIR}/spu_vif_vu1_worker.cpp")
set(SPU_VIF_VU1_HDR "${PS3_PORT_SPU_DIR}/spu_vif_vu1_shared.h")
set(SPU_VIF_VU1_SPU_OBJ "${SPU_BUILD_DIR}/spu_vif_vu1_worker.spu.o")
set(SPU_VIF_VU1_ELF     "${SPU_BUILD_DIR}/spu_vif_vu1_worker.elf")
set(SPU_VIF_VU1_ASM     "${SPU_BUILD_DIR}/spu_vif_vu1_worker_elf.s")
set(SPU_VIF_VU1_PPU_OBJ "${SPU_BUILD_DIR}/spu_vif_vu1_worker_elf.o")

add_custom_command(
    OUTPUT "${SPU_VIF_VU1_SPU_OBJ}"
    COMMAND "${PS3_SPU_CXX}" -std=gnu++17 -O3 -fno-exceptions -fno-rtti -ffast-math -mdual-nops
            -ffunction-sections -fdata-sections -Wall -Wextra -Wno-unused-parameter
            "-I${PSL1GHT}/spu/include" "-I${PS3_PORT_SPU_DIR}"
            -c "${SPU_VIF_VU1_SRC}" -o "${SPU_VIF_VU1_SPU_OBJ}"
    DEPENDS "${SPU_VIF_VU1_SRC}" "${SPU_VIF_VU1_HDR}"
    COMMENT "spu-g++ spu_vif_vu1_worker.spu.o"
    VERBATIM
)
add_custom_command(
    OUTPUT "${SPU_VIF_VU1_ELF}"
    COMMAND "${PS3_SPU_CC}" -Wl,--gc-sections "${SPU_VIF_VU1_SPU_OBJ}"
            "-L${PSL1GHT}/spu/lib" -lsputhread -o "${SPU_VIF_VU1_ELF}"
    COMMAND "${PS3_SPU_SIZE}" "${SPU_VIF_VU1_ELF}"
    DEPENDS "${SPU_VIF_VU1_SPU_OBJ}"
    COMMENT "spu-gcc link spu_vif_vu1_worker.elf"
    VERBATIM
)
add_custom_command(
    OUTPUT "${SPU_VIF_VU1_ASM}"
    COMMAND "${PS3_BIN2S}" -a 64 "${SPU_VIF_VU1_ELF}" > "${SPU_VIF_VU1_ASM}"
    DEPENDS "${SPU_VIF_VU1_ELF}"
    COMMENT "bin2s spu_vif_vu1_worker.elf"
)
add_custom_command(
    OUTPUT "${SPU_VIF_VU1_PPU_OBJ}"
    COMMAND "${CMAKE_ASM_COMPILER}" -o "${SPU_VIF_VU1_PPU_OBJ}" "${SPU_VIF_VU1_ASM}"
    DEPENDS "${SPU_VIF_VU1_ASM}"
    COMMENT "ppu-as spu_vif_vu1_worker_elf.o"
    VERBATIM
)
set_source_files_properties("${SPU_VIF_VU1_PPU_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

# -----------------------------------------------------------------------------
# 2. ps2_runtime (PS3 subset — zero raylib / OpenGL / DX11 / ImGui / Win32)
# -----------------------------------------------------------------------------
file(GLOB_RECURSE PS2_KERNEL_SOURCES CONFIGURE_DEPENDS
    "${UPSTREAM_RT_DIR}/src/lib/Kernel/*.cpp"
)
# Replace Win32 D3DKMT host_vsync.cpp with ps3-port/platform/ps3_vsync.cpp
list(FILTER PS2_KERNEL_SOURCES EXCLUDE REGEX "/host_vsync\\.cpp$")

add_library(ps2_runtime STATIC
    "${UPSTREAM_RT_DIR}/src/lib/game_overrides.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/games_database.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/ps2_gif_arbiter.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/ps2_gs_memory.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/gs_frontend.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/gs_cpu_backend.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/gs_recording.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/gs_threaded_backend.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/gs_swizzle.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/gs_cpu_raster.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/gs_band_pool.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ipu/ps2_ipu.c"
    "${UPSTREAM_RT_DIR}/src/lib/ipu/ps2_ipu_glue.c"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_audio_vag.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_pnach.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_iop_host.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_async_vif.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_memory.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_pad.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_rom_device.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_vfs.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_cd_image.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_runtime.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_save_state.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_vif1_interpreter.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/vu/ps2_vu1_core.cpp"
    "${PS3_PORT_RUNTIME_DIR}/ps3_vu1_overrides.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_mem_helpers.cpp"
    "${PS3_PORT_SPU_DIR}/ppu_spu_vif_vu1.cpp"
    "${SPU_VIF_VU1_PPU_OBJ}"
    ${PS2_KERNEL_SOURCES}
)
# Order matters: ps3-port/platform shadows ps2_host_backend.h & rlgl.h cleanly.
target_include_directories(ps2_runtime PUBLIC
    "${PS3_PORT_PLATFORM_DIR}"
    "${PS3_PORT_RUNTIME_DIR}"
    "${UPSTREAM_RT_DIR}/include"
    "${UPSTREAM_RT_DIR}/src/lib"
    "${UPSTREAM_RT_DIR}/src/lib/Kernel"
)
target_include_directories(ps2_runtime PRIVATE
    "${PS3_PORT_SPU_DIR}"
)
target_compile_definitions(ps2_runtime PUBLIC
    PS2_RUNTIME_LOGS=1
    PS2X_ENABLE_IOP_RPC_TRACE=0
    PS2X_HAS_FFMPEG=0
    PS2X_PS3=1
)
target_compile_options(ps2_runtime PRIVATE
    -O2
    -mminimal-toc
    $<$<COMPILE_LANGUAGE:CXX>:${GH_PS3_COMMON_CXX_FLAGS}>
    -Wno-unused-parameter
    -Wno-missing-field-initializers
)
set_source_files_properties(
    "${UPSTREAM_RT_DIR}/src/lib/ipu/ps2_ipu.c"
    PROPERTIES COMPILE_OPTIONS "-O3;-funroll-loops;-ftree-vectorize"
)
set_source_files_properties(
    "${UPSTREAM_RT_DIR}/src/lib/gs/gs_frontend.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/gs/ps2_gif_arbiter.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_vif1_interpreter.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_memory.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/ps2_runtime.cpp"
    "${UPSTREAM_RT_DIR}/src/lib/Kernel/EeScheduler.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_mem_helpers.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno;-fno-trapping-math"
)
set_source_files_properties(
    "${UPSTREAM_RT_DIR}/src/lib/vu/ps2_vu1_core.cpp"
    "${PS3_PORT_RUNTIME_DIR}/ps3_vu1_overrides.cpp"
    "${PS3_PORT_SPU_DIR}/ppu_spu_vif_vu1.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno;-fno-trapping-math"
)
target_link_libraries(ps2_runtime PUBLIC ps2_iop)

# -----------------------------------------------------------------------------
# 3. gs_rsx (PS3 RSX NV40 Hardware GS Backend + cgcomp Shaders)
# -----------------------------------------------------------------------------
set(RSX_SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/rsx_shaders")
file(MAKE_DIRECTORY "${RSX_SHADER_OUT_DIR}")

function(ps3_compile_cg_shader out_obj_var shader_src stage extra_cg_args)
    get_filename_component(shader_stem "${shader_src}" NAME_WE)
    if(stage STREQUAL "v")
        set(ext "vpo")
        set(stage_flag "-v")
    else()
        set(ext "fpo")
        set(stage_flag "-f")
    endif()
    set(out_bin "${RSX_SHADER_OUT_DIR}/${shader_stem}.${ext}")
    set(out_asm "${RSX_SHADER_OUT_DIR}/${shader_stem}_${ext}.s")
    set(out_obj "${RSX_SHADER_OUT_DIR}/${shader_stem}_${ext}.o")

    add_custom_command(
        OUTPUT "${out_bin}"
        COMMAND "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${PS3_CG_LIBDIR}:$ENV{LD_LIBRARY_PATH}"
                "${PS3_CGCOMP}" ${stage_flag} ${extra_cg_args} "${shader_src}" "${out_bin}"
        DEPENDS "${shader_src}"
        COMMENT "cgcomp (${stage_flag}) ${shader_stem}.${ext}"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${out_asm}"
        COMMAND "${PS3_BIN2S}" -a 64 "${out_bin}" > "${out_asm}"
        DEPENDS "${out_bin}"
        COMMENT "bin2s ${shader_stem}.${ext}"
    )
    add_custom_command(
        OUTPUT "${out_obj}"
        COMMAND "${CMAKE_ASM_COMPILER}" -o "${out_obj}" "${out_asm}"
        DEPENDS "${out_asm}"
        COMMENT "ppu-as ${shader_stem}_${ext}.o"
        VERBATIM
    )
    set(${out_obj_var} "${out_obj}" PARENT_SCOPE)
endfunction()

ps3_compile_cg_shader(RSX_GS_MAIN_VPO_OBJ  "${PS3_PORT_RSX_DIR}/shaders/gs_main.vcg"  v "")
ps3_compile_cg_shader(RSX_GS_BLIT_VPO_OBJ  "${PS3_PORT_RSX_DIR}/shaders/gs_blit.vcg"  v "")
ps3_compile_cg_shader(RSX_GS_UNTEX_FPO_OBJ        "${PS3_PORT_RSX_DIR}/shaders/gs_untex.fcg"        f "-Wcg,-nofastprecision")
ps3_compile_cg_shader(RSX_GS_UNTEX_FAST_FPO_OBJ   "${PS3_PORT_RSX_DIR}/shaders/gs_untex_fast.fcg"   f "-Wcg,-nofastprecision")
ps3_compile_cg_shader(RSX_GS_TEX_FPO_OBJ          "${PS3_PORT_RSX_DIR}/shaders/gs_tex.fcg"          f "-Wcg,-nofastprecision")
ps3_compile_cg_shader(RSX_GS_TEX_FAST_FPO_OBJ     "${PS3_PORT_RSX_DIR}/shaders/gs_tex_fast.fcg"     f "-Wcg,-nofastprecision")
ps3_compile_cg_shader(RSX_GS_TEX_PAL_NEAR_FPO_OBJ "${PS3_PORT_RSX_DIR}/shaders/gs_tex_pal_near.fcg" f "-Wcg,-nofastprecision")
ps3_compile_cg_shader(RSX_GS_TEX_PAL_LIN_FPO_OBJ  "${PS3_PORT_RSX_DIR}/shaders/gs_tex_pal_lin.fcg"  f "-Wcg,-nofastprecision")
ps3_compile_cg_shader(RSX_GS_T8H_COMPOSE_FPO_OBJ  "${PS3_PORT_RSX_DIR}/shaders/gs_t8h_compose.fcg"  f "-Wcg,-nofastprecision")
ps3_compile_cg_shader(RSX_GS_BLIT_FPO_OBJ         "${PS3_PORT_RSX_DIR}/shaders/gs_blit.fcg"         f "")

set(RSX_SHADER_OBJECTS
    "${RSX_GS_MAIN_VPO_OBJ}"
    "${RSX_GS_BLIT_VPO_OBJ}"
    "${RSX_GS_UNTEX_FPO_OBJ}"
    "${RSX_GS_UNTEX_FAST_FPO_OBJ}"
    "${RSX_GS_TEX_FPO_OBJ}"
    "${RSX_GS_TEX_FAST_FPO_OBJ}"
    "${RSX_GS_TEX_PAL_NEAR_FPO_OBJ}"
    "${RSX_GS_TEX_PAL_LIN_FPO_OBJ}"
    "${RSX_GS_T8H_COMPOSE_FPO_OBJ}"
    "${RSX_GS_BLIT_FPO_OBJ}"
)
set_source_files_properties(${RSX_SHADER_OBJECTS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

add_library(gs_rsx STATIC
    "${PS3_PORT_RSX_DIR}/rsx_helpers.c"
    "${PS3_PORT_RSX_DIR}/gs_rsx_backend.cpp"
    ${RSX_SHADER_OBJECTS}
)
target_include_directories(gs_rsx PUBLIC
    "${PS3_PORT_PLATFORM_DIR}"
    "${PS3_PORT_RSX_DIR}"
    "${PS3_PORT_RUNTIME_DIR}"
    "${UPSTREAM_RT_DIR}/include"
)
target_compile_options(gs_rsx PRIVATE
    -O2
    -mminimal-toc
    $<$<COMPILE_LANGUAGE:CXX>:${GH_PS3_COMMON_CXX_FLAGS}>
    -Wno-unused-parameter
)
set_source_files_properties(
    "${PS3_PORT_RSX_DIR}/rsx_helpers.c"
    PROPERTIES COMPILE_OPTIONS "-O3"
)
set_source_files_properties(
    "${PS3_PORT_RSX_DIR}/gs_rsx_backend.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno;-fno-trapping-math"
)
target_link_libraries(gs_rsx PUBLIC ps2_runtime)

# -----------------------------------------------------------------------------
# 4. Compact Base Function Registry & Generated EE Code (10,599 functions)
# -----------------------------------------------------------------------------
set(COMPACT_REG_CPP "${PS3_PORT_PLATFORM_DIR}/compact_register_functions.cpp")
find_package(Python3 COMPONENTS Interpreter REQUIRED)

if(NOT EXISTS "${COMPACT_REG_CPP}")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${PS3_PORT_TOOLS_DIR}/compact_register.py"
                --input "${PS3_PORT_GENERATED_DIR}/register_functions.cpp"
                --output "${COMPACT_REG_CPP}"
        RESULT_VARIABLE _compact_res
    )
    if(NOT _compact_res EQUAL 0)
        message(FATAL_ERROR "compact_register.py failed with exit code ${_compact_res}")
    endif()
endif()

if(GH_PS3_OPT_CODEGEN AND GH_PS3_BUILD_GAME_CODE)
    set(PS3_PORT_CODEGEN_SRC_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_opt")
    set(PS3_PORT_CODEGEN_MOD_DIR "${PS3_PORT_CODEGEN_SRC_DIR}/modules")
    message(STATUS "God Hand PS3: running Pass 12 EE codegen optimizer -> ${PS3_PORT_CODEGEN_SRC_DIR}")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${PS3_PORT_TOOLS_DIR}/optimize_ee_codegen.py"
                --src-dir "${PS3_PORT_GENERATED_DIR}"
                --out-dir "${PS3_PORT_CODEGEN_SRC_DIR}"
                --sdk-inc "${UPSTREAM_SRC_DIR}/godhand/godhand_sdk_functions.inc"
                --hooks-cpp "${PS3_PORT_PLATFORM_DIR}/ps3_godhand_hooks.cpp"
        RESULT_VARIABLE _opt_codegen_res
    )
    if(NOT _opt_codegen_res EQUAL 0)
        message(FATAL_ERROR "optimize_ee_codegen.py failed with exit code ${_opt_codegen_res}")
    endif()
else()
    set(PS3_PORT_CODEGEN_SRC_DIR "${PS3_PORT_GENERATED_DIR}")
    set(PS3_PORT_CODEGEN_MOD_DIR "${PS3_PORT_MODULES_DIR}")
endif()

if(GH_PS3_BUILD_GAME_CODE)
    file(GLOB GH_BASE_SOURCES CONFIGURE_DEPENDS "${PS3_PORT_CODEGEN_SRC_DIR}/*.cpp")
    # Exclude giant upstream register_functions.cpp — replaced by compact_register_functions.cpp.
    list(FILTER GH_BASE_SOURCES EXCLUDE REGEX "/register_functions\\.cpp$")

    set(GH_HUGE_SOURCES "")
    set(GH_NORMAL_SOURCES "")
    foreach(src IN LISTS GH_BASE_SOURCES)
        file(SIZE "${src}" sz)
        if(sz GREATER GH_PS3_HUGE_SOURCE_BYTES)
            list(APPEND GH_HUGE_SOURCES "${src}")
        else()
            list(APPEND GH_NORMAL_SOURCES "${src}")
        endif()
    endforeach()

    list(LENGTH GH_NORMAL_SOURCES GH_NORMAL_COUNT)
    list(LENGTH GH_HUGE_SOURCES GH_HUGE_COUNT)
    message(STATUS "God Hand PS3: ${GH_NORMAL_COUNT} base functions (size-tuned -O2), ${GH_HUGE_COUNT} huge functions >${GH_PS3_HUGE_SOURCE_BYTES}B (-O2)")

    # Huge functions library (1 concurrent compile job to prevent RAM spikes on 7.5 GiB host).
    set(GH_HUGE_STUB "${CMAKE_CURRENT_BINARY_DIR}/generated/huge_stub.cpp")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
    file(WRITE "${GH_HUGE_STUB}.tmp" "namespace godhand { int ps3HugeStub() { return 0; } }\n")
    file(COPY_FILE "${GH_HUGE_STUB}.tmp" "${GH_HUGE_STUB}" ONLY_IF_DIFFERENT)

    add_library(godhand_game_code_huge STATIC ${GH_HUGE_SOURCES} "${GH_HUGE_STUB}")
    target_include_directories(godhand_game_code_huge PUBLIC "${PS3_PORT_CODEGEN_SRC_DIR}")
    target_link_libraries(godhand_game_code_huge PUBLIC ps2_runtime)
    target_compile_definitions(godhand_game_code_huge PRIVATE PS2X_PS3_OUTLINE_MEM=1)
    target_compile_options(godhand_game_code_huge PRIVATE ${GH_PS3_COMMON_CXX_FLAGS} ${GH_PS3_HUGE_OPT_FLAGS})
    set_target_properties(godhand_game_code_huge PROPERTIES
        JOB_POOL_COMPILE gh_huge
        UNITY_BUILD OFF
    )

    # Normal base functions + compact registration table
    add_library(godhand_game_code STATIC ${GH_NORMAL_SOURCES} "${COMPACT_REG_CPP}")
    target_include_directories(godhand_game_code PUBLIC "${PS3_PORT_CODEGEN_SRC_DIR}")
    target_link_libraries(godhand_game_code PUBLIC ps2_runtime godhand_game_code_huge)
    target_compile_definitions(godhand_game_code PRIVATE PS2X_PS3_OUTLINE_MEM=1)
    if(GH_PS3_ENABLE_PCH)
        # IMPORTANT: Do NOT pass -include before CMake's -include cmake_pch.hxx on GCC,
        # or GCC silently ignores the 120 MiB .gch PCH on every TU! Both shims live inside PCH.
        target_compile_options(godhand_game_code PRIVATE ${GH_PS3_COMMON_CXX_DEFS} ${GH_PS3_CODEGEN_OPT_FLAGS})
    else()
        target_compile_options(godhand_game_code PRIVATE ${GH_PS3_COMMON_CXX_FLAGS} ${GH_PS3_CODEGEN_OPT_FLAGS})
    endif()
    set_target_properties(godhand_game_code PROPERTIES
        JOB_POOL_COMPILE gh_codegen
        UNITY_BUILD ${GH_PS3_UNITY_BUILD}
        UNITY_BUILD_BATCH_SIZE ${GH_PS3_UNITY_BATCH_SIZE}
    )

    # Compile compact_register_functions.cpp quickly at -O1 without PCH/unity batching.
    set_source_files_properties("${COMPACT_REG_CPP}" PROPERTIES
        COMPILE_OPTIONS "-O1;-include;${PS3_THREAD_SHIM};-include;${PS3_C99_COMPAT_SHIM}"
        SKIP_PRECOMPILE_HEADERS ON
        SKIP_UNITY_BUILD_INCLUSION ON
    )

    if(GH_PS3_ENABLE_PCH)
        target_precompile_headers(godhand_game_code PRIVATE
            "${PS3_THREAD_SHIM}"
            "${PS3_C99_COMPAT_SHIM}"
            "${UPSTREAM_RT_DIR}/include/ps2_runtime_macros.h"
            "${UPSTREAM_RT_DIR}/include/ps2_runtime.h"
            "${PS3_PORT_PLATFORM_DIR}/ps3_fast_hooks_decl.h"
            "${PS3_PORT_CODEGEN_SRC_DIR}/ps2_recompiled_functions.h"
            "${PS3_PORT_CODEGEN_SRC_DIR}/ps2_recompiled_stubs.h"
            "${UPSTREAM_RT_DIR}/include/ps2_syscalls.h"
            "${UPSTREAM_RT_DIR}/include/ps2_stubs.h"
        )
    endif()
endif()

# -----------------------------------------------------------------------------
# 5. SNR2 Overlay Modules (Bring-up subset: mcport, event, r000 OR all 81)
# -----------------------------------------------------------------------------
set(GH_BRINGUP_MODULES event mcport r000)
file(GLOB GH_ALL_MODULE_PACKS CONFIGURE_DEPENDS "${PS3_PORT_CODEGEN_MOD_DIR}/*/*_pack.cpp")
list(SORT GH_ALL_MODULE_PACKS)

set(GH_SELECTED_MODULE_SOURCES "")
set(GH_SELECTED_MODULE_DECLS "")
set(GH_SELECTED_MODULE_REFS "")
set(GH_SELECTED_MODULE_COUNT 0)

foreach(packFile IN LISTS GH_ALL_MODULE_PACKS)
    get_filename_component(modDir "${packFile}" DIRECTORY)
    get_filename_component(modName "${modDir}" NAME)
    if(NOT GH_PS3_ALL_MODULES)
        if(NOT modName IN_LIST GH_BRINGUP_MODULES)
            continue()
        endif()
    endif()
    file(GLOB modSources CONFIGURE_DEPENDS "${modDir}/*.cpp")
    list(APPEND GH_SELECTED_MODULE_SOURCES ${modSources})
    string(APPEND GH_SELECTED_MODULE_DECLS "    extern const ModulePack kModulePack_${modName};\n")
    string(APPEND GH_SELECTED_MODULE_REFS "            &kModulePack_${modName},\n")
    math(EXPR GH_SELECTED_MODULE_COUNT "${GH_SELECTED_MODULE_COUNT} + 1")
endforeach()

set(GH_MODULE_INDEX_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/module_index.cpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE "${GH_MODULE_INDEX_CPP}.tmp"
    "// Generated by ps3-port/CMakeLists.txt (GH_PS3_ALL_MODULES=${GH_PS3_ALL_MODULES}). DO NOT EDIT.\n"
    "#include \"godhand/module_registry.h\"\n\n"
    "namespace godhand\n"
    "{\n"
    "${GH_SELECTED_MODULE_DECLS}\n"
    "    const ModulePack *const *modulePacks(size_t &count)\n"
    "    {\n"
    "        static const ModulePack *const packs[] = {\n"
    "${GH_SELECTED_MODULE_REFS}"
    "            nullptr\n"
    "        };\n"
    "        count = ${GH_SELECTED_MODULE_COUNT}u;\n"
    "        return packs;\n"
    "    }\n"
    "}\n"
)
file(COPY_FILE "${GH_MODULE_INDEX_CPP}.tmp" "${GH_MODULE_INDEX_CPP}" ONLY_IF_DIFFERENT)
message(STATUS "God Hand PS3: selected ${GH_SELECTED_MODULE_COUNT} SNR2 overlay module(s) (GH_PS3_ALL_MODULES=${GH_PS3_ALL_MODULES})")

set(GH_MODULE_LIB_TARGETS "")
if(GH_PS3_BUILD_GAME_CODE AND GH_SELECTED_MODULE_SOURCES)
    add_library(godhand_modules STATIC ${GH_SELECTED_MODULE_SOURCES})
    target_include_directories(godhand_modules PRIVATE "${UPSTREAM_SRC_DIR}" "${PS3_PORT_CODEGEN_SRC_DIR}")
    target_link_libraries(godhand_modules PUBLIC ps2_runtime)
    target_compile_definitions(godhand_modules PRIVATE PS2X_PS3_OUTLINE_MEM=1)
    if(GH_PS3_ENABLE_PCH)
        target_compile_options(godhand_modules PRIVATE -mminimal-toc ${GH_PS3_COMMON_CXX_DEFS} ${GH_PS3_CODEGEN_OPT_FLAGS})
    else()
        target_compile_options(godhand_modules PRIVATE -mminimal-toc ${GH_PS3_COMMON_CXX_FLAGS} ${GH_PS3_CODEGEN_OPT_FLAGS})
    endif()
    set(GH_PACK_FILES ${GH_SELECTED_MODULE_SOURCES})
    list(FILTER GH_PACK_FILES INCLUDE REGEX "_pack\\.cpp$")
    set_source_files_properties(${GH_PACK_FILES} PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    set_target_properties(godhand_modules PROPERTIES
        JOB_POOL_COMPILE gh_codegen
        UNITY_BUILD ${GH_PS3_UNITY_BUILD}
        UNITY_BUILD_BATCH_SIZE ${GH_PS3_UNITY_BATCH_SIZE}
    )
    if(GH_PS3_ENABLE_PCH)
        target_precompile_headers(godhand_modules PRIVATE
            "${PS3_THREAD_SHIM}"
            "${PS3_C99_COMPAT_SHIM}"
            "${UPSTREAM_RT_DIR}/include/ps2_runtime_macros.h"
            "${UPSTREAM_RT_DIR}/include/ps2_runtime.h"
            "${PS3_PORT_PLATFORM_DIR}/ps3_fast_hooks_decl.h"
            "${PS3_PORT_CODEGEN_SRC_DIR}/ps2_recompiled_functions.h"
            "${UPSTREAM_RT_DIR}/include/ps2_syscalls.h"
            "${UPSTREAM_RT_DIR}/include/ps2_stubs.h"
        )
    endif()
    set(GH_MODULE_LIB_TARGETS godhand_modules)
endif()

# -----------------------------------------------------------------------------
# 6. godhand_platform (PS3 Pad, Audio, VSync, Runtime Stubs, God Hand Hooks)
# -----------------------------------------------------------------------------
add_library(godhand_platform STATIC
    "${PS3_PORT_PLATFORM_DIR}/ps3_pad.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_audio.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_vsync.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_runtime_stubs.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_godhand_hooks.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_fmv_cri_hooks.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_sixty_fps.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_coop.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_premium_mod.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_coop_slingshot.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_azel_fix.cpp"
    "${UPSTREAM_SRC_DIR}/godhand/sha256.cpp"
    "${GH_MODULE_INDEX_CPP}"
)
target_include_directories(godhand_platform PUBLIC
    "${PS3_PORT_PLATFORM_DIR}"
    "${PS3_PORT_RUNTIME_DIR}"
    "${PS3_PORT_RSX_DIR}"
    "${UPSTREAM_SRC_DIR}"
    "${UPSTREAM_RT_DIR}/include"
    "${UPSTREAM_RT_DIR}/src/lib"
    "${UPSTREAM_RT_DIR}/src/lib/Kernel"
)
target_compile_options(godhand_platform PRIVATE
    -O2
    -mminimal-toc
    ${GH_PS3_COMMON_CXX_FLAGS}
    -Wall -Wextra -Wno-unused-parameter
)
set_source_files_properties(
    "${PS3_PORT_PLATFORM_DIR}/ps3_godhand_hooks.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_fmv_cri_hooks.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_sixty_fps.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_coop.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_premium_mod.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_coop_slingshot.cpp"
    "${PS3_PORT_PLATFORM_DIR}/ps3_azel_fix.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno;-fno-trapping-math"
)
target_link_libraries(godhand_platform PUBLIC ps2_runtime gs_rsx)

# -----------------------------------------------------------------------------
# 6b. Ahead-of-Time Compiled VU1 Microprograms (ps3-port/generated/vu1/*.cpp)
# -----------------------------------------------------------------------------
set(GH_VU1_TARGET "")
file(GLOB GH_VU1_SOURCES CONFIGURE_DEPENDS "${PS3_PORT_GENERATED_DIR}/vu1/*.cpp")
if(GH_VU1_SOURCES)
    list(LENGTH GH_VU1_SOURCES GH_VU1_COUNT)
    message(STATUS "God Hand PS3: ${GH_VU1_COUNT} AOT VU1 microprogram sources (-O3 AltiVec)")
    add_library(godhand_vu1_code STATIC ${GH_VU1_SOURCES})
    target_include_directories(godhand_vu1_code PRIVATE
        "${UPSTREAM_RT_DIR}/src/lib/vu"
        "${PS3_PORT_PLATFORM_DIR}"
        "${PS3_PORT_RUNTIME_DIR}"
        "${UPSTREAM_RT_DIR}/include"
        "${UPSTREAM_RT_DIR}/src/lib"
    )
    target_compile_definitions(godhand_vu1_code PRIVATE PS2X_PS3_VU1_AOT=1)
    target_compile_options(godhand_vu1_code PRIVATE
        -O3
        -mminimal-toc
        -fno-asynchronous-unwind-tables
        -fno-math-errno
        -fno-trapping-math
        ${GH_PS3_COMMON_CXX_FLAGS}
        -w
    )
    set_target_properties(godhand_vu1_code PROPERTIES
        UNITY_BUILD OFF
        JOB_POOL_COMPILE gh_codegen
    )
    target_link_libraries(godhand_vu1_code PUBLIC ps2_runtime)
    set(GH_VU1_TARGET godhand_vu1_code)
endif()

# -----------------------------------------------------------------------------
# 7. Final PS3 Executable (godhand_ps3.elf -> godhand_ps3.self + EBOOT.BIN)
# -----------------------------------------------------------------------------
if(GH_PS3_BUILD_GAME_CODE)
    add_executable(godhand_ps3 "${PS3_PORT_PLATFORM_DIR}/ps3_main.cpp")
    set_target_properties(godhand_ps3 PROPERTIES SUFFIX ".elf")

    target_compile_options(godhand_ps3 PRIVATE -O2 -mminimal-toc ${GH_PS3_COMMON_CXX_FLAGS} -Wall -Wextra -Wno-unused-parameter)
    if(GH_VU1_TARGET)
        target_compile_definitions(godhand_ps3 PRIVATE GODHAND_HAS_VU1_PROGRAMS=1)
    endif()
    if(GH_PS3_MAX_FRAMES GREATER 0)
        target_compile_definitions(godhand_ps3 PRIVATE GH_PS3_MAX_FRAMES=${GH_PS3_MAX_FRAMES})
    endif()
    if(GH_PS3_TIME_LIMIT_SECONDS GREATER 0)
        target_compile_definitions(godhand_ps3 PRIVATE GH_PS3_TIME_LIMIT_SECONDS=${GH_PS3_TIME_LIMIT_SECONDS})
    endif()

    target_link_options(godhand_ps3 PRIVATE
        "-T${PS3_PORT_DIR}/toolchain/lv2_godhand.ld"
        "-Wl,--no-multi-toc"
        "-Wl,--wrap=gettimeofday"
    )
    target_link_libraries(godhand_ps3 PRIVATE
        godhand_platform
        ${GH_VU1_TARGET}
        ${GH_MODULE_LIB_TARGETS}
        godhand_game_code
        godhand_game_code_huge
        godhand_game_code
        godhand_platform
        gs_rsx
        ps2_runtime
        ps2_iop
        rsx
        gcm_sys
        audio
        io
        sysutil
        sysmodule
        sysfs
        rt
        lv2
        m
    )

    set(GH_ELF_FILE      "$<TARGET_FILE:godhand_ps3>")
    set(GH_STRIPPED_ELF  "${CMAKE_CURRENT_BINARY_DIR}/godhand_ps3.stripped.elf")
    set(GH_SELF_FILE     "${CMAKE_CURRENT_BINARY_DIR}/godhand_ps3.self")
    set(GH_EBOOT_FILE    "${CMAKE_CURRENT_BINARY_DIR}/EBOOT.BIN")

    add_custom_command(TARGET godhand_ps3 POST_BUILD
        COMMAND "${PS3_SPRXLINKER}" "${GH_ELF_FILE}"
        COMMAND "${CMAKE_STRIP}" "${GH_ELF_FILE}" -o "${GH_STRIPPED_ELF}"
        COMMAND "${PS3_SPRXLINKER}" "${GH_STRIPPED_ELF}"
        COMMAND "${PS3_MAKE_SELF}" "${GH_STRIPPED_ELF}" "${GH_SELF_FILE}"
        COMMAND "${PS3_FSELF}" "${GH_STRIPPED_ELF}" "${GH_EBOOT_FILE}"
        COMMAND "${CMAKE_SIZE}" "${GH_STRIPPED_ELF}"
        COMMENT "Packaging godhand_ps3.self & EBOOT.BIN (sprxlinker + strip + make_self + fself)"
        VERBATIM
    )
endif()
