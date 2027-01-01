# System Architecture

**Mariachii was built from the ground up for PS5 and PS5 Pro.** The project implements its own ARM64→x64 CPU translator, microkernel, Direct Memory manager, parallel Vulkan renderer, clean-room SM86/SM53 shader compiler (`shader/native/`), GPU/CPU ASTC/BC3 codecs, ZBIC decompressor, and Host1x video bridge. See the [component notices](../NOTICE.md).

![Mariachii’s game loader, CPU and kernel, guest memory, parallel renderer and three-stage graphics pipeline](artwork/architecture.svg)

The [CPU translator](cpu-jit.md) shares compiled code across six emulated cores. The [kernel](kernel-and-threading.md) schedules game threads and handles system services. The [memory manager](memory-architecture.md) maps guest addresses and tracks writes.

The [graphics pipeline](gpu-architecture.md#frame-ownership-and-overlap) decodes commands in order and groups them into batches. The renderer and three helpers record commands in parallel. The renderer combines their work into one ordered submission. When the active frame’s data is protected, the producer can parse commands for the next frame during recording.

## Measured Frame Budget (60 fps = 16.7 ms, Workload A on PS5 Pro)

The table records a historical development run. Its timings apply to the sampled scenes and build. They do not establish sustained performance on other software, releases or hardware.

| Scene / Subsystem | Single-Threaded Baseline (Workload A @ 60 mode) | `PS5_Mariachii` (Verified `fc8e884`, 165s / 8,285–8,400 presents) | Primary Mechanism |
|---|---:|---:|---|
| **Menus / Selection Screens** | ~16–20 ms | **2.85–3.08 ms** CPU (`16.68 ms` locked VSync) | Lockless SVCs + Horizon LIFO `CoreSched` + O(1) caches |
| **Live 3D Scene (Steady-State, ~2,300 draws / 128 passes)** | 25–26 ms (~38–40 fps) | **`16.69 ms` median** (`avg_cpu = 11.63–11.89 ms`, `21+` consecutive `0/30` drop windows) | Basic-block MME64 JIT + prio-384 4W CBs + single-submit async uploads + early post-snapshot wakeup + PGO |
| **Heavy 3D Pack Scenes (`2,500–3,598` draws)** | 28–32 ms | **`16.75 ms` median** (`avg_cpu = 13.55 ms`, `avg_gpu = 5.10 ms`) | 2-bank zero-`WaitIdle()` static VB ring + `384 MiB` SSBO pool + `VK_EXT_descriptor_buffer` |
| **Host GPU (RDNA Pro via RADV)** | 8–12 ms | **5.10–5.32 ms** | `VK_KHR_dynamic_rendering` + zero-copy UNORM WSI + native sparse 2D-arrays + DCC |
| **Stage 1 Parse / VB / Tex / 4W Record** | ~21 ms (single core) | **~4.5 ms** parse + **~1.1 ms** VB + **~3.3 ms** tex + **~1.7 ms** 4W rec | Flat POD `DrawPacket`s + `128 MiB` UBO ring (later `288 MiB` 3-slice demand-sparse) + `544 MiB` 2-bank VB ring (later `512 MiB` VA demand-sparse) |

<details>
<summary>Historical PS5 Pro measurements</summary>

This overview preserves the early reference runs from the project README. Use the [gameplay audit](performance-audit.md) for the workload definitions, subsequent results and limitations. For current resource sizes and synchronization rules, see the [GPU architecture](gpu-architecture.md).

| Reference run | Observations |
|---|---|
| Workload A, three runs at 128–134 passes and 2,400–3,200 draws | Mean frame times of 16.68, 16.71 and 16.69 ms. The runs recorded 0, 1 and 0 stalls over 100 ms respectively. CPU time ranged from 9.8 to 11.2 ms and GPU time from 5.1 to 6.0 ms. |
| Workload B, main mode, presents 9060–9510 | 33.37 ms at swap interval 2, with about 5.6 ms of GPU work. The lighter alternate mode exercises a different workload. |
| Warm caches | Indexing 3,482 graphics shaders and 174 compute shaders took 1.5–1.9 ms. Dynamic vertex input reduced the pipeline count from 1,831 to about 1,022. |
| Texture uploads | Batched ASTC to BC3 conversion brought suspension time from 721 to 18.7 ms across 600 submissions. |
| Guest CPU | 7,580 MIPS on one thread and 29,470 MIPS on four. Inline counter reads took 9.9–10.3 ns. |
| Memory operations | Block-linear deswizzling reached 5.32 GB/s and AVX2 `memcmp` reached 59–60 GB/s. |

</details>

## Thread Topology Across 13 Logical CPUs

PS5 Pro exposes 13 logical CPUs (`cpu_mask=0x1fff`, ~6.5 physical Zen 2 cores across two 4-core CCXs). Hard thread pinning across arbitrary sibling pairs hurts Zen 2 performance, so Mariachii keeps dedicated critical lanes isolated (`kernel/deadline_sched.h`) while keeping guest cores uniform at priority `600` (`kPrioGuestUniform`) and enforcing Horizon `0..63` preemption in `CoreSched`:

| Tier / Priority (`scePthreadSetprio`) | Threads | CPUs | Role |
|---|---|---:|---|
| **Display (`340–355`, observer `390`)** | VSync ticker, flip driver, present | CPU `5` (`kDisplayCpu`) | Exclusive display / WSI `VK_KHR_swapchain` flip lane (never shared with guest/workers/audio) |
| **Critical (`384`)** | Frame producer (Stage 1) | CPU `12` (`kSoloCpu`) | Parses GPFIFO and MME64, seals the arena, and plans geometry |
| **Critical (`384`)** | Renderer + 3 recording helpers | CPUs `11, 9, 7, 3` | Renderer on CPU `11` owns resource resolution, runs Worker 0 inline, and submits commands; Workers 1–3 record in parallel on CPUs `9, 7, 3` |
| **Audio (`550`)** | Audio output | CPU `1` (`kAudioCpu`) | Dedicated off CPUs `5` and `12` so `audren:u` / `audout:u` grains never stall behind Stage 1 or flip timing |
| **Guest (`600` uniform)** | Guest Cores `0–5` | Even lanes `{0, 2, 4, 6, 8, 10}` | Run guest A64 threads via shared `1024 MiB` lazy-committed RX/RW A64 JIT cache |
| **Background (`610–730`, `385` when promoted)** | Shader / ACO & memory maintenance | CPUs `12, 1` (`kBackgroundCpuMask`) & spare lanes | Stage-A (`610`), background ACO (`620`), zero-unit stock (`650`), zstd packer (`710`), prefetch/memdiag (`730`); promoted to `385` when blocking |

## Reuse vs. Build-From-Scratch Boundary (4-Pillar Semantic Layer)

Mariachii implements its entire 60 FPS parallel PS5-native runtime and hardware semantic stack cleanly from the ground up:

| Component | Strategy | Location |
|---|---|---|
| **PS5_Mesa (RADV + ACO) & PS5_Vulkan** | **Our open-source companion repos** (`libvulkan_radeon.ps5.a` + open runtime/packaging) | Open-source PS5 RADV (`VK_EXT_descriptor_buffer`, `VK_KHR_dynamic_rendering`, `VK_KHR_display` WSI, native sparse residency) + `PS5_Vulkan` open `libc.prx` stub/title packaging |
| **Tegra Register & Format Semantics (Pillar 1)** | **Clean-room Maxwell/Ampere rules** | `gpu/tegra_regs.h`, `gpu/stage1_*`, `shader/pipeline_cache.cpp` |
| **Tegra Block-Linear Math & Sparse Textures (Pillar 2)** | **Reuse pure math + PS5-native GPU ASTC/BC3 & sparse** | `gpu/tegra_swizzle.{h,cpp}`, `gpu/texture_cache.{h,cpp}`, `gpu/astc_gpu_shaders.h` |
| **Shader Compiler** | **Clean-room SM86/SM53 SASS → SPIR-V 1.5** | `shader/native/` (`maxwell{,_mem,_alu}.cpp`), `shader/nx2_sass_compiler.{h,cpp}` (feeds RADV ACO/GPL directly via 3-TU `shader/pipeline_cache{,_compute,_gpl}.cpp`) |
| **GPU Parallel Engine (Pillar 3)** | **Built from scratch for PS5 Pro** | 8-TU `gpu/stage1_*`, `gpu/mme64_jit.*`, modular `gpu/parallel_recorder_*` (lean `<= 1,100L` public header), `gpu/ubo_ring.*` (`288 MiB` 3-slice demand-sparse UBO ring) |
| **Hardware Video (Host1x)** | **Self-contained Host1x / NVDEC / VIC** | `video/host1x_{cdma,nvdec,vic}.{h,cpp}` (H.264 / VP9 decoding & VIC compositing) |
| **CPU JIT** | **Built from scratch** | 9-TU `cpu/a64_jit*` (split scalar FP + 4 AdvSIMD units), `cpu/x64_emitter.*`, `cpu/jit_memory.*` (shared `1024 MiB` lazy-committed RX/RW cache) |
| **Memory & HLE Kernel / Services** | **Built from scratch (hardware-verified)** | 6-TU `memory/guest_memory*`, 5-TU `kernel/microkernel*`, `kernel/clock_domains.h`, lean `kernel/ipc_hle.h` (`<= 1,100L`) + thin `kernel/ipc_hle.cpp` (`<= 2,500L`) + modular `kernel/ipc_*`, `loader/*` |
| **Launcher, Overlay & Keyboard UI** | **Built from scratch (SDF Vulkan UI)** | `ui/` (`Jardín`/`Sol`/`Cristal` overlay, Jardin Keyboard `swkbd` HLE, controller viewer, GameDB) |

## Actual Directory Structure

```text
PS5_Mariachii/
├── AGENTS.md                 # Contributor & AI agent rules, golden laws, debugging & anti-patterns
├── CMakeLists.txt            # Top-level PS5 Payload SDK + RADV + native shader compiler build
├── audio/                    # Guest audio mixer (audren / audout) and audio shim
├── cpu/                      # Shared-cache A64->x64 JIT, x64 emitter, RX/RW direct-memory allocator, TranslationPlan
├── design/                   # Architecture and versioned target checkpoint design notes
├── docs/                     # Architecture blueprints, platform facts, release guides, lessons & roadmap
├── gpu/                      # Stage 1 MME64 JIT, Tegra regs/swizzle, 4W ParallelRecorder, TextureCache, GPU ASTC/BC3, VkContext
├── host/                     # Linux host test harness, .mframe/.mseq replay runner, shader corpus sweep, A64 fuzz & CTest suite
├── hot_modules/              # Native PS5 ELF64 hot-swappable policy & probe modules for tools/hot_lab.py
├── kernel/                   # 6-core Switch 2 microkernel, deadline scheduler, lockless SVCs, CMIF/TIPC HLE (nx2:*)
├── loader/                   # Multi-NSO (rtld+main+subsdk+sdk), NRO0, NUP/PFS0, seekable lz4b/Zstd, cached Virtual RomFS
├── memory/                   # 256 GiB fastmem window (0xa0_0000_0000), 24 GiB virtual backing (0x82_0000_0000), 64 KiB units & ColdReserve
├── platform/                 # Open Payload SDK bindings, rdtsc clock, AVX2 memcmp, pad, videoout, hot config & toolchain
├── shader/                   # Clean-room SM86/SM53 SASS -> SPIR-V 1.5 compiler, SPIR-V builder, RADV ACO PipelineCache
├── src/                      # Entry point (main.cpp), retail bring-up (live_bringup.cpp), phase self-tests
├── state/                    # State archive, checkpoint, process, and RAM snapshot/restore support
├── tests/                    # Self-contained open-source ounce-devkit (.nro) conformance tests
├── tools/                    # build.sh, pgo_pipeline.py, hot_lab.py, package_release.py, package_homebrew.py, link-title.sh
├── ui/                       # GPU-accelerated 2D SDF Vulkan frontend, Library Manager, Jardín/Sol/Cristal overlay, Jardin Keyboard, GameDB
└── video/                    # Host1x CDMA, NVDEC (H.264/VP9), and VIC hardware video pipeline
```
