# HLE Kernel, Timing & Threading

In baseline 60-fps trace measurements (`chain60.bin`), traditional host-kernel HLE overhead on the non-JIT guest critical path took **~7.0 ms/frame**:
- Kernel / SVCs (434 calls): **1.58 ms** (dominated by `SignalToAddress` `0x35` at 0.465 ms / 3.20 µs per call, and `SleepThread` `0x0b` at 0.317 ms / 1.18 µs per call)
- Guest sleeps (62 calls): **1.32 ms**
- Cached memory writes (`OnCPUWrite`): **1.28 ms**
- Wait: IPC (4 calls): **0.95 ms**
- Ready without a core + yields: **1.76 ms** (0.40 ms host wake-up at 3.9 µs avg; 1.36 ms guest core-sharing)

**PS5_Mariachii** eliminates the unnecessary kernel/scheduling tax while keeping exact guest semantics.

> **Live Implementation Status (`kernel/microkernel.cpp`, `kernel/deadline_sched.h`, `kernel/ipc_hle.cpp`, `src/live_bringup.cpp`):**
> - 6-core Switch 2 microkernel + lockless bucketed `SVC 0x34`/`0x35` (`WaitForAddress`/`SignalToAddress`, `0.10–0.30 µs`), `ArbitrateLock`/`Unlock` (`4096` arbiter buckets), `CreateThread`, `MapSharedMemory`, and `rdtsc` clocks (`10.5 ns` vs `818 ns` kernel).
> - Full CMIF/TIPC HLE for complex multi-module NX2 applications (`sm:`, `nx2:vi2`, `nx2:gpu`, `nx2:gsv`, `nx2:syncpt`, `nx2:vdec`, `nvdrv`, `fsp-srv` cached RomFS, `appletOE` + `swkbd` `LibraryApplet 0x11` Jardin Keyboard, `hid` DualSense, `time:u`, `audren:u`/`audout:u`, `ssl`, `nifm`, `apm`, `pctl`, `acc:u0`, `ectx:aw`, `lm`).
> - **Important GPU Sync Note:** `nx2:gpu` syncpoint signaling and `nx2:vi2` `QueueBuffer` / `Present` handoff directly govern whether guest CPU threads can overwrite in-flight dynamic VBs/TICs before `ParallelRecorder` reads them.

## 1. Lockless User-Space SVC Fast Paths

A pure user-space HLE SVC on Zen 2 should take **200–500 ns**, not 3.2 µs:
- **`svcSignalToAddress` (`0x35`) & `svcWaitForAddress` (`0x34`):** Maintain a per-address-bucket spinlock/hash table (`4096` buckets, `kArbBuckets = 4096` in `kernel/microkernel.h`) instead of taking a global `KScopedSchedulerLock`. When `SignalToAddress` finds no waiters in its bucket (common case), it returns in **< 150 ns** with zero global lock contention and zero reschedule.
- **`svcArbitrateLock` / `svcArbitrateUnlock` / `svcSignalProcessWideKey`:** Same bucketed wait-queue fast path — avoid full kernel scheduler lock and context-switch checks when uncontended.
- **`svcSleepThread(0)` (Yield):** Fast-path check if another runnable thread of equal/higher priority exists on the same core; if not, return immediately without entering the scheduler lock.
- **`svcSleepThread(ns)` (Short sleeps, e.g. 20 µs):** Use calibrated `rdtsc` spin-wait for sleeps ≤ 50 µs on idle cores rather than blocking through host `nanosleep`/condvar timedwait.

## 2. Counter-Based Clocks Everywhere

- Wrap **both** `CLOCK_MONOTONIC` and `CLOCK_REALTIME` (anchored to the kernel clock once per second, never stepping backward) so no library, service, or RADV path ever pays the 826 ns `clock_gettime` syscall.
- Guest `CNTPCT_EL0` reads `rdtsc` inline inside JIT code.
- **Target frame rate (`kernel/frame_pace.h`, quick menu → Tools, dev `pace_target_fps`):** a benchmark control that replaces the cadence a guest presents at (its swap interval and refresh request) with 30, 60 or 120 frames per second. Guests are paced in vsync ticks, so 30 and 60 only change how many ticks a frame is held for, and 120 also runs the vsync ticker at two ticks per display period. The guest clock, audio rate and reported display refresh never change, so a title that steps its simulation once per frame changes speed while its audio does not. On a 59.94 Hz output a 120 target renders every frame and flips one per refresh; on a 119.88 Hz output it flips on every vblank. A frame that misses its tick is paced as soon as it is ready and is never skipped.

## 3. Zen 2 CPU Isolation & Deadline-Aware Scheduling

- PS5 Pro benchmarks proved that arbitrary hard-pinning across sibling pairs hurts performance, whereas leaving display/audio/Stage 1 unisolated causes WSI flip misses and audio glitches under `SCHED_FIFO`.
- In `kernel/deadline_sched.h`, Mariachii isolates dedicated lanes while keeping guest peer threads uniform and preempted by `CoreSched`:
  1. **Exclusive Display (`CPU 5`, `kDisplayCpu`):** `vsync-ticker` (`340`), `videoout_flip_thread` (`350`), `PresentThreadLoop` (`355`), and `flip_observer` (`390`). Guest threads, Stage 2 workers, background shader compilers, audio, and memory maintenance never touch CPU 5.
  2. **Stage 1 Solo Non-SMT (`CPU 12`, `kSoloCpu`):** Stage 1 GPFIFO/MME64 producer at `384` (`kPrioFrameCritical`), sharing CPU 12 only with preemptible background maintenance (`650–730`).
  3. **Renderer & 4 Stage 2 Workers (`CPUs 11, 9, 7, 3` at `384`):** Renderer on CPU `11` (`kRendererCpuMask`, running Worker 0 inline) and Workers 1–3 on CPUs `{9, 7, 3}`.
  4. **Audio (`CPU 1`, `kAudioCpu` at `550`):** Dedicated off CPUs `5` and `12` so `5.33 ms` `audren:u`/`audout:u` grains never stall behind Stage 1 or HDMI flips.
  5. **Guest Cores `0–5` (even lanes `{0, 2, 4, 6, 8, 10}`, uniform `600`):** Horizon `0..63` preemption is enforced by `CoreSched`, with `GuestDispatchMask` allowing a spare SMT assist lane only when a core has a single FIFO lane.
  6. **Background & Deadline Promotion (`DeadlineBudget` & `SleepSpinBudget`):** Background Stage-A (`610`), ACO (`620`), stock (`650`), packer (`710`), and prefetch/memdiag (`730`) throttle below `4.0 ms` frame headroom (resuming at `5.0 ms`) and promote blocking shader/residency waits to `kPrioUrgentPromoted = 385`. `SleepSpinBudget` bounds short tail spins (`<= 200 µs`) with a quiet period so guest FIFO peers are never starved.

## 4. HLE Service Boundaries

The add-on service can identify a local package’s base ID. Count and list return an empty inventory because the service cannot prepare or mount add-ons. A player profile or file on disk does not establish ownership. Preparation, mounting and unimplemented rights requests return unsupported. Both session and domain purchase managers report no purchase information and generate no purchase notifications. Test these boundaries with `mariachii_local_content_status`. The loader still combines local files automatically and cannot verify the right to use an additional layer.

- Implement clean-room Switch 2 (`nx2:*`) Horizon services (`nx2:vi2`, `nx2:gsv`, `nx2:gpu`, `nx2:vdec`, `nvdrv`, `fs`, `hid`, `audio`, `swkbd` `LibraryApplet 0x11`, `ssl`, `nifm`) verified against hardware conformance tests.
- **Async present decoupling:** Keep the presenting thread (`t30` / `vi2`) lightweight so it never blocks a guest worker core (a heavyweight present thread stalls its target core by 0.21 ms/frame plus 0.50 ms of kernel time).
- **Never write/rename on `/data` during gameplay:** Buffer save writes, shader caches, AOT caches, and texture store indices in memory and flush cleanly at session end (avoids PS5's ~2 s global `/data` I/O stall).
