# Changelog

All notable changes to Aimmy2 are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — 2026-05-11

Comprehensive audit pass covering correctness, reliability, thread-safety, performance,
and code-hygiene across the AI loop, capture, input, and config layers.

### Fixed — Critical Correctness Bugs

- **Sticky-aim was selecting the wrong target every frame.**
  `HandleStickyAim` STEP 1 compared the image-space crosshair (`IMAGE_SIZE / 2`, ~320 for a
  640 model) against absolute screen coordinates from candidates (~960 for a centered
  detection). The "closest to crosshair" pick was systematically wrong — typically the
  leftmost detection. Now uses image-space via `CenterXTranslated * IMAGE_SIZE` so both
  operands are in the same coordinate space.
- **NMS was suppressing cross-class targets.** Multi-class models lost a lower-confidence
  detection of class A whenever any higher-confidence box of class B overlapped. NMS now
  skips the IoU check when `ClassId` differs.
- **`Dispose()` could crash with `IMAGE_SIZE = 0`.** The lock-then-set-flag in `Dispose`
  triggered the size-change branch with `_pendingImageSize` still at its default 0, producing
  `new float[0]` and crashing on shutdown. The bogus flag set is removed.
- **Sticky-aim state survived image-size changes** holding absolute coordinates from the
  previous detection box geometry. Now `ResetStickyAimState()` runs in the size-change
  block, gated on `_pendingImageSize > 0`. `_pendingImageSize` is cleared after consumption
  to prevent stale re-apply.
- **Perlin Noise movement path produced all zeros.** The permutation table was
  `new int[512]` and never seeded, so `Noise()` always returned 0. Now seeded with Ken
  Perlin's canonical permutation, mirrored to 512 entries.
- **`RequestSizeChange(newSize)` discarded its argument.** Image Size dropdown changes
  did nothing at runtime. Now stored in `_pendingImageSize` and applied at the next AI loop
  iteration boundary.
- **`bin/images` directory was never created.** `Collect Data While Playing` would throw
  `DirectoryNotFoundException` on first frame save. Added to
  `SaveDictionary.EnsureDirectoriesExist`.
- **`NaN` or `Infinity` in a saved config disabled the FOV filter entirely.** A hand-edited
  `"FOV Size": NaN` survived `Math.Clamp` (which returns NaN for NaN input), causing every
  NaN comparison in the FOV cull to return false — every detection passed. `ValidateSettings`
  now snaps NaN/Infinity to the midpoint of the valid range.
- **DenseTensor buffer was not bounds-checked** in `PrepareKDTreeData`. A model with
  mismatched class metadata could read past the span end and throw `IndexOutOfRangeException`,
  which the AI loop classifies as a generic failure (not ONNX), burning through the failure
  budget without triggering session rebuild. Now validates
  `span.Length >= (4 + NUM_CLASSES) * stride` upfront with a clear error message.

### Fixed — Threading and Reliability

- **`async void AiLoop` is now `async Task AiLoop()`** wrapped in a dedicated AboveNormal-priority
  thread via `GetAwaiter().GetResult()`. Exceptions are observable; an outer thread-level
  try/catch logs anything that escapes the per-iteration handler.
- **AI loop catch-storm.** A persistent error (DML device lost, dispatcher dead) used to log
  every iteration at 60-200 Hz, filling `debug.txt` in seconds. The catch now: deduplicates
  identical messages, logs only at checkpoints (1, 10, 100), applies exponential backoff
  (10 ms → capped at 1000 ms), disables Aim Assist after 100 consecutive failures.
- **DirectML device-lost session rebuild.** On `OnnxRuntimeException` (GPU TDR, sleep,
  driver reset), the loop now rebuilds the `InferenceSession` using the original model path
  and execution provider. Bounded at 3 attempts per incident; counter resets on success.
  Exhaustion now immediately disables Aim Assist instead of entering a silent no-target spin.
- **DXGI reinit-storm.** Display unplug or UAC desktop triggered a full DXGI enumerate /
  create / duplicate every 16 ms at 60-200 Hz. `HandlePendingDisplayChanges` now uses
  exponential backoff (100 ms → 5 s) with checkpoint logging.
- **`OnDisplayChanged` cross-thread disposal race.** Removing the per-frame `Bitmap.Clone()`
  exposed this: `OnDisplayChanged` ran on the threadpool ContinueWith and synchronously
  disposed `directXBitmap` while the AI thread might be mid-`LockBits` on that exact bitmap.
  AV-fault or GDI+ corruption. The event handler now just sets the pending flag and clears
  validity; actual disposal runs on the AI thread between iterations.
- **Empty `catch` in `HandlePendingDisplayChanges`** swallowed display-reinit failures
  silently. Now logs the exception and the retry remains armed.
- **Non-atomic config writes.** A crash mid-save left a zero-length cfg. `SaveDictionary.WriteJSON`
  now writes to `*.tmp` and `File.Move(overwrite: true)` (atomic on NTFS). `LoadJSON` failures
  back up the bad file to `*.broken-{timestamp}` instead of silently overwriting user data
  with defaults, and the original error is logged.
- **Global state dictionaries are now thread-safe.** All `Dictionary<string, dynamic>`
  state bags in `Aimmy2.Class.Dictionary` migrated to `ConcurrentDictionary`. Consumer
  signatures (`WriteJSON`, `LoadJSON`, `ApplySliderValues`, `ApplyDropdownValues`) relaxed
  to `IDictionary<string, dynamic>` so both concrete types work.
- **`InputBindingManager` hardened.** `bindings` dictionary is now `ConcurrentDictionary`;
  every hook callback body wraps in a `HookSafe` try/catch with disposal guard.
  Uncaught exceptions on the Win32 low-level hook thread can exceed `LowLevelHooksTimeout`
  and silently de-register the hook entirely.
- **Keybind handlers dispatched to UI thread.** `HandleModelSwitch`, `ApplyDynamicFOV`, and
  `HandleEmergencyStop` were called directly on the hook thread, touching `DependencyProperty`
  writes and `BeginAnimation` — cross-thread access exceptions. Now wrapped in
  `Dispatcher.BeginInvoke`.
- **Shutdown ordering reversed.** `Window_Closing` used to close FOV/DPW windows before
  disposing the AI manager; the AI thread kept pumping `BeginInvoke` against closed windows
  producing NRE storms. The AI manager is now disposed first.
- **`MouseManager` screen dimensions** were captured as `static readonly` at class load
  time. Stale on resolution / display change. Now read from `DisplayManager` live each call.
- **`async void UpdateFOV` → `async Task UpdateFOV()`** and properly awaited inside the
  AI loop.
- **Cached-frame use-after-dispose.** `GetCachedFrame` could race with `DisposeDxgiResources`,
  producing NRE or `ArgumentException` from GDI+. Replaced with a `TryReturnLastDirectXFrame`
  helper using validity flag tracking; the persistent buffer is returned on transient errors
  if its bounds match the requested region.
- **`UpdateOverlay` dispatcher freeze.** The `_overlayDispatchPending` flag was set
  *before* `BeginInvoke` and reset only inside the lambda's `finally`. A synchronous throw
  from `BeginInvoke` (dispatcher shutting down) left the flag at 1 forever, silently freezing
  all subsequent overlay updates. Now wrapped in try/catch that resets the flag on any
  synchronous throw.

### Added

- **Non-Maximum Suppression (NMS).** Per-class greedy NMS at IoU 0.45 in the detection
  pipeline. Prevents duplicate detections of the same target from causing sticky-aim jitter.
- **`ValidateSettings()`** clamps all slider settings to safe ranges after loading a config.
  Uses `Convert.ToDouble` for robust numeric coercion and handles NaN/Infinity.
- **Dispatcher coalescing** for overlay updates. `_overlayDispatchPending` `Interlocked` CAS
  flag caps the dispatcher queue at depth 1 — if the UI thread hitches, subsequent updates
  are dropped rather than queueing into a catch-up storm.
- **Overlay rate limit** to ~60 Hz via `Stopwatch`. No point updating the ESP overlay faster
  than the monitor refresh rate. Combined with `BeginInvoke` (non-blocking) replacing the
  former blocking `Invoke`, this keeps the AI loop running.
- **`Prediction` class** extracted to its own file (`Aimmy2/AILogic/Prediction.cs`).

### Changed — Performance

- **DenseTensor span access in `PrepareKDTreeData`.** Cast the ONNX output to
  `DenseTensor<float>` and index `Buffer.Span` directly. Eliminates ~0.5-1.0 ms/frame of
  virtual indexer + bounds-check overhead at `NUM_DETECTIONS = 8400`. Fallback path
  preserved for non-dense tensors.
- **Reusable prediction list backing.** `PrepareKDTreeData` now `Clear()`s and reuses a
  field-backed `List<Prediction>` instead of allocating a fresh ~67 KB array each frame.
- **Frame clone elimination.** `ScreenGrab` was calling `Bitmap.Clone()` 1-3 times per
  frame (~1.6 MB allocation + memcpy each). At 200 Hz that's ~320 MB/s of pure GC pressure.
  `DirectX()` and `GDIScreen()` now return the persistent buffer directly; the AI loop
  caller no longer disposes the frame. `SaveFrame` clones internally for the rare save-to-disk
  path.
- **Parallel.For size gate** in `BitmapToFloatArrayInPlace`. For `IMAGE_SIZE < 512` the
  partitioner + dispatch overhead exceeded the speedup AND contended with ONNX intra-op
  threads on the same pool. Now sequential below the threshold; parallel at 512+.
- **`MathUtil` inner-loop pointer fix.** The `p += 16` post-increment was being silently
  defeated by a `byte* p = row + (x * bytesPerPixel)` recompute at the top of each batch.
  `p` now advances linearly outside the inner recompute, and the scalar tail also advances
  the pointer in-line.
- **`ShalloePredictionV2` history.** Switched from `List<int>` with `RemoveAt(0)` (O(n)
  dequeue) to `Queue<int>` (O(1)).

### Removed

- `_bitmapBuffer` — 1.17 MB allocation that was declared, allocated, and nulled but never
  read.
- `_targetLockScore`, `LOCK_SCORE_DECAY`, `LOCK_SCORE_GAIN`, `MAX_LOCK_SCORE` — a fake
  sticky-aim state machine: 4 mutation sites, 0 reads, 0 conditional branches consumed it.
- `PlayerFound` field — declared, never written, never read.
- `_notificationShown`, `_lastStrideMatch`, `_lastSrcStride`, `_lastDstStride` — four
  unused fields in `CaptureManager` (all CS0414 warnings).
- `_gdiBitmapValid`, `_gdiBitmapBounds` — added during the frame-clone refactor but never
  read by any path.
- **`Supercluster.KDTree` package** — `PackageReference` still in csproj but the KD-tree
  was replaced with a linear search long ago; comment `//kdtree was replaced with linear search`
  proved it.
- **`Vortice.Direct3D12` package** — referenced but no D3D12 code anywhere in the codebase.
- **`MessageBox.Show` in `SaveDictionary`** — library code that pops up modal UI on every
  IO error. Replaced with `LogManager.Log`.
- Dead pointer-arithmetic comments, joke comments, "// taylor" / "//KDpoints" / "// is it
  really kdtreedata though" / unactionable "revise" TODOs throughout `AIManager.cs` and
  `PredictionManager.cs`.
- The `useMousePosition` parameter on `GetClosestPrediction` (declared, never used).

### Build / Dependencies

- Both Debug and Release configurations build at 0 errors. Warnings dropped from 167+ to
  ~159 after dead-code removal (the remaining warnings are pre-existing nullability
  warnings in code outside the audit scope).
- Build output is ~84 MB self-contained via Costura.Fody (DirectML and ONNX Runtime
  native DLLs are not embedded).

### Known Issues / Deferred

The following were identified during the audit and intentionally deferred. They are real
but either require measurement on real hardware or constitute multi-week refactors:

- `AIManager` (~1395 lines) and `MainWindow.xaml.cs` (~48 KB) god-class decomposition.
- Strongly-typed settings (replacing `ConcurrentDictionary<string, dynamic>` everywhere
  with a typed model + string-key enum).
- Namespace unification (`AILogic` vs `Aimmy2.AILogic` mixed across files).
- Kalman filter rewrite (current implementation is a simplified velocity estimator;
  works well in practice for the 100 ms prediction window).
- `TryReturnLastDirectXFrame` only checks `Width`/`Height`, not `Left`/`Top`. If the
  detection box moves while keeping the same size (e.g., "Closest to Mouse" mode with
  the user moving the mouse), returns stale pixels for one frame.
- `DirectX()` bypasses the `HandlePendingDisplayChanges` backoff when handling its own
  device-lost path inline.
- SIMD rewrite of `BitmapToFloatArrayInPlace` — needs real-hardware benchmark per
  IMAGE_SIZE bucket.
