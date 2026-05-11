using AILogic;
using Aimmy2.Class;
using Class;
using InputLogic;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Newtonsoft.Json.Linq;
using Other;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.CompilerServices;
using System.Windows;
using Visuality;
using static AILogic.MathUtil;
using static Other.LogManager;

namespace Aimmy2.AILogic
{
    internal class AIManager : IDisposable
    {
        #region Variables

        private int _currentImageSize;
        private readonly object _sizeLock = new object();
        private volatile bool _sizeChangePending = false;

        private int _pendingImageSize;
        public void RequestSizeChange(int newSize)
        {
            lock (_sizeLock)
            {
                _pendingImageSize = newSize;
                _sizeChangePending = true;
            }
        }

        // Dynamic properties instead of constants
        public int IMAGE_SIZE => _currentImageSize;
        private int NUM_DETECTIONS { get; set; } = 8400; // Will be set dynamically for dynamic models
        private bool IsDynamicModel { get; set; } = false;

        // Public static property to check if current loaded model is dynamic
        public static bool CurrentModelIsDynamic { get; private set; } = false;
        private int ModelFixedSize { get; set; } = 640; // Store the fixed size for non-dynamic models
        private int NUM_CLASSES { get; set; } = 1;
        private Dictionary<int, string> _modelClasses = new Dictionary<int, string>
        {
            { 0, "enemy" }
        };
        public Dictionary<int, string> ModelClasses => _modelClasses; // apparently this is better than making _modelClasses public
        public static event Action<Dictionary<int, string>>? ClassesUpdated;
        public static event Action<int>? ImageSizeUpdated;
        public static event Action<bool>? DynamicModelStatusChanged;

        private const int SAVE_FRAME_COOLDOWN_MS = 500;

        private DateTime lastSavedTime = DateTime.MinValue;
        private List<string>? _outputNames;
        private RectangleF LastDetectionBox;
        private KalmanPrediction kalmanPrediction;
        private WiseTheFoxPrediction wtfpredictionManager;

        // Overlay rate-limiting — cap ESP/confidence updates at ~60 Hz
        private readonly Stopwatch _overlayUpdateStopwatch = Stopwatch.StartNew();
        private const double OVERLAY_UPDATE_INTERVAL_MS = 16.67;

        // Dispatcher coalescing — at most one UpdateOverlay BeginInvoke in the dispatcher queue
        // at a time. When the UI thread hitches (GC, layout, DPI), this prevents the queue from
        // growing unbounded and producing a catch-up storm of stale overlay updates.
        private int _overlayDispatchPending = 0;

        // Display-aware properties
        private int ScreenWidth => DisplayManager.ScreenWidth;
        private int ScreenHeight => DisplayManager.ScreenHeight;
        private int ScreenLeft => DisplayManager.ScreenLeft;
        private int ScreenTop => DisplayManager.ScreenTop;

        private readonly RunOptions? _modeloptions;
        private InferenceSession? _onnxModel;

        private Thread? _aiLoopThread;
        private volatile bool _isAiLoopRunning;

        // Per-iteration error tracking — keeps the loop from spamming the log + thrashing the disk
        // when an exception fires every frame (e.g. DML device lost, dispatcher shut down).
        private int _consecutiveLoopFailures = 0;
        private string _lastLoopError = "";
        private const int MAX_CONSECUTIVE_LOOP_FAILURES = 100;

        // ONNX session rebuild on DirectML device-lost (GPU TDR, OS hibernate, driver reset).
        // Without this, _onnxModel.Run() throws OnnxRuntimeException every frame forever after
        // the GPU resets, and the loop just logs and backs off.
        private string? _modelPath;
        private bool _lastUsedDirectML = true;
        private int _consecutiveOnnxFailures = 0;
        private int _sessionRebuildAttempts = 0;
        private const int ONNX_FAILURES_BEFORE_REBUILD = 5;
        private const int MAX_SESSION_REBUILDS = 3;

        // Sticky-Aim
        private Prediction? _currentTarget = null;
        private int _consecutiveFramesWithoutTarget = 0;
        private const int MAX_FRAMES_WITHOUT_TARGET = 3; // Allow 3 frames of target loss

        // Enhanced Sticky Aim State
        private float _lastTargetVelocityX = 0f;
        private float _lastTargetVelocityY = 0f;
        private const float REFERENCE_TARGET_SIZE = 10000f; // Reference area for "close" targets (approx 100x100)
        private int _framesWithoutMatch = 0;           // Consecutive frames where current target wasn't found

        private double CenterXTranslated = 0;
        private double CenterYTranslated = 0;

        // Benchmarking
        private int iterationCount = 0;
        private long totalTime = 0;

        private int detectedX { get; set; }
        private int detectedY { get; set; }

        public double AIConf = 0;
        private static int targetX, targetY;

        // Pre-calculated values - now dynamic
        private float _scaleX => ScreenWidth / (float)IMAGE_SIZE;
        private float _scaleY => ScreenHeight / (float)IMAGE_SIZE;

        // Tensor reuse (model inference)
        private DenseTensor<float>? _reusableTensor;
        private float[]? _reusableInputArray;
        private List<NamedOnnxValue>? _reusableInputs;

        // Reusable list backing for PrepareKDTreeData. Avoids allocating an ~67KB backing array
        // and triggering a list-grow each frame. Sized to the max NUM_DETECTIONS we'll see (8400
        // for a 640 model). Clear() before each populate; caller holds the reference only for the
        // duration of the current frame.
        private List<Prediction> _reusableKDPredictions = new(8400);

        // Benchmarking
        private readonly Dictionary<string, BenchmarkData> _benchmarks = new();
        private readonly object _benchmarkLock = new();


        private readonly CaptureManager _captureManager = new();
        #endregion Variables

        #region Benchmarking

        private class BenchmarkData
        {
            public long TotalTime { get; set; }
            public int CallCount { get; set; }
            public long MinTime { get; set; } = long.MaxValue;
            public long MaxTime { get; set; }
            public double AverageTime => CallCount > 0 ? (double)TotalTime / CallCount : 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private IDisposable Benchmark(string name)
        {
            return new BenchmarkScope(this, name);
        }

        private class BenchmarkScope : IDisposable
        {
            private readonly AIManager _manager;
            private readonly string _name;
            private readonly Stopwatch _sw;

            public BenchmarkScope(AIManager manager, string name)
            {
                _manager = manager;
                _name = name;
                _sw = Stopwatch.StartNew();
            }

            public void Dispose()
            {
                _sw.Stop();
                _manager.RecordBenchmark(_name, _sw.ElapsedMilliseconds);
            }
        }

        private void RecordBenchmark(string name, long elapsedMs)
        {
            lock (_benchmarkLock)
            {
                if (!_benchmarks.TryGetValue(name, out var data))
                {
                    data = new BenchmarkData();
                    _benchmarks[name] = data;
                }

                data.TotalTime += elapsedMs;
                data.CallCount++;
                data.MinTime = Math.Min(data.MinTime, elapsedMs);
                data.MaxTime = Math.Max(data.MaxTime, elapsedMs);
            }
        }

        public void PrintBenchmarks()
        {
            lock (_benchmarkLock)
            {
                var lines = new List<string>
                {
                    "=== AIManager Performance Benchmarks ==="
                };

                foreach (var kvp in _benchmarks.OrderBy(x => x.Key))
                {
                    var data = kvp.Value;
                    lines.Add($"{kvp.Key}: Avg={data.AverageTime:F2}ms, Min={data.MinTime}ms, Max={data.MaxTime}ms, Count={data.CallCount}");
                }

                lines.Add($"Overall FPS: {(iterationCount > 0 ? 1000.0 / (totalTime / (double)iterationCount) : 0):F2}");

                //File.WriteAllLines("AIManager_Benchmarks.txt", lines);

                Log(LogLevel.Info, string.Join(Environment.NewLine, lines));
            }
        }

        #endregion Benchmarking

        public AIManager(string modelPath)
        {
            // Initialize the cached image size
            _currentImageSize = int.Parse(Dictionary.dropdownState["Image Size"]);

            // Initialize DXGI capture for current display
            if (Dictionary.dropdownState["Screen Capture Method"] == "DirectX")
            {
                _captureManager.InitializeDxgiDuplication();
            }

            kalmanPrediction = new KalmanPrediction();
            wtfpredictionManager = new WiseTheFoxPrediction();

            _modeloptions = new RunOptions();

            var sessionOptions = new SessionOptions
            {
                EnableCpuMemArena = true,
                EnableMemoryPattern = false,
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                InterOpNumThreads = 1,
                IntraOpNumThreads = 4
            };

            // Attempt to load via DirectML (else fallback to CPU)
            Task.Run(() => InitializeModel(sessionOptions, modelPath));
        }

        #region Models

        private async Task InitializeModel(SessionOptions sessionOptions, string modelPath)
        {
            using (Benchmark("ModelInitialization"))
            {
                try
                {
                    await LoadModelAsync(sessionOptions, modelPath, useDirectML: true);
                }
                catch (Exception ex)
                {
                    Log(LogLevel.Error, $"Error starting the model via DirectML: {ex.Message}\n\nFalling back to CPU, performance may be poor.", true);

                    try
                    {
                        await LoadModelAsync(sessionOptions, modelPath, useDirectML: false);
                    }
                    catch (Exception e)
                    {
                        Log(LogLevel.Error, $"Error starting the model via CPU: {e.Message}, you won't be able to aim assist at all.", true);
                    }
                }

                FileManager.CurrentlyLoadingModel = false;
            }
        }

        private Task LoadModelAsync(SessionOptions sessionOptions, string modelPath, bool useDirectML)
        {
            try
            {
                if (useDirectML) { sessionOptions.AppendExecutionProvider_DML(); }
                else { sessionOptions.AppendExecutionProvider_CPU(); }

                _onnxModel = new InferenceSession(modelPath, sessionOptions);
                _outputNames = new List<string>(_onnxModel.OutputMetadata.Keys);

                // Validate the onnx model output shape (ensure model is OnnxV8)
                if (!ValidateOnnxShape())
                {
                    _onnxModel?.Dispose();
                    return Task.CompletedTask;
                }

                // Remember how we loaded the model so a device-lost recovery can rebuild
                // the session with the same execution provider.
                _modelPath = modelPath;
                _lastUsedDirectML = useDirectML;

                // Tensor and input arrays are allocated lazily in GetClosestPrediction
            }
            catch (Exception ex)
            {
                Log(LogLevel.Error, $"Error loading the model: {ex.Message}", true);
                _onnxModel?.Dispose();
                return Task.CompletedTask;
            }

            // Begin the loop on a dedicated AboveNormal-priority thread.
            // AiLoop returns a Task so exceptions are observable; the thread
            // blocks on it via GetResult and a final try/catch logs anything
            // that escapes the inner per-iteration try/catch.
            _isAiLoopRunning = true;
            _aiLoopThread = new Thread(() =>
            {
                try
                {
                    AiLoop().GetAwaiter().GetResult();
                }
                catch (Exception ex)
                {
                    Log(LogLevel.Error, $"AI loop terminated unexpectedly: {ex.Message}", true);
                }
            })
            {
                IsBackground = true,
                Priority = ThreadPriority.AboveNormal
            };
            _aiLoopThread.Start();
            return Task.CompletedTask;
        }

        private bool ValidateOnnxShape()
        {
            if (_onnxModel != null)
            {
                var inputMetadata = _onnxModel.InputMetadata;
                var outputMetadata = _onnxModel.OutputMetadata;

                Log(LogLevel.Info, "=== Model Metadata ===");
                Log(LogLevel.Info, "Input Metadata:");

                bool isDynamic = false;
                int fixedInputSize = 0;

                foreach (var kvp in inputMetadata)
                {
                    string dimensionsStr = string.Join("x", kvp.Value.Dimensions);
                    Log(LogLevel.Info, $"  Name: {kvp.Key}, Dimensions: {dimensionsStr}");

                    // Check if model is dynamic (dimensions are -1)
                    if (kvp.Value.Dimensions.Any(d => d == -1))
                    {
                        isDynamic = true;
                    }
                    else if (kvp.Value.Dimensions.Length == 4)
                    {
                        // For fixed models, check if it's the expected format (1x3xHxW)
                        fixedInputSize = kvp.Value.Dimensions[2]; // Height should equal Width for square models
                    }
                }

                Log(LogLevel.Info, "Output Metadata:");
                foreach (var kvp in outputMetadata)
                {
                    string dimensionsStr = string.Join("x", kvp.Value.Dimensions);
                    Log(LogLevel.Info, $"  Name: {kvp.Key}, Dimensions: {dimensionsStr}");
                }

                IsDynamicModel = isDynamic;
                CurrentModelIsDynamic = isDynamic;

                if (IsDynamicModel)
                {
                    // For dynamic models, calculate NUM_DETECTIONS based on selected image size
                    NUM_DETECTIONS = CalculateNumDetections(IMAGE_SIZE);
                    LoadClasses();
                    ImageSizeUpdated?.Invoke(IMAGE_SIZE);
                    Log(LogLevel.Info, $"Loaded dynamic model - using selected image size {IMAGE_SIZE}x{IMAGE_SIZE} with {NUM_DETECTIONS} detections", true, 3000);
                }
                else
                {
                    // For fixed models, auto-adjust image size if needed
                    ModelFixedSize = fixedInputSize;

                    // List of supported sizes
                    var supportedSizes = new[] { "640", "512", "416", "320", "256", "160" };
                    var fixedSizeStr = fixedInputSize.ToString();

                    if (!supportedSizes.Contains(fixedSizeStr))
                    {
                        Log(LogLevel.Error,
                            $"Model requires unsupported size {fixedInputSize}x{fixedInputSize}. Supported sizes are: {string.Join(", ", supportedSizes)}",
                            true, 10000);
                        return false;
                    }

                    // Always calculate NUM_DETECTIONS based on the model's fixed size
                    NUM_DETECTIONS = CalculateNumDetections(fixedInputSize);
                    _currentImageSize = fixedInputSize;

                    if (fixedInputSize != int.Parse(Dictionary.dropdownState["Image Size"]))
                    {
                        // Auto-adjust the image size to match the model
                        Log(LogLevel.Warning,
                            $"Fixed-size model expects {fixedInputSize}x{fixedInputSize}. Automatically adjusting Image Size setting.",
                            true, 3000);

                        Dictionary.dropdownState["Image Size"] = fixedSizeStr;

                        // Update the UI dropdown if it exists
                        Application.Current?.Dispatcher.BeginInvoke(() =>
                        {
                            try
                            {
                                // Find the MainWindow and update the dropdown
                                var mainWindow = Application.Current.Windows.OfType<MainWindow>().FirstOrDefault();
                                if (mainWindow?.SettingsMenuControlInstance != null)
                                {
                                    mainWindow.SettingsMenuControlInstance.UpdateImageSizeDropdown(fixedSizeStr);
                                }
                            }
                            catch { }
                        });
                    }

                    ImageSizeUpdated?.Invoke(fixedInputSize);
                    LoadClasses();

                    // For static models, validate the expected shape
                    var expectedShape = new int[] { 1, 4 + NUM_CLASSES, NUM_DETECTIONS };
                    if (!outputMetadata.Values.All(metadata => metadata.Dimensions.SequenceEqual(expectedShape)))
                    {
                        Log(LogLevel.Error,
                            $"Output shape does not match the expected shape of {string.Join("x", expectedShape)}.\nThis model will not work with Aimmy, please use an YOLOv8 model converted to ONNXv8.",
                            true, 10000);
                        return false;
                    }

                    Log(LogLevel.Info, $"Loaded fixed-size model: {fixedInputSize}x{fixedInputSize}", true, 2000);
                }

                // Notify UI about dynamic model status
                DynamicModelStatusChanged?.Invoke(IsDynamicModel);

                return true;
            }

            return false;
        }

        private void LoadClasses()
        {
            if (_onnxModel == null) return;
            _modelClasses.Clear();

            try
            {
                var metadata = _onnxModel.ModelMetadata;

                if (metadata != null &&
                    metadata.CustomMetadataMap.TryGetValue("names", out string? value) &&
                    !string.IsNullOrEmpty(value))
                {
                    JObject data = JObject.Parse(value);
                    if (data != null && data.Type == JTokenType.Object)
                    {
                        //int maxClassId = -1;
                        foreach (var item in data)
                        {
                            if (int.TryParse(item.Key, out int classId) && item.Value.Type == JTokenType.String)
                            {
                                _modelClasses[classId] = item.Value.ToString();
                            }
                        }
                        NUM_CLASSES = _modelClasses.Count > 0 ? _modelClasses.Keys.Max() + 1 : 1;
                        Log(LogLevel.Info, $"Loaded {_modelClasses.Count} class(es) from model metadata: {data.ToString(Newtonsoft.Json.Formatting.None)}", false);
                    }
                    else
                    {
                        Log(LogLevel.Error, "Model metadata 'names' field is not a valid JSON object.", true);
                    }
                }
                else
                {
                    Log(LogLevel.Error, "Model metadata does not contain 'names' field for classes.", true);
                }
                ClassesUpdated?.Invoke(new Dictionary<int, string>(_modelClasses));
            }
            catch (Exception ex)
            {
                Log(LogLevel.Error, $"Error loading classes: {ex.Message}", true);
            }
        }

        #endregion Models

        #region AI

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool ShouldPredict() =>
            Dictionary.toggleState["Show Detected Player"] ||
            Dictionary.toggleState["Constant AI Tracking"] ||
            InputBindingManager.IsHoldingBinding("Aim Keybind") ||
            InputBindingManager.IsHoldingBinding("Second Aim Keybind");

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool ShouldProcess() =>
            Dictionary.toggleState["Aim Assist"] ||
            Dictionary.toggleState["Show Detected Player"] ||
            Dictionary.toggleState["Auto Trigger"];

        private async Task AiLoop()
        {
            Stopwatch stopwatch = new();
            DetectedPlayerWindow? DetectedPlayerOverlay = Dictionary.DetectedPlayerOverlay;

            while (_isAiLoopRunning)
            {
                try
                {
                // Apply any pending image-size change at the start of each frame
                lock (_sizeLock)
                {
                    if (_sizeChangePending && _pendingImageSize > 0)
                    {
                        _currentImageSize = _pendingImageSize;
                        _sizeChangePending = false;
                        _pendingImageSize = 0; // consumed — prevent stale re-apply
                        // Force tensor/array recreation for new size
                        _reusableTensor = null;
                        _reusableInputArray = null;
                        // Sticky-aim state holds absolute screen coords captured under the previous
                        // detectionBox geometry — those numbers no longer match the new image size
                        // and would falsely trigger a "different target" branch for ~3 frames.
                        ResetStickyAimState();
                    }
                    else
                    {
                        _sizeChangePending = false;
                    }
                }

                stopwatch.Restart();

                // Handle any pending display changes
                _captureManager.HandlePendingDisplayChanges();

                using (Benchmark("AILoopIteration"))
                {
                    await UpdateFOV();

                    if (ShouldProcess())
                    {
                        if (ShouldPredict())
                        {
                            Prediction? closestPrediction;
                            using (Benchmark("GetClosestPrediction"))
                            {
                                closestPrediction = GetClosestPrediction();
                            }

                            if (closestPrediction == null)
                            {
                                DisableOverlay(DetectedPlayerOverlay!);
                                continue;
                            }

                            using (Benchmark("AutoTrigger"))
                            {
                                await AutoTrigger();
                            }

                            using (Benchmark("CalculateCoordinates"))
                            {
                                CalculateCoordinates(DetectedPlayerOverlay, closestPrediction, _scaleX, _scaleY);
                            }

                            using (Benchmark("HandleAim"))
                            {
                                HandleAim(closestPrediction);
                            }

                            totalTime += stopwatch.ElapsedMilliseconds;
                            iterationCount++;
                        }
                        else
                        {
                            // Processing so we are at the ready but not holding right/click.
                            await Task.Delay(1);
                        }
                    }
                    else
                    {
                        // No work to do—sleep briefly to free up CPU
                        await Task.Delay(1);
                    }
                }

                stopwatch.Stop();

                // Iteration succeeded — reset the failure counters so the next error logs fresh.
                if (_consecutiveLoopFailures != 0)
                {
                    _consecutiveLoopFailures = 0;
                    _lastLoopError = "";
                }
                if (_consecutiveOnnxFailures != 0) _consecutiveOnnxFailures = 0;
                }
                catch (OperationCanceledException) { break; }
                catch (Exception ex)
                {
                    _consecutiveLoopFailures++;
                    bool isOnnxException = ex is OnnxRuntimeException;
                    if (isOnnxException) _consecutiveOnnxFailures++;

                    // Log only on first occurrence and at exponential checkpoints (1, 10, 100, ...).
                    // Logging every iteration at 60-200 Hz fills the debug.txt file in seconds.
                    bool messageChanged = ex.Message != _lastLoopError;
                    bool atCheckpoint = _consecutiveLoopFailures == 1
                                        || _consecutiveLoopFailures == 10
                                        || _consecutiveLoopFailures == 100;
                    if (messageChanged || atCheckpoint)
                    {
                        Log(LogLevel.Error, $"AI loop iteration error (#{_consecutiveLoopFailures}): {ex.Message}");
                        _lastLoopError = ex.Message;
                    }

                    // DirectML device-lost recovery. If ONNX keeps throwing on every Run() call,
                    // the GPU has probably been reset (TDR, sleep, driver crash). Rebuild the
                    // InferenceSession with the same execution provider; bounded attempts so a
                    // permanently broken model doesn't loop forever.
                    if (isOnnxException
                        && _consecutiveOnnxFailures >= ONNX_FAILURES_BEFORE_REBUILD
                        && _sessionRebuildAttempts < MAX_SESSION_REBUILDS
                        && _modelPath != null)
                    {
                        _sessionRebuildAttempts++;
                        Log(LogLevel.Warning,
                            $"ONNX session appears dead, attempting rebuild ({_sessionRebuildAttempts}/{MAX_SESSION_REBUILDS})", true);
                        if (TryRebuildOnnxSession())
                        {
                            _consecutiveOnnxFailures = 0;
                            _consecutiveLoopFailures = 0;
                            _lastLoopError = "";
                            _sessionRebuildAttempts = 0; // per-incident, not per-process lifetime
                            Log(LogLevel.Info, "ONNX session rebuild succeeded.", true);
                        }
                        else if (_sessionRebuildAttempts >= MAX_SESSION_REBUILDS)
                        {
                            // Rebuild exhausted. Don't enter the silent-no-targets loop
                            // (_onnxModel is null → GetClosestPrediction returns null → no
                            // exception → counter resets → loop spins forever).
                            Log(LogLevel.Error,
                                "ONNX session rebuild exhausted, disabling Aim Assist", true);
                            Dictionary.toggleState["Aim Assist"] = false;
                            Dictionary.toggleState["Auto Trigger"] = false;
                            break;
                        }
                    }

                    if (_consecutiveLoopFailures >= MAX_CONSECUTIVE_LOOP_FAILURES)
                    {
                        Log(LogLevel.Error,
                            $"AI loop: {MAX_CONSECUTIVE_LOOP_FAILURES} consecutive failures, disabling Aim Assist", true);
                        Dictionary.toggleState["Aim Assist"] = false;
                        Dictionary.toggleState["Auto Trigger"] = false;
                        break;
                    }

                    // Exponential back-off: 10ms, 20, 40, 80, 160, 320, 640, capped at 1000ms.
                    int delayMs = Math.Min(1000, 10 * (1 << Math.Min(_consecutiveLoopFailures - 1, 6)));
                    await Task.Delay(delayMs);
                }
            }
        }

        /// <summary>
        /// Rebuilds the InferenceSession after a DirectML device-lost / GPU reset. Uses the same
        /// modelPath and execution provider as the last successful load. Caller is responsible for
        /// gating retries (see _sessionRebuildAttempts).
        /// </summary>
        private bool TryRebuildOnnxSession()
        {
            if (_modelPath == null) return false;
            try
            {
                _onnxModel?.Dispose();
                _onnxModel = null;
                _reusableTensor = null;
                _reusableInputs = null;

                var so = new SessionOptions
                {
                    EnableCpuMemArena = true,
                    EnableMemoryPattern = false,
                    GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                    ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                    InterOpNumThreads = 1,
                    IntraOpNumThreads = 4
                };
                if (_lastUsedDirectML) so.AppendExecutionProvider_DML();
                else so.AppendExecutionProvider_CPU();

                _onnxModel = new InferenceSession(_modelPath, so);
                _outputNames = new List<string>(_onnxModel.OutputMetadata.Keys);
                return ValidateOnnxShape();
            }
            catch (Exception ex)
            {
                Log(LogLevel.Error, $"ONNX session rebuild failed: {ex.Message}");
                _onnxModel?.Dispose();
                _onnxModel = null;
                return false;
            }
        }

        #region AI Loop Functions

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private async Task AutoTrigger()
        {
            // if auto trigger is disabled,
            // or if the aim keybinds are not held,
            // or if constant AI tracking is enabled,
            // we check for spray release and return
            // Auto-trigger fires only when: feature is on, Aim Keybind is held *exclusively*
            // (the Second Aim Keybind acts as an explicit suppressor to avoid trigger-spam when
            // both modifiers are pressed), and Constant AI Tracking is NOT engaged.
            if (!Dictionary.toggleState["Auto Trigger"] ||
                !(InputBindingManager.IsHoldingBinding("Aim Keybind") && !InputBindingManager.IsHoldingBinding("Second Aim Keybind")) ||
                Dictionary.toggleState["Constant AI Tracking"])
            {
                CheckSprayRelease();
                return;
            }


            if (Dictionary.toggleState["Spray Mode"])
            {
                await MouseManager.DoTriggerClick(LastDetectionBox);
                return;
            }


            if (Dictionary.toggleState["Cursor Check"])
            {
                var mousePos = WinAPICaller.GetCursorPosition();

                if (!DisplayManager.IsPointInCurrentDisplay(new System.Windows.Point(mousePos.X, mousePos.Y)))
                {
                    return;
                }

                if (LastDetectionBox.Contains(mousePos.X, mousePos.Y))
                {
                    await MouseManager.DoTriggerClick(LastDetectionBox);
                }
            }
            else
            {
                await MouseManager.DoTriggerClick();
            }

            if (!Dictionary.toggleState["Aim Assist"] || !Dictionary.toggleState["Show Detected Player"]) return;

        }
        private void CheckSprayRelease()
        {
            if (!Dictionary.toggleState["Spray Mode"]) return;

            // if auto trigger is disabled, we reset the spray state
            // if the aim keybinds are not held, we reset the spray state
            bool shouldSpray = Dictionary.toggleState["Auto Trigger"] &&
                (InputBindingManager.IsHoldingBinding("Aim Keybind") && InputBindingManager.IsHoldingBinding("Second Aim Keybind")); //||
                                                                                                                                     //Dictionary.toggleState["Constant AI Tracking"];

            // spray mode might need to be revised - taylor
            if (!shouldSpray)
            {
                MouseManager.ResetSprayState();
            }
        }

        private async Task UpdateFOV()
        {
            if (Dictionary.dropdownState["Detection Area Type"] == "Closest to Mouse" && Dictionary.toggleState["FOV"])
            {
                var mousePosition = WinAPICaller.GetCursorPosition();

                // Check if mouse is on the current display
                if (!DisplayManager.IsPointInCurrentDisplay(new System.Windows.Point(mousePosition.X, mousePosition.Y)))
                {
                    // Mouse is on a different display - don't update FOV position
                    return;
                }

                // Translate mouse position relative to current display
                var displayRelativeX = mousePosition.X - DisplayManager.ScreenLeft;
                var displayRelativeY = mousePosition.Y - DisplayManager.ScreenTop;

                await Application.Current.Dispatcher.BeginInvoke(() =>
                    Dictionary.FOVWindow.FOVStrictEnclosure.Margin = new Thickness(
                        Convert.ToInt16(displayRelativeX / WinAPICaller.scalingFactorX) - 320, // this is based off the window size, not the size of the model -whip
                        Convert.ToInt16(displayRelativeY / WinAPICaller.scalingFactorY) - 320, 0, 0));
            }
        }

        private static void DisableOverlay(DetectedPlayerWindow DetectedPlayerOverlay)
        {
            if (Dictionary.toggleState["Show Detected Player"] && Dictionary.DetectedPlayerOverlay != null)
            {
                Application.Current.Dispatcher.Invoke(() =>
                {
                    if (Dictionary.toggleState["Show AI Confidence"])
                    {
                        DetectedPlayerOverlay!.DetectedPlayerConfidence.Opacity = 0;
                    }

                    if (Dictionary.toggleState["Show Tracers"])
                    {
                        DetectedPlayerOverlay!.DetectedTracers.Opacity = 0;
                    }

                    DetectedPlayerOverlay!.DetectedPlayerFocus.Opacity = 0;
                });
            }
        }

        private void UpdateOverlay(DetectedPlayerWindow DetectedPlayerOverlay, Prediction closestPrediction)
        {
            // Drop this update if a previous BeginInvoke is still queued. Combined with the
            // 60Hz rate limit upstream, this caps the dispatcher queue at depth 1.
            if (Interlocked.CompareExchange(ref _overlayDispatchPending, 1, 0) != 0) return;

            var dispatcher = Application.Current?.Dispatcher;
            if (dispatcher == null)
            {
                // No UI to dispatch to (shutdown). Clear the flag and bail.
                Volatile.Write(ref _overlayDispatchPending, 0);
                return;
            }

            var scalingFactorX = WinAPICaller.scalingFactorX;
            var scalingFactorY = WinAPICaller.scalingFactorY;

            // Snapshot mutable instance state to locals. The AI thread will continue to update
            // LastDetectionBox / AIConf while the lambda runs on the UI thread; capturing locals
            // gives the lambda a consistent view per dispatched call.
            var box = LastDetectionBox;
            var conf = AIConf;
            var screenLeft = DisplayManager.ScreenLeft;
            var screenTop = DisplayManager.ScreenTop;
            var screenWidth = DisplayManager.ScreenWidth;

            var displayRelativeX = box.X - screenLeft;
            var displayRelativeY = box.Y - screenTop;
            var centerX = Convert.ToInt16(displayRelativeX / scalingFactorX) + (box.Width / 2.0);
            var centerY = Convert.ToInt16(displayRelativeY / scalingFactorY);

            // BeginInvoke can throw synchronously if the dispatcher is shutting down. We must
            // reset the flag in that case — otherwise the lambda's finally never runs and
            // _overlayDispatchPending sticks at 1 forever, silently freezing all future overlay
            // updates for the rest of the session.
            try
            {
            dispatcher.BeginInvoke(() =>
            {
                try
                {
                    if (Dictionary.toggleState["Show AI Confidence"])
                    {
                        DetectedPlayerOverlay.DetectedPlayerConfidence.Opacity = 1;
                        DetectedPlayerOverlay.DetectedPlayerConfidence.Content = $"{closestPrediction.ClassName}: {Math.Round((conf * 100), 2)}%";

                        var labelEstimatedHalfWidth = DetectedPlayerOverlay.DetectedPlayerConfidence.ActualWidth / 2.0;
                        DetectedPlayerOverlay.DetectedPlayerConfidence.Margin = new Thickness(
                            centerX - labelEstimatedHalfWidth,
                            centerY - DetectedPlayerOverlay.DetectedPlayerConfidence.ActualHeight - 2, 0, 0);
                    }
                    var showTracers = Dictionary.toggleState["Show Tracers"];
                    DetectedPlayerOverlay.DetectedTracers.Opacity = showTracers ? 1 : 0;
                    if (showTracers)
                    {
                        var tracerPosition = Dictionary.dropdownState["Tracer Position"];

                        var boxTop = centerY;
                        var boxBottom = centerY + box.Height;
                        var boxHorizontalCenter = centerX;
                        var boxVerticalCenter = centerY + (box.Height / 2.0);
                        var boxLeft = centerX - (box.Width / 2.0);
                        var boxRight = centerX + (box.Width / 2.0);

                        switch (tracerPosition)
                        {
                            case "Top":
                                DetectedPlayerOverlay.DetectedTracers.X2 = boxHorizontalCenter;
                                DetectedPlayerOverlay.DetectedTracers.Y2 = boxTop;
                                break;

                            case "Bottom":
                                DetectedPlayerOverlay.DetectedTracers.X2 = boxHorizontalCenter;
                                DetectedPlayerOverlay.DetectedTracers.Y2 = boxBottom;
                                break;

                            case "Middle":
                                var screenHorizontalCenter = screenWidth / (2.0 * scalingFactorX);
                                if (boxHorizontalCenter < screenHorizontalCenter)
                                {
                                    // if the box is on the left half of the screen, aim for the right-middle of the box
                                    DetectedPlayerOverlay.DetectedTracers.X2 = boxRight;
                                    DetectedPlayerOverlay.DetectedTracers.Y2 = boxVerticalCenter;
                                }
                                else
                                {
                                    // if the box is on the right half, aim for the left-middle
                                    DetectedPlayerOverlay.DetectedTracers.X2 = boxLeft;
                                    DetectedPlayerOverlay.DetectedTracers.Y2 = boxVerticalCenter;
                                }
                                break;

                            default:
                                // default to the bottom-center if the setting is unrecognized
                                DetectedPlayerOverlay.DetectedTracers.X2 = boxHorizontalCenter;
                                DetectedPlayerOverlay.DetectedTracers.Y2 = boxBottom;
                                break;
                        }
                    }

                    DetectedPlayerOverlay.Opacity = Dictionary.sliderSettings["Opacity"];

                    DetectedPlayerOverlay.DetectedPlayerFocus.Opacity = 1;
                    DetectedPlayerOverlay.DetectedPlayerFocus.Margin = new Thickness(
                        centerX - (box.Width / 2.0), centerY, 0, 0);
                    DetectedPlayerOverlay.DetectedPlayerFocus.Width = box.Width;
                    DetectedPlayerOverlay.DetectedPlayerFocus.Height = box.Height;
                }
                finally
                {
                    Volatile.Write(ref _overlayDispatchPending, 0);
                }
            });
            }
            catch
            {
                // Dispatcher rejected the work (shutdown in progress, etc). Release the gate
                // so the next caller isn't permanently blocked.
                Volatile.Write(ref _overlayDispatchPending, 0);
                throw;
            }
        }

        private void CalculateCoordinates(DetectedPlayerWindow DetectedPlayerOverlay, Prediction closestPrediction, float scaleX, float scaleY)
        {
            AIConf = closestPrediction.Confidence;

            if (Dictionary.toggleState["Show Detected Player"] && Dictionary.DetectedPlayerOverlay != null)
            {
                // Rate-limit overlay redraws to ~60 Hz — no point updating faster than the monitor
                if (_overlayUpdateStopwatch.Elapsed.TotalMilliseconds >= OVERLAY_UPDATE_INTERVAL_MS)
                {
                    _overlayUpdateStopwatch.Restart();
                    using (Benchmark("UpdateOverlay"))
                    {
                        UpdateOverlay(DetectedPlayerOverlay!, closestPrediction);
                    }
                }
                if (!Dictionary.toggleState["Aim Assist"]) return;
            }

            double YOffset = Dictionary.sliderSettings["Y Offset (Up/Down)"];
            double XOffset = Dictionary.sliderSettings["X Offset (Left/Right)"];

            double YOffsetPercentage = Dictionary.sliderSettings["Y Offset (%)"];
            double XOffsetPercentage = Dictionary.sliderSettings["X Offset (%)"];

            var rect = closestPrediction.Rectangle;

            if (Dictionary.toggleState["X Axis Percentage Adjustment"])
            {
                detectedX = (int)((rect.X + (rect.Width * (XOffsetPercentage / 100))) * scaleX);
            }
            else
            {
                detectedX = (int)((rect.X + rect.Width / 2) * scaleX + XOffset);
            }

            if (Dictionary.toggleState["Y Axis Percentage Adjustment"])
            {
                detectedY = (int)((rect.Y + rect.Height - (rect.Height * (YOffsetPercentage / 100))) * scaleY + YOffset);
            }
            else
            {
                detectedY = CalculateDetectedY(scaleY, YOffset, closestPrediction);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int CalculateDetectedY(float scaleY, double YOffset, Prediction closestPrediction)
        {
            var rect = closestPrediction.Rectangle;
            float yBase = rect.Y;
            float yAdjustment = 0;

            switch (Dictionary.dropdownState["Aiming Boundaries Alignment"])
            {
                case "Center":
                    yAdjustment = rect.Height / 2;
                    break;

                case "Top":
                    // yBase is already at the top
                    break;

                case "Bottom":
                    yAdjustment = rect.Height;
                    break;
            }

            return (int)((yBase + yAdjustment) * scaleY + YOffset);
        }

        private void HandleAim(Prediction closestPrediction)
        {
            if (Dictionary.toggleState["Aim Assist"] &&
                (Dictionary.toggleState["Constant AI Tracking"] ||
                 InputBindingManager.IsHoldingBinding("Aim Keybind") ||
                 InputBindingManager.IsHoldingBinding("Second Aim Keybind")))
            {
                if (Dictionary.toggleState["Predictions"])
                {
                    HandlePredictions(kalmanPrediction, closestPrediction, detectedX, detectedY);
                }
                else
                {
                    MouseManager.MoveCrosshair(detectedX, detectedY);
                }
            }
        }

        private void HandlePredictions(KalmanPrediction kalmanPrediction, Prediction closestPrediction, int detectedX, int detectedY)
        {
            var predictionMethod = Dictionary.dropdownState["Prediction Method"];
            switch (predictionMethod)
            {
                case "Kalman Filter":
                    KalmanPrediction.Detection detection = new()
                    {
                        X = detectedX,
                        Y = detectedY,
                        Timestamp = DateTime.UtcNow
                    };

                    kalmanPrediction.UpdateKalmanFilter(detection);
                    var predictedPosition = kalmanPrediction.GetKalmanPosition();

                    MouseManager.MoveCrosshair(predictedPosition.X, predictedPosition.Y);
                    break;

                case "Shall0e's Prediction":
                    // Update position (calculates velocity internally)
                    ShalloePredictionV2.UpdatePosition(detectedX, detectedY);

                    // Get predicted position
                    MouseManager.MoveCrosshair(ShalloePredictionV2.GetSPX(), ShalloePredictionV2.GetSPY());
                    break;

                case "wisethef0x's EMA Prediction":
                    WiseTheFoxPrediction.WTFDetection wtfdetection = new()
                    {
                        X = detectedX,
                        Y = detectedY,
                        Timestamp = DateTime.UtcNow
                    };

                    wtfpredictionManager.UpdateDetection(wtfdetection);
                    var wtfpredictedPosition = wtfpredictionManager.GetEstimatedPosition();

                    // Use both predicted X and Y
                    MouseManager.MoveCrosshair(wtfpredictedPosition.X, wtfpredictedPosition.Y);
                    break;
            }
        }

        private Prediction? GetClosestPrediction()
        {
            if (Dictionary.dropdownState["Detection Area Type"] == "Closest to Mouse")
            {
                var mousePos = WinAPICaller.GetCursorPosition();

                // Check if mouse is on the current display
                if (DisplayManager.IsPointInCurrentDisplay(new System.Windows.Point(mousePos.X, mousePos.Y)))
                {
                    // Mouse is on current display, use its position
                    targetX = mousePos.X;
                    targetY = mousePos.Y;
                }
                else
                {
                    // Mouse is on different display, use center of current display
                    targetX = DisplayManager.ScreenLeft + (DisplayManager.ScreenWidth / 2);
                    targetY = DisplayManager.ScreenTop + (DisplayManager.ScreenHeight / 2);
                }
            }
            else
            {
                // Center of current display
                targetX = DisplayManager.ScreenLeft + (DisplayManager.ScreenWidth / 2);
                targetY = DisplayManager.ScreenTop + (DisplayManager.ScreenHeight / 2);
            }

            Rectangle detectionBox = new(targetX - IMAGE_SIZE / 2, targetY - IMAGE_SIZE / 2, IMAGE_SIZE, IMAGE_SIZE); // Detection box dynamic size

            Bitmap? frame;

            using (Benchmark("ScreenGrab"))
            {
                frame = _captureManager.ScreenGrab(detectionBox);
            }

            if (frame == null) return null;

            IDisposableReadOnlyCollection<DisposableNamedOnnxValue>? results = null;
            Tensor<float>? outputTensor = null;

            try
            {
                float[] inputArray;
                using (Benchmark("BitmapToFloatArray"))
                {
                    if (_reusableInputArray == null || _reusableInputArray.Length != 3 * IMAGE_SIZE * IMAGE_SIZE)
                    {
                        _reusableInputArray = new float[3 * IMAGE_SIZE * IMAGE_SIZE];
                    }
                    inputArray = _reusableInputArray;

                    // Fill the reusable array
                    BitmapToFloatArrayInPlace(frame, inputArray, IMAGE_SIZE);
                }

                // Reuse tensor and inputs - recreate if size changed
                if (_reusableTensor == null || _reusableTensor.Dimensions[2] != IMAGE_SIZE)
                {
                    _reusableTensor = new DenseTensor<float>(inputArray, new int[] { 1, 3, IMAGE_SIZE, IMAGE_SIZE });
                    _reusableInputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("images", _reusableTensor) };
                }
                else
                {
                    // Directly copy into existing DenseTensor buffer
                    inputArray.AsSpan().CopyTo(_reusableTensor.Buffer.Span);
                }

                if (_onnxModel == null) return null;
                using (Benchmark("ModelInference"))
                {
                    results = _onnxModel.Run(_reusableInputs, _outputNames, _modeloptions);
                    outputTensor = results[0].AsTensor<float>();
                }

                if (outputTensor == null)
                {
                    Log(LogLevel.Error, "Model inference returned null output tensor.", true, 2000);
                    SaveFrame(frame);
                    return null;
                }

                // Calculate the FOV boundaries
                float FovSize = (float)Dictionary.sliderSettings["FOV Size"];
                float fovMinX = (IMAGE_SIZE - FovSize) / 2.0f;
                float fovMaxX = (IMAGE_SIZE + FovSize) / 2.0f;
                float fovMinY = (IMAGE_SIZE - FovSize) / 2.0f;
                float fovMaxY = (IMAGE_SIZE + FovSize) / 2.0f;

                List<Prediction> KDPredictions;
                using (Benchmark("PrepareKDTreeData"))
                {
                    KDPredictions = PrepareKDTreeData(outputTensor, detectionBox, fovMinX, fovMaxX, fovMinY, fovMaxY);
                }

                if (KDPredictions.Count == 0)
                {
                    SaveFrame(frame);
                    return null;
                }

                // NMS: remove overlapping detections of the same target
                using (Benchmark("NMS"))
                {
                    KDPredictions = ApplyNMS(KDPredictions);
                }

                Prediction? bestCandidate = null;
                double bestDistSq = double.MaxValue;
                double center = IMAGE_SIZE / 2.0;

                using (Benchmark("LinearSearch"))
                {
                    foreach (var p in KDPredictions)
                    {
                        var dx = p.CenterXTranslated * IMAGE_SIZE - center;
                        var dy = p.CenterYTranslated * IMAGE_SIZE - center;
                        double d2 = dx * dx + dy * dy; // dx^2 + dy^2

                        if (d2 < bestDistSq) { bestDistSq = d2; bestCandidate = p; }
                    }
                }

                Prediction? finalTarget = HandleStickyAim(bestCandidate, KDPredictions);
                if (finalTarget != null)
                {
                    UpdateDetectionBox(finalTarget, detectionBox);
                    SaveFrame(frame, finalTarget);
                    return finalTarget;
                }

                return null;
            }
            finally
            {
                // The frame is a borrowed reference to a persistent buffer inside CaptureManager
                // (directXBitmap or screenCaptureBitmap). Do NOT dispose it — the next ScreenGrab
                // call will overwrite the buffer in place. SaveFrame clones internally for I/O.
                results?.Dispose();
            }
        }

        private Prediction? HandleStickyAim(Prediction? bestCandidate, List<Prediction> KDPredictions)
        {
            if (!Dictionary.toggleState["Sticky Aim"])
            {
                _currentTarget = bestCandidate;
                ResetStickyAimState();
                return bestCandidate;
            }

            // No detections available
            if (bestCandidate == null || KDPredictions == null || KDPredictions.Count == 0)
            {
                return HandleNoDetections();
            }

            _consecutiveFramesWithoutTarget = 0;

            // Crosshair sits at the center of the detection box. Candidates carry CenterXTranslated/Y
            // as image-space ratios (0..1), so multiplying by IMAGE_SIZE gives image-space pixels
            // comparable against IMAGE_SIZE/2. Earlier this compared against candidate.ScreenCenterX
            // (absolute screen coords) and silently picked whichever candidate was closest to (0,0)
            // in image-space — almost always the wrong one.
            float imgCenter = IMAGE_SIZE / 2f;

            // STEP 1: Find what the user is aiming at (closest to crosshair)
            Prediction? aimTarget = null;
            float nearestToCrosshairDistSq = float.MaxValue;

            foreach (var candidate in KDPredictions)
            {
                float candX = candidate.CenterXTranslated * IMAGE_SIZE;
                float candY = candidate.CenterYTranslated * IMAGE_SIZE;
                float distSq = GetDistanceSq(candX, candY, imgCenter, imgCenter);
                if (distSq < nearestToCrosshairDistSq)
                {
                    nearestToCrosshairDistSq = distSq;
                    aimTarget = candidate;
                }
            }

            if (aimTarget == null)
            {
                return HandleNoDetections();
            }

            // No current target - acquire what user is aiming at
            if (_currentTarget == null)
            {
                return AcquireNewTarget(aimTarget);
            }

            // STEP 2: Is the aim target the SAME as our current target?
            float lastX = _currentTarget.ScreenCenterX;
            float lastY = _currentTarget.ScreenCenterY;
            float targetArea = _currentTarget.Rectangle.Width * _currentTarget.Rectangle.Height;
            float targetSize = MathF.Sqrt(targetArea);
            float sizeFactor = GetSizeFactor(targetArea);

            // Distance from aim target to our current target's last position
            float aimToCurrentDistSq = GetDistanceSq(aimTarget.ScreenCenterX, aimTarget.ScreenCenterY, lastX, lastY);

            // Tracking radius based on target size - larger targets have larger radius
            float trackingRadius = targetSize * 3f;
            float trackingRadiusSq = trackingRadius * trackingRadius;

            // Check size similarity
            float aimTargetArea = aimTarget.Rectangle.Width * aimTarget.Rectangle.Height;
            float sizeRatio = MathF.Min(targetArea, aimTargetArea) / MathF.Max(targetArea, aimTargetArea);

            // Is the aim target the same as our current target?
            // Same if: close to last position AND similar size
            bool isSameTarget = (aimToCurrentDistSq < trackingRadiusSq) && (sizeRatio > 0.5f);

            if (isSameTarget)
            {
                // User is still aiming at current target - update and continue
                _framesWithoutMatch = 0;
                UpdateVelocity(aimTarget, sizeFactor);
                _currentTarget = aimTarget;
                return aimTarget;
            }

            // STEP 3: User is aiming at a DIFFERENT target
            // But we need hysteresis - don't switch on single-frame jitter
            _framesWithoutMatch++;

            // Quick switch if aim target is very close to crosshair (user clearly aiming at it)
            float stickyThreshold = (float)Dictionary.sliderSettings["Sticky Aim Threshold"];
            bool aimTargetVeryCentered = nearestToCrosshairDistSq < (stickyThreshold * stickyThreshold * 0.25f);

            if (aimTargetVeryCentered || _framesWithoutMatch >= MAX_FRAMES_WITHOUT_TARGET)
            {
                // User has clearly moved to new target - switch
                return AcquireNewTarget(aimTarget);
            }

            // Not ready to switch yet - return null to avoid flicking
            // (Don't return old target position, don't return new target position)
            return null;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float GetDistanceSq(float x1, float y1, float x2, float y2)
        {
            float dx = x1 - x2;
            float dy = y1 - y2;
            return dx * dx + dy * dy;
        }

        /// <summary>
        /// Returns a scaling factor based on target size. Smaller targets (further away) get higher factors
        /// to make thresholds more forgiving and filtering more aggressive.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private float GetSizeFactor(float targetArea)
        {
            // sizeFactor: 1.0 for large/close targets, up to 3.0 for small/distant targets
            // This makes distant targets more "sticky" to compensate for detection jitter
            float ratio = REFERENCE_TARGET_SIZE / Math.Max(targetArea, 100f);
            return Math.Clamp(ratio, 1.0f, 3.0f);
        }

        private Prediction? HandleNoDetections()
        {
            if (_currentTarget != null && ++_consecutiveFramesWithoutTarget <= MAX_FRAMES_WITHOUT_TARGET)
            {
                // Return predicted position instead of stale position
                var predicted = new Prediction
                {
                    ScreenCenterX = _currentTarget.ScreenCenterX + _lastTargetVelocityX * _consecutiveFramesWithoutTarget,
                    ScreenCenterY = _currentTarget.ScreenCenterY + _lastTargetVelocityY * _consecutiveFramesWithoutTarget,
                    Rectangle = _currentTarget.Rectangle,
                    Confidence = _currentTarget.Confidence * (1f - _consecutiveFramesWithoutTarget * 0.2f),
                    ClassId = _currentTarget.ClassId,
                    ClassName = _currentTarget.ClassName,
                    CenterXTranslated = _currentTarget.CenterXTranslated,
                    CenterYTranslated = _currentTarget.CenterYTranslated
                };
                return predicted;
            }

            ResetStickyAimState();
            return null;
        }

        private Prediction AcquireNewTarget(Prediction target)
        {
            _lastTargetVelocityX = 0f;
            _lastTargetVelocityY = 0f;
            _framesWithoutMatch = 0;
            _currentTarget = target;
            return target;
        }

        private void UpdateVelocity(Prediction newTarget, float sizeFactor)
        {
            if (_currentTarget != null)
            {
                // EMA smoothing on velocity to reduce noise
                // Use heavier smoothing for smaller/distant targets (more weight on old velocity)
                // sizeFactor 1.0 -> 0.7/0.3, sizeFactor 3.0 -> 0.9/0.1
                float smoothing = Math.Clamp(0.6f + (sizeFactor * 0.1f), 0.7f, 0.9f);
                float newWeight = 1f - smoothing;

                float newVelX = newTarget.ScreenCenterX - _currentTarget.ScreenCenterX;
                float newVelY = newTarget.ScreenCenterY - _currentTarget.ScreenCenterY;
                _lastTargetVelocityX = _lastTargetVelocityX * smoothing + newVelX * newWeight;
                _lastTargetVelocityY = _lastTargetVelocityY * smoothing + newVelY * newWeight;
            }
        }

        private void ResetStickyAimState()
        {
            _currentTarget = null;
            _consecutiveFramesWithoutTarget = 0;
            _framesWithoutMatch = 0;
            _lastTargetVelocityX = 0f;
            _lastTargetVelocityY = 0f;
        }

        private void UpdateDetectionBox(Prediction target, Rectangle detectionBox)
        {
            float translatedXMin = target.Rectangle.X + detectionBox.Left;
            float translatedYMin = target.Rectangle.Y + detectionBox.Top;
            LastDetectionBox = new(translatedXMin, translatedYMin,
                target.Rectangle.Width, target.Rectangle.Height);

            CenterXTranslated = target.CenterXTranslated;
            CenterYTranslated = target.CenterYTranslated;
        }

        private List<Prediction> PrepareKDTreeData(
            Tensor<float> outputTensor,
            Rectangle detectionBox,
            float fovMinX, float fovMaxX, float fovMinY, float fovMaxY)
        {
            float minConfidence = (float)Dictionary.sliderSettings["AI Minimum Confidence"] / 100.0f;
            string selectedClass = Dictionary.dropdownState["Target Class"];
            int selectedClassId = selectedClass == "Best Confidence" ? -1 : _modelClasses.FirstOrDefault(c => c.Value == selectedClass).Key;

            var preds = _reusableKDPredictions;
            preds.Clear();

            // Fast path: grab the flat backing buffer and index by stride. The Tensor<T> indexer
            // is virtual + multi-dim bounds-checked at ~15-25ns/cell × NUM_DETECTIONS × 4-5 reads
            // — about 0.5-1.0ms/frame of overhead just on indexing. Reading via Span eliminates it.
            // Layout: [1, 4 + NUM_CLASSES, NUM_DETECTIONS] row-major → channel c, detection i =
            // span[c * stride + i].
            int stride = NUM_DETECTIONS;
            float imgSize = IMAGE_SIZE;

            if (outputTensor is DenseTensor<float> dense)
            {
                ReadOnlySpan<float> span = dense.Buffer.Span;

                // Defensive: a model with mismatched class metadata or unusual output layout
                // could produce a buffer smaller than (4 + NUM_CLASSES) * stride. Indexing past
                // that throws IndexOutOfRangeException, which the AI loop classifies as a
                // generic failure (not OnnxRuntimeException) and would burn through the failure
                // budget before disabling. Fail fast with a clear message instead.
                int expectedLen = (4 + NUM_CLASSES) * stride;
                if (span.Length < expectedLen)
                {
                    Log(LogLevel.Error,
                        $"Model output tensor too small: got {span.Length} floats, expected {expectedLen} for {NUM_CLASSES} classes × {stride} detections. Check model class metadata.",
                        true, 5000);
                    return preds; // empty list
                }

                for (int i = 0; i < stride; i++)
                {
                    float x_center = span[i];
                    float y_center = span[stride + i];
                    float width   = span[2 * stride + i];
                    float height  = span[3 * stride + i];

                    int bestClassId = 0;
                    float bestConfidence;

                    if (NUM_CLASSES == 1)
                    {
                        bestConfidence = span[4 * stride + i];
                    }
                    else if (selectedClassId == -1)
                    {
                        bestConfidence = 0f;
                        for (int classId = 0; classId < NUM_CLASSES; classId++)
                        {
                            float classConfidence = span[(4 + classId) * stride + i];
                            if (classConfidence > bestConfidence)
                            {
                                bestConfidence = classConfidence;
                                bestClassId = classId;
                            }
                        }
                    }
                    else
                    {
                        bestConfidence = span[(4 + selectedClassId) * stride + i];
                        bestClassId = selectedClassId;
                    }

                    if (bestConfidence < minConfidence) continue;

                    float halfW = width * 0.5f;
                    float halfH = height * 0.5f;
                    float x_min = x_center - halfW;
                    float y_min = y_center - halfH;
                    float x_max = x_center + halfW;
                    float y_max = y_center + halfH;

                    if (x_min < fovMinX || x_max > fovMaxX || y_min < fovMinY || y_max > fovMaxY) continue;

                    preds.Add(new Prediction
                    {
                        Rectangle = new RectangleF(x_min, y_min, width, height),
                        Confidence = bestConfidence,
                        ClassId = bestClassId,
                        ClassName = _modelClasses.GetValueOrDefault(bestClassId, $"Class_{bestClassId}"),
                        CenterXTranslated = x_center / imgSize,
                        CenterYTranslated = y_center / imgSize,
                        ScreenCenterX = detectionBox.Left + x_center,
                        ScreenCenterY = detectionBox.Top + y_center
                    });
                }

                return preds;
            }

            // Fallback for unexpected non-dense tensor types — keeps behavior correct at the cost
            // of the per-cell indexer overhead. Should not fire for ONNX Runtime inference outputs.
            for (int i = 0; i < stride; i++)
            {
                float x_center = outputTensor[0, 0, i];
                float y_center = outputTensor[0, 1, i];
                float width = outputTensor[0, 2, i];
                float height = outputTensor[0, 3, i];

                int bestClassId = 0;
                float bestConfidence = 0f;

                if (NUM_CLASSES == 1)
                {
                    bestConfidence = outputTensor[0, 4, i];
                }
                else if (selectedClassId == -1)
                {
                    for (int classId = 0; classId < NUM_CLASSES; classId++)
                    {
                        float classConfidence = outputTensor[0, 4 + classId, i];
                        if (classConfidence > bestConfidence)
                        {
                            bestConfidence = classConfidence;
                            bestClassId = classId;
                        }
                    }
                }
                else
                {
                    bestConfidence = outputTensor[0, 4 + selectedClassId, i];
                    bestClassId = selectedClassId;
                }

                if (bestConfidence < minConfidence) continue;

                float x_min = x_center - width / 2;
                float y_min = y_center - height / 2;
                float x_max = x_center + width / 2;
                float y_max = y_center + height / 2;

                if (x_min < fovMinX || x_max > fovMaxX || y_min < fovMinY || y_max > fovMaxY) continue;

                preds.Add(new Prediction
                {
                    Rectangle = new RectangleF(x_min, y_min, width, height),
                    Confidence = bestConfidence,
                    ClassId = bestClassId,
                    ClassName = _modelClasses.GetValueOrDefault(bestClassId, $"Class_{bestClassId}"),
                    CenterXTranslated = x_center / imgSize,
                    CenterYTranslated = y_center / imgSize,
                    ScreenCenterX = detectionBox.Left + x_center,
                    ScreenCenterY = detectionBox.Top + y_center
                });
            }

            return preds;
        }

        /// <summary>
        /// Greedy per-class Non-Maximum Suppression: sorts by confidence and removes overlapping
        /// boxes that share the same ClassId (IoU > threshold). Boxes of different classes are
        /// never suppressed against each other, so multi-class models don't lose a lower-confidence
        /// target just because a higher-confidence detection of a different class overlaps it.
        /// </summary>
        private static List<Prediction> ApplyNMS(List<Prediction> predictions, float iouThreshold = 0.45f)
        {
            if (predictions.Count <= 1) return predictions;

            predictions.Sort((a, b) => b.Confidence.CompareTo(a.Confidence));
            var suppressed = new bool[predictions.Count];
            var result = new List<Prediction>(predictions.Count);

            for (int i = 0; i < predictions.Count; i++)
            {
                if (suppressed[i]) continue;
                result.Add(predictions[i]);
                for (int j = i + 1; j < predictions.Count; j++)
                {
                    if (suppressed[j]) continue;
                    if (predictions[i].ClassId != predictions[j].ClassId) continue;
                    if (ComputeIoU(predictions[i].Rectangle, predictions[j].Rectangle) > iouThreshold)
                        suppressed[j] = true;
                }
            }
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float ComputeIoU(RectangleF a, RectangleF b)
        {
            float interLeft   = Math.Max(a.Left,   b.Left);
            float interTop    = Math.Max(a.Top,    b.Top);
            float interRight  = Math.Min(a.Right,  b.Right);
            float interBottom = Math.Min(a.Bottom, b.Bottom);

            if (interRight <= interLeft || interBottom <= interTop) return 0f;

            float interArea = (interRight - interLeft) * (interBottom - interTop);
            float unionArea = a.Width * a.Height + b.Width * b.Height - interArea;
            return unionArea <= 0f ? 0f : interArea / unionArea;
        }

        #endregion AI Loop Functions

        #endregion AI

        #region Screen Capture

        private void SaveFrame(Bitmap frame, Prediction? DoLabel = null)
        {
            // Only save frames if "Collect Data While Playing" is enabled
            if (!Dictionary.toggleState["Collect Data While Playing"]) return;

            // Skip if we're in constant tracking mode (unless auto-labeling is enabled)
            if (Dictionary.toggleState["Constant AI Tracking"] && !Dictionary.toggleState["Auto Label Data"]) return;

            // Cooldown check
            if ((DateTime.Now - lastSavedTime).TotalMilliseconds < SAVE_FRAME_COOLDOWN_MS) return;

            try
            {
                // Validate bitmap is still usable
                if (frame == null) return;

                // Accessing Width/Height will throw if bitmap is disposed
                int width = frame.Width;
                int height = frame.Height;
                if (width <= 0 || height <= 0) return;

                lastSavedTime = DateTime.Now;
                string uuid = Guid.NewGuid().ToString();
                string imagePath = Path.Combine("bin", "images", $"{uuid}.jpg");

                // Clone so disk-encoder I/O (which can take 5-15ms for a JPEG) operates on a
                // private copy. The caller's `frame` is a borrowed reference to CaptureManager's
                // persistent buffer; without the clone, a concurrent display change or
                // method-switch could dispose the source bitmap mid-Save.
                using (Bitmap snapshot = (Bitmap)frame.Clone())
                {
                    snapshot.Save(imagePath, ImageFormat.Jpeg);
                }

                if (Dictionary.toggleState["Auto Label Data"] && DoLabel != null)
                {
                    var labelPath = Path.Combine("bin", "labels", $"{uuid}.txt");

                    float x = (DoLabel!.Rectangle.X + DoLabel.Rectangle.Width / 2) / width;
                    float y = (DoLabel!.Rectangle.Y + DoLabel.Rectangle.Height / 2) / height;
                    float labelWidth = DoLabel.Rectangle.Width / width;
                    float labelHeight = DoLabel.Rectangle.Height / height;

                    File.WriteAllText(labelPath, $"{DoLabel.ClassId} {x} {y} {labelWidth} {labelHeight}");
                }
            }
            catch (ArgumentException)
            {
                // Bitmap was disposed or invalid - silently ignore
            }
            catch (Exception ex)
            {
                Log(LogLevel.Error, $"SaveFrame failed: {ex.Message}");
            }
        }



        #endregion Screen Capture

        public void Dispose()
        {
            // Stop the loop. The flag is volatile; the dedicated thread's while-check picks it up
            // on the next iteration. Don't touch _sizeChangePending here — _pendingImageSize may
            // be 0 (never set by the user), and applying it would crash with array length 0.
            _isAiLoopRunning = false;
            if (_aiLoopThread != null && _aiLoopThread.IsAlive)
            {
                if (!_aiLoopThread.Join(TimeSpan.FromSeconds(1)))
                {
                    try { _aiLoopThread.Interrupt(); }
                    catch { }
                }
            }

            // Print final benchmarks
            PrintBenchmarks();

            // Dispose DXGI objects
            _captureManager.Dispose();

            // Clean up other resources
            _reusableInputArray = null;
            _reusableInputs = null;
            _onnxModel?.Dispose();
            _modeloptions?.Dispose();
        }
    }
}