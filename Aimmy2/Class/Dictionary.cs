using System.Collections.Concurrent;
using Visuality;

namespace Aimmy2.Class
{
    public static class Dictionary
    {
        public static string lastLoadedModel = "N/A";
        public static string lastLoadedConfig = "N/A";
        public static DetectedPlayerWindow? DetectedPlayerOverlay;
        public static FOV? FOVWindow;

        public static ConcurrentDictionary<string, dynamic> bindingSettings = new(new System.Collections.Generic.Dictionary<string, dynamic>
        {
            { "Aim Keybind", "Right" },
            { "Second Aim Keybind", "LMenu" },
            { "Dynamic FOV Keybind", "Left" },
            { "Emergency Stop Keybind", "Delete" },
            { "Model Switch Keybind", "OemPipe" }
        });

        public static ConcurrentDictionary<string, dynamic> sliderSettings = new(new System.Collections.Generic.Dictionary<string, dynamic>
        {
            { "Suggested Model", "" },
            { "FOV Size", 640 },
            { "Dynamic FOV Size", 200 },
            { "Mouse Sensitivity (+/-)", 0.80 },
            { "Mouse Jitter", 4 },
            { "Sticky Aim Threshold", 50 },
            { "Y Offset (Up/Down)", 0 },
            { "Y Offset (%)", 50 },
            { "X Offset (Left/Right)", 0 },
            { "X Offset (%)", 50 },
            { "EMA Smoothening", 0.5 },
            { "Kalman Lead Time", 0.10 },
            { "WiseTheFox Lead Time", 0.15 },
            { "Shalloe Lead Multiplier", 3.0 },
            { "Auto Trigger Delay", 0.1 },
            { "AI Minimum Confidence", 45 },
            { "AI Confidence Font Size", 20 },
            { "Corner Radius", 0 },
            { "Border Thickness", 1 },
            { "Opacity", 1 }
        });

        // INVARIANT: keys in toggleState MUST exactly match the UI control names — they are
        // looked up by string from XAML and from feature code via Dictionary.toggleState["..."].
        public static ConcurrentDictionary<string, dynamic> toggleState = new(new System.Collections.Generic.Dictionary<string, dynamic>
        {
            { "Aim Assist", false },
            { "Sticky Aim", false },
            { "Constant AI Tracking", false },
            { "Predictions", false },
            { "EMA Smoothening", false },
            { "Enable Model Switch Keybind", true },
            { "Auto Trigger", false },
            { "FOV", false },
            { "Dynamic FOV", false },
            { "Third Person Support", false },
            { "Masking", false },
            { "Show Detected Player", false },
            { "Cursor Check", false },
            { "Spray Mode", false },
            { "Show FOV", true },
            { "Show AI Confidence", false },
            { "Show Tracers", false },
            { "Collect Data While Playing", false },
            { "Auto Label Data", false },
            { "LG HUB Mouse Movement", false },
            { "Mouse Background Effect", true },
            { "Debug Mode", false },
            { "UI TopMost", false },
            { "StreamGuard", false },
            { "X Axis Percentage Adjustment", false },
            { "Y Axis Percentage Adjustment", false }
        });

        public static ConcurrentDictionary<string, dynamic> minimizeState = new(new System.Collections.Generic.Dictionary<string, dynamic>
        {
            { "Aim Assist", false },
            { "Aim Config", false },
            { "Predictions", false },
            { "Auto Trigger", false },
            { "FOV Config", false },
            { "ESP Config", false },
            { "Model Settings", false },
            { "Settings Menu", false },
            { "X/Y Percentage Adjustment", false },
            { "Theme Settings", false },
            { "Screen Settings", false }
        });

        public static ConcurrentDictionary<string, dynamic> dropdownState = new(new System.Collections.Generic.Dictionary<string, dynamic>
        {
            { "Prediction Method", "Kalman Filter" },
            { "Detection Area Type", "Closest to Center Screen" },
            { "Aiming Boundaries Alignment", "Center" },
            { "Mouse Movement Method", "Mouse Event" },
            { "Screen Capture Method", "DirectX" },
            { "Tracer Position", "Bottom" },
            { "Movement Path", "Cubic Bezier" },
            { "Image Size", "640" },
            { "Target Class", "Best Confidence" }
        });

        public static ConcurrentDictionary<string, dynamic> colorState = new(new System.Collections.Generic.Dictionary<string, dynamic>
        {
            { "FOV Color", "#FF8080FF" },
            { "Detected Player Color", "#FF00FFFF" },
            { "Theme Color", "#FF722ED1" }
        });

        public static ConcurrentDictionary<string, dynamic> filelocationState = new(new System.Collections.Generic.Dictionary<string, dynamic>
        {
            { "ddxoft DLL Location", "" }
        });

        /// <summary>
        /// Clamps all slider settings to their valid ranges.
        /// Called after loading a config file to prevent corrupted/hand-edited
        /// values from causing undefined behaviour.
        /// </summary>
        public static void ValidateSettings()
        {
            static void Clamp(ConcurrentDictionary<string, dynamic> dict, string key, double min, double max)
            {
                if (!dict.ContainsKey(key)) return;
                try
                {
                    // Convert.ToDouble handles int, long, double, decimal, and numeric strings
                    double v = Convert.ToDouble(dict[key]);

                    // NaN/Infinity poison the downstream math (Math.Clamp returns NaN for NaN input;
                    // NaN < x and NaN > x both evaluate false, so the FOV filter would let every
                    // detection through). Snap to the midpoint as a safe recovery value.
                    if (double.IsNaN(v) || double.IsInfinity(v))
                    {
                        dict[key] = (min + max) / 2.0;
                        return;
                    }

                    dict[key] = Math.Clamp(v, min, max);
                }
                catch
                {
                    // Leave the entry alone — don't overwrite a corrupt value with a guessed default
                }
            }

            Clamp(sliderSettings, "FOV Size",                  10,   800);
            Clamp(sliderSettings, "Dynamic FOV Size",           10,   800);
            Clamp(sliderSettings, "Mouse Sensitivity (+/-)",    0.01, 1.0);
            Clamp(sliderSettings, "Mouse Jitter",               0,    20);
            Clamp(sliderSettings, "Sticky Aim Threshold",       1,    400);
            Clamp(sliderSettings, "Y Offset (Up/Down)",        -200,  200);
            Clamp(sliderSettings, "Y Offset (%)",               0,    100);
            Clamp(sliderSettings, "X Offset (Left/Right)",     -200,  200);
            Clamp(sliderSettings, "X Offset (%)",               0,    100);
            Clamp(sliderSettings, "EMA Smoothening",            0.01, 1.0);
            Clamp(sliderSettings, "Kalman Lead Time",           0,    1.0);
            Clamp(sliderSettings, "WiseTheFox Lead Time",       0,    1.0);
            Clamp(sliderSettings, "Shalloe Lead Multiplier",    0.1,  10);
            Clamp(sliderSettings, "Auto Trigger Delay",         0,    5.0);
            Clamp(sliderSettings, "AI Minimum Confidence",      1,    99);
            Clamp(sliderSettings, "AI Confidence Font Size",    8,    72);
            Clamp(sliderSettings, "Corner Radius",              0,    50);
            Clamp(sliderSettings, "Border Thickness",           0,    10);
            Clamp(sliderSettings, "Opacity",                    0,    1.0);
        }
    }
}