using Newtonsoft.Json;
using Other;
using System.IO;

namespace Class
{
    internal class SaveDictionary
    {
        // Ensure all required directories exist at startup
        public static void EnsureDirectoriesExist()
        {
            var requiredDirectories = new[]
            {
                "bin",
                "bin\\configs",
                "bin\\images",   // Fix: was missing, caused crash when Collect Data While Playing enabled
                "bin\\labels",
                "bin\\models"
            };

            foreach (var dir in requiredDirectories)
            {
                if (!Directory.Exists(dir))
                {
                    try
                    {
                        Directory.CreateDirectory(dir);
                    }
                    catch (Exception ex)
                    {
                        LogManager.Log(LogManager.LogLevel.Error, $"Failed to create directory {dir}: {ex.Message}", true);
                    }
                }
            }
        }
        public static void WriteJSON(IDictionary<string, dynamic> dictionary, string path = "bin\\configs\\Default.cfg", string SuggestedModel = "", string ExtraStrings = "")
        {
            try
            {
                // Ensure the directory exists
                string? directory = Path.GetDirectoryName(path);
                if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
                {
                    Directory.CreateDirectory(directory);
                }

                var SavedJSONSettings = new Dictionary<string, dynamic>(dictionary);
                if (!string.IsNullOrEmpty(SuggestedModel) && SavedJSONSettings.ContainsKey("Suggested Model"))
                {
                    SavedJSONSettings["Suggested Model"] = SuggestedModel + ".onnx" + ExtraStrings;
                }

                string json = JsonConvert.SerializeObject(SavedJSONSettings, Formatting.Indented);

                // Atomic write: serialize to a sibling .tmp first, then File.Move with overwrite.
                // Prevents a half-written config from being read on next launch if the process
                // dies (or the file is held open by a watcher/AV) between truncate and flush.
                string tmpPath = path + ".tmp";
                File.WriteAllText(tmpPath, json);
                File.Move(tmpPath, path, overwrite: true);
            }
            catch (Exception ex)
            {
                LogManager.Log(LogManager.LogLevel.Error, $"Error writing JSON: {ex.Message}", true);
            }
        }

        public static void LoadJSON(IDictionary<string, dynamic> dictionary, string path = "bin\\configs\\Default.cfg", bool strict = true)
        {
            try
            {
                // Ensure the directory exists before checking for the file
                string? directory = Path.GetDirectoryName(path);
                if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
                {
                    Directory.CreateDirectory(directory);
                }

                if (!File.Exists(path))
                {
                    WriteJSON(dictionary, path);
                    return;
                }

                var configuration = JsonConvert.DeserializeObject<Dictionary<string, dynamic>>(File.ReadAllText(path));
                if (configuration == null) return;

                foreach (var (key, value) in configuration)
                {
                    if (dictionary.ContainsKey(key))
                    {
                        dictionary[key] = value;
                    }
                    else if (!strict)
                    {
                        dictionary[key] = value;
                    }
                }

                // Validate loaded values are within safe ranges
                Aimmy2.Class.Dictionary.ValidateSettings();
            }
            catch (Exception ex)
            {
                // Log the actual cause BEFORE we overwrite the file — otherwise a single typo in a
                // hand-edited config silently destroys the user's saved values with no breadcrumbs.
                LogManager.Log(LogManager.LogLevel.Warning,
                    $"Config load failed for {path}, preserving original and restoring defaults: {ex.Message}", true);

                // Move the bad file aside so the user can recover.
                try
                {
                    if (File.Exists(path))
                    {
                        string backup = $"{path}.broken-{DateTime.UtcNow:yyyyMMddHHmmss}";
                        File.Move(path, backup, overwrite: true);
                    }
                }
                catch
                {
                    // best effort
                }

                try
                {
                    WriteJSON(dictionary, path);
                }
                catch
                {
                    LogManager.Log(LogManager.LogLevel.Error,
                        $"Error loading JSON and could not restore defaults: {ex.Message}", true);
                }
            }
        }
    }
}