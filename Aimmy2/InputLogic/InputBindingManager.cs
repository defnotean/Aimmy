using Gma.System.MouseKeyHook;
using Other;
using System.Collections.Concurrent;
using System.Windows.Forms;

namespace InputLogic
{
    internal class InputBindingManager
    {
        private IKeyboardMouseEvents? _mEvents;

        // bindings was a plain Dictionary mutated from the UI thread (SetupDefault) while the
        // low-level hook thread iterates it via foreach. A single concurrent modification throws
        // InvalidOperationException inside a Win32 hook callback, which can exceed LowLevelHooksTimeout
        // and silently de-register the hook — aim keybind stops working until app restart.
        private readonly ConcurrentDictionary<string, string> bindings = new();
        private static readonly ConcurrentDictionary<string, bool> isHolding = new();
        private volatile string? settingBindingId = null;
        private volatile bool _disposing = false;

        public event Action<string, string>? OnBindingSet;

        public event Action<string>? OnBindingPressed;

        public event Action<string>? OnBindingReleased;

        public static bool IsHoldingBinding(string bindingId) => isHolding.TryGetValue(bindingId, out bool holding) && holding;

        public void SetupDefault(string bindingId, string keyCode)
        {
            bindings[bindingId] = keyCode;
            isHolding[bindingId] = false;
            OnBindingSet?.Invoke(bindingId, keyCode);
            EnsureHookEvents();
        }

        public void StartListeningForBinding(string bindingId)
        {
            settingBindingId = bindingId;
            EnsureHookEvents();
        }

        private void EnsureHookEvents()
        {
            if (_mEvents == null)
            {
                _mEvents = Hook.GlobalEvents();
                _mEvents.KeyDown += GlobalHookKeyDown!;
                _mEvents.MouseDown += GlobalHookMouseDown!;
                _mEvents.KeyUp += GlobalHookKeyUp!;
                _mEvents.MouseUp += GlobalHookMouseUp!;
            }
        }

        // Hook callbacks run on a Win32 low-level hook thread. Any uncaught exception there can
        // exceed LowLevelHooksTimeout and cause Windows to silently remove the hook. Every handler
        // body MUST catch — silent swallow is preferable to losing the hook.
        private void HookSafe(Action body)
        {
            if (_disposing) return;
            try { body(); }
            catch (Exception ex)
            {
                LogManager.Log(LogManager.LogLevel.Error, $"Input hook callback error: {ex.Message}");
            }
        }

        private void GlobalHookKeyDown(object sender, KeyEventArgs e) => HookSafe(() =>
        {
            var setting = settingBindingId;
            if (setting != null)
            {
                bindings[setting] = e.KeyCode.ToString();
                OnBindingSet?.Invoke(setting, e.KeyCode.ToString());
                settingBindingId = null;
                return;
            }

            string keyStr = e.KeyCode.ToString();
            foreach (var binding in bindings)
            {
                if (binding.Value == keyStr)
                {
                    isHolding[binding.Key] = true;
                    OnBindingPressed?.Invoke(binding.Key);
                }
            }
        });

        private void GlobalHookMouseDown(object sender, MouseEventArgs e) => HookSafe(() =>
        {
            var setting = settingBindingId;
            if (setting != null)
            {
                bindings[setting] = e.Button.ToString();
                OnBindingSet?.Invoke(setting, e.Button.ToString());
                settingBindingId = null;
                return;
            }

            string btnStr = e.Button.ToString();
            foreach (var binding in bindings)
            {
                if (binding.Value == btnStr)
                {
                    isHolding[binding.Key] = true;
                    OnBindingPressed?.Invoke(binding.Key);
                }
            }
        });

        private void GlobalHookKeyUp(object sender, KeyEventArgs e) => HookSafe(() =>
        {
            string keyStr = e.KeyCode.ToString();
            foreach (var binding in bindings)
            {
                if (binding.Value == keyStr)
                {
                    isHolding[binding.Key] = false;
                    OnBindingReleased?.Invoke(binding.Key);
                }
            }
        });

        private void GlobalHookMouseUp(object sender, MouseEventArgs e) => HookSafe(() =>
        {
            string btnStr = e.Button.ToString();
            foreach (var binding in bindings)
            {
                if (binding.Value == btnStr)
                {
                    isHolding[binding.Key] = false;
                    OnBindingReleased?.Invoke(binding.Key);
                }
            }
        });

        public void StopListening()
        {
            // Set disposing flag first so any in-flight hook callback bails out before touching events.
            _disposing = true;

            if (_mEvents != null)
            {
                _mEvents.KeyDown -= GlobalHookKeyDown!;
                _mEvents.MouseDown -= GlobalHookMouseDown!;
                _mEvents.KeyUp -= GlobalHookKeyUp!;
                _mEvents.MouseUp -= GlobalHookMouseUp!;
                _mEvents.Dispose();
                _mEvents = null;
            }
        }
    }
}
