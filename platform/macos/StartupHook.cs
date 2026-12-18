using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

// Loaded only by the native Mac launcher. Scope the resolver to the one assembly
// that supplies Renderite's queue implementation. Leave other P/Invokes alone.
internal static class StartupHook
{
    private static readonly Lazy<IntPtr> Bridge = new(() => NativeLibrary.Load(
        Path.Combine(Path.GetDirectoryName(typeof(StartupHook).Assembly.Location)!,
                     "libRenderideIPC.dylib")));

    public static void Initialize()
    {
        if (!OperatingSystem.IsMacOS()) return;
        AppDomain.CurrentDomain.AssemblyLoad += OnAssemblyLoad;
        foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
            Register(assembly);
    }

    private static void OnAssemblyLoad(object? sender, AssemblyLoadEventArgs args) =>
        Register(args.LoadedAssembly);

    private static void Register(Assembly assembly)
    {
        if (assembly.GetName().Name != "YellowDogMan.Cloudtoid.Interprocess") return;
        AppDomain.CurrentDomain.AssemblyLoad -= OnAssemblyLoad;
        NativeLibrary.SetDllImportResolver(assembly, (name, _, _) =>
            name == "libSystem.dylib" ? Bridge.Value : IntPtr.Zero);
    }
}
