using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

// A managed publisher and an independent native waiter must see the same queue.
internal static class Program
{
    [DllImport("libSystem.dylib", EntryPoint = "sem_open", SetLastError = true)]
    private static extern IntPtr Create(string name, int flags);
    [DllImport("libSystem.dylib", EntryPoint = "sem_unlink")]
    private static extern int Unlink(string name);
    [DllImport("libSystem.dylib", EntryPoint = "sem_post")]
    private static extern int Post(IntPtr sem);
    [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "sem_open")]
    private static extern IntPtr Open(string name, int flags);
    [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "sem_trywait")]
    private static extern int TryWait(IntPtr sem);
    [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "sem_close")]
    private static extern int Close(IntPtr sem);

    public static void Main()
    {
        string name = "/ct.ip." + Guid.NewGuid().ToString("N") + "BackgroundA";
        string alias = "/sem_" + Convert.ToBase64String(
            SHA256.HashData(Encoding.UTF8.GetBytes(name)))[..24].Replace('+', '-').Replace('/', '_');
        IntPtr publisher = Create(name, 0x200);
        if (publisher == -1) throw new Exception($"sem_open failed: {Marshal.GetLastPInvokeError()}");
        try
        {
            IntPtr waiter = Open(alias, 0);
            if (waiter == -1) throw new Exception("Native waiter could not open the queue");
            try
            {
                if (TryWait(waiter) == 0 || Post(publisher) != 0 || TryWait(waiter) != 0)
                    throw new Exception("Queue signal mismatch");
            }
            finally { Close(waiter); }
        }
        finally { Close(publisher); Unlink(name); }
        if (Open(alias, 0) != -1) throw new Exception("Queue semaphore was not removed");
    }
}
