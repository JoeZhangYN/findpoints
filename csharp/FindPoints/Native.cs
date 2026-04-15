using System.Runtime.InteropServices;

namespace FindPoints;

[StructLayout(LayoutKind.Sequential)]
public struct PointU32
{
    public uint X;
    public uint Y;

    public static readonly PointU32 NotFound = new() { X = 245760, Y = 143640 };

    public bool IsNotFound => X == NotFound.X && Y == NotFound.Y;

    public override string ToString() => IsNotFound ? "NotFound" : $"({X},{Y})";
}

[StructLayout(LayoutKind.Sequential)]
public struct Rgba
{
    public byte R;
    public byte G;
    public byte B;
    public byte A;

    public Rgba(byte r, byte g, byte b, byte a = 255)
    {
        R = r; G = g; B = b; A = a;
    }
}

[StructLayout(LayoutKind.Sequential)]
public struct Region
{
    public uint X;
    public uint Y;
    public uint Width;
    public uint Height;

    public Region(uint x, uint y, uint width, uint height)
    {
        X = x; Y = y; Width = width; Height = height;
    }
}

[StructLayout(LayoutKind.Sequential)]
public struct MultipleResults
{
    public nint Points;
    public int Count;
    public int Capacity;
}

[StructLayout(LayoutKind.Sequential)]
public struct FindAllConfig
{
    public int MaxResults;
    public int MinDistance;
    [MarshalAs(UnmanagedType.I1)]
    public bool EarlyExit;
}

internal static class Native
{
    private const string Dll = "findpoints";
    private const CallingConvention Cc = CallingConvention.Cdecl;

    [DllImport(Dll, CallingConvention = Cc)]
    public static extern PointU32 FindBytes(
        nint n1, nuint len1, PointU32 tup1,
        nint n2, nuint len2, PointU32 tup2,
        double matchRate,
        byte ignoreR, byte ignoreG, byte ignoreB);

    [DllImport(Dll, CallingConvention = Cc)]
    public static extern PointU32 FindBytesWithTolerance(
        nint n1, nuint len1, PointU32 tup1,
        nint n2, nuint len2, PointU32 tup2,
        double matchRate,
        byte ignoreR, byte ignoreG, byte ignoreB,
        byte tolerance);

    [DllImport(Dll, CallingConvention = Cc)]
    public static extern PointU32 FindBytesInRegion(
        nint n1, nuint len1, PointU32 tup1,
        nint n2, nuint len2, PointU32 tup2,
        Region region,
        double matchRate,
        byte ignoreR, byte ignoreG, byte ignoreB);

    [DllImport(Dll, CallingConvention = Cc)]
    public static extern MultipleResults FindAllBytesInRegion(
        nint n1, nuint len1, PointU32 tup1,
        nint n2, nuint len2, PointU32 tup2,
        Region region,
        double matchRate,
        byte ignoreR, byte ignoreG, byte ignoreB,
        FindAllConfig config);

    [DllImport(Dll, CallingConvention = Cc)]
    public static extern void FreeMultipleResults(MultipleResults results);

    [DllImport(Dll, CallingConvention = Cc)]
    public static extern Rgba rgba_new(byte r, byte g, byte b, byte a);

    [DllImport(Dll, CallingConvention = Cc)]
    [return: MarshalAs(UnmanagedType.I1)]
    public static extern bool color_equal(in Rgba a, in Rgba b, byte errorRange);

    [DllImport(Dll, CallingConvention = Cc)]
    [return: MarshalAs(UnmanagedType.I1)]
    public static extern bool color_equal_rgb(
        in Rgba a, in Rgba b,
        byte errorR, byte errorG, byte errorB);
}
