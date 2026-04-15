using System.Runtime.InteropServices;

namespace FindPoints;

/// <summary>
/// 对底层 FFI 的安全封装：负责固定托管内存、调用、释放结果。
/// 所有图像数据为 BGRA/RGBA 小端字节序（每像素 4 字节），顺序必须与 Rust 侧一致。
/// </summary>
public static class FindPointsApi
{
    /// <summary>精确匹配查找。未找到返回 <see cref="PointU32.NotFound"/>。</summary>
    public static PointU32 Find(
        ReadOnlySpan<byte> parent, uint parentW, uint parentH,
        ReadOnlySpan<byte> sub, uint subW, uint subH,
        double matchRate,
        byte ignoreR, byte ignoreG, byte ignoreB)
    {
        ValidateBuffers(parent, parentW, parentH, sub, subW, subH);
        unsafe
        {
            fixed (byte* pPar = parent)
            fixed (byte* pSub = sub)
            {
                return Native.FindBytes(
                    (nint)pPar, (nuint)parent.Length, new PointU32 { X = parentW, Y = parentH },
                    (nint)pSub, (nuint)sub.Length, new PointU32 { X = subW, Y = subH },
                    matchRate, ignoreR, ignoreG, ignoreB);
            }
        }
    }

    /// <summary>带颜色容差的查找。</summary>
    public static PointU32 FindWithTolerance(
        ReadOnlySpan<byte> parent, uint parentW, uint parentH,
        ReadOnlySpan<byte> sub, uint subW, uint subH,
        double matchRate,
        byte ignoreR, byte ignoreG, byte ignoreB,
        byte tolerance)
    {
        ValidateBuffers(parent, parentW, parentH, sub, subW, subH);
        unsafe
        {
            fixed (byte* pPar = parent)
            fixed (byte* pSub = sub)
            {
                return Native.FindBytesWithTolerance(
                    (nint)pPar, (nuint)parent.Length, new PointU32 { X = parentW, Y = parentH },
                    (nint)pSub, (nuint)sub.Length, new PointU32 { X = subW, Y = subH },
                    matchRate, ignoreR, ignoreG, ignoreB, tolerance);
            }
        }
    }

    /// <summary>在指定矩形区域内查找。</summary>
    public static PointU32 FindInRegion(
        ReadOnlySpan<byte> parent, uint parentW, uint parentH,
        ReadOnlySpan<byte> sub, uint subW, uint subH,
        Region region,
        double matchRate,
        byte ignoreR, byte ignoreG, byte ignoreB)
    {
        ValidateBuffers(parent, parentW, parentH, sub, subW, subH);
        unsafe
        {
            fixed (byte* pPar = parent)
            fixed (byte* pSub = sub)
            {
                return Native.FindBytesInRegion(
                    (nint)pPar, (nuint)parent.Length, new PointU32 { X = parentW, Y = parentH },
                    (nint)pSub, (nuint)sub.Length, new PointU32 { X = subW, Y = subH },
                    region, matchRate, ignoreR, ignoreG, ignoreB);
            }
        }
    }

    /// <summary>
    /// 查找所有匹配点并自动释放原生内存。
    /// </summary>
    public static PointU32[] FindAllInRegion(
        ReadOnlySpan<byte> parent, uint parentW, uint parentH,
        ReadOnlySpan<byte> sub, uint subW, uint subH,
        Region region,
        double matchRate,
        byte ignoreR, byte ignoreG, byte ignoreB,
        int maxResults,
        int minDistance = 0,
        bool earlyExit = false)
    {
        ValidateBuffers(parent, parentW, parentH, sub, subW, subH);
        if (maxResults < 0) throw new ArgumentOutOfRangeException(nameof(maxResults));

        var config = new FindAllConfig
        {
            MaxResults = maxResults,
            MinDistance = minDistance,
            EarlyExit = earlyExit,
        };

        MultipleResults raw;
        unsafe
        {
            fixed (byte* pPar = parent)
            fixed (byte* pSub = sub)
            {
                raw = Native.FindAllBytesInRegion(
                    (nint)pPar, (nuint)parent.Length, new PointU32 { X = parentW, Y = parentH },
                    (nint)pSub, (nuint)sub.Length, new PointU32 { X = subW, Y = subH },
                    region, matchRate, ignoreR, ignoreG, ignoreB, config);
            }
        }

        try
        {
            if (raw.Points == 0 || raw.Count <= 0)
                return Array.Empty<PointU32>();

            var result = new PointU32[raw.Count];
            unsafe
            {
                var src = (PointU32*)raw.Points;
                for (int i = 0; i < raw.Count; i++)
                    result[i] = src[i];
            }
            return result;
        }
        finally
        {
            Native.FreeMultipleResults(raw);
        }
    }

    /// <summary>RGBA 四通道颜色相等判断（含 alpha）。</summary>
    public static bool ColorEqual(in Rgba a, in Rgba b, byte errorRange)
        => Native.color_equal(a, b, errorRange);

    /// <summary>RGB 三通道颜色相等判断（忽略 alpha，逐通道容差）。</summary>
    public static bool ColorEqualRgb(in Rgba a, in Rgba b, byte errorR, byte errorG, byte errorB)
        => Native.color_equal_rgb(a, b, errorR, errorG, errorB);

    private static void ValidateBuffers(
        ReadOnlySpan<byte> parent, uint pw, uint ph,
        ReadOnlySpan<byte> sub, uint sw, uint sh)
    {
        if (pw == 0 || ph == 0) throw new ArgumentException("主图像尺寸不能为 0");
        if (sw == 0 || sh == 0) throw new ArgumentException("子图像尺寸不能为 0");
        long expectedPar = (long)pw * ph * 4;
        long expectedSub = (long)sw * sh * 4;
        if (parent.Length != expectedPar)
            throw new ArgumentException($"主图像长度不匹配：期望 {expectedPar}，实际 {parent.Length}");
        if (sub.Length != expectedSub)
            throw new ArgumentException($"子图像长度不匹配：期望 {expectedSub}，实际 {sub.Length}");
        if (sw > pw || sh > ph)
            throw new ArgumentException("子图像不能大于主图像");
    }
}
