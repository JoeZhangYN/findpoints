using FindPoints;

// ========== 构造测试图像 ==========
// 主图 40x40 纯黑；在 (7,5) 嵌入一块 4x4 红色子图，再在 (20,25) 嵌入第二块。
const uint ParentW = 40, ParentH = 40;
const uint SubW = 4, SubH = 4;

var sub = MakeSolid(SubW, SubH, new Rgba(255, 0, 0, 255));
var parent = MakeSolid(ParentW, ParentH, new Rgba(0, 0, 0, 255));
Embed(parent, ParentW, sub, SubW, SubH, 7, 5);
Embed(parent, ParentW, sub, SubW, SubH, 20, 25);

// ========== 1. 精确匹配 ==========
var p1 = FindPointsApi.Find(
    parent, ParentW, ParentH,
    sub, SubW, SubH,
    matchRate: 1.0,
    ignoreR: 128, ignoreG: 128, ignoreB: 128);
Console.WriteLine($"[Find] 找到点：{p1}  (期望非 NotFound)");

// ========== 2. 容差匹配：把主图目标点改成近似色 ==========
var parentApprox = (byte[])parent.Clone();
WritePixel(parentApprox, ParentW, 7, 5, new Rgba(252, 3, 4, 255));  // 近似红
WritePixel(parentApprox, ParentW, 8, 5, new Rgba(253, 2, 1, 255));
var p2 = FindPointsApi.FindWithTolerance(
    parentApprox, ParentW, ParentH,
    sub, SubW, SubH,
    matchRate: 0.9,
    ignoreR: 128, ignoreG: 128, ignoreB: 128,
    tolerance: 5);
Console.WriteLine($"[FindWithTolerance] 找到点：{p2}");

// ========== 3. 区域查找（只在右下角区域搜） ==========
var region = new Region(x: 15, y: 20, width: 25, height: 20);
var p3 = FindPointsApi.FindInRegion(
    parent, ParentW, ParentH,
    sub, SubW, SubH,
    region,
    matchRate: 1.0,
    ignoreR: 128, ignoreG: 128, ignoreB: 128);
Console.WriteLine($"[FindInRegion] 区域 {region.X},{region.Y} {region.Width}x{region.Height} -> {p3}  (期望 (20,25))");

// ========== 4. 多点查找 ==========
var all = FindPointsApi.FindAllInRegion(
    parent, ParentW, ParentH,
    sub, SubW, SubH,
    new Region(0, 0, ParentW, ParentH),
    matchRate: 1.0,
    ignoreR: 128, ignoreG: 128, ignoreB: 128,
    maxResults: 32,
    minDistance: 5,
    earlyExit: false);
Console.WriteLine($"[FindAllInRegion] 匹配数：{all.Length}");
foreach (var pt in all)
    Console.WriteLine($"  - {pt}");

// ========== 5. 颜色比较 ==========
var c1 = new Rgba(100, 150, 200, 255);
var c2 = new Rgba(102, 153, 198, 255);
Console.WriteLine($"[ColorEqual] {c1} vs {c2} err=5 -> {FindPointsApi.ColorEqual(c1, c2, 5)}");
Console.WriteLine($"[ColorEqualRgb] err=(3,3,3) -> {FindPointsApi.ColorEqualRgb(c1, c2, 3, 3, 3)}");

// ========== helpers ==========
static byte[] MakeSolid(uint w, uint h, Rgba color)
{
    var buf = new byte[w * h * 4];
    for (int i = 0; i < buf.Length; i += 4)
    {
        buf[i] = color.R;
        buf[i + 1] = color.G;
        buf[i + 2] = color.B;
        buf[i + 3] = color.A;
    }
    return buf;
}

static void Embed(byte[] dst, uint dstW, byte[] src, uint srcW, uint srcH, uint ox, uint oy)
{
    for (uint sy = 0; sy < srcH; sy++)
    {
        for (uint sx = 0; sx < srcW; sx++)
        {
            uint srcIdx = (sy * srcW + sx) * 4;
            uint dstIdx = ((oy + sy) * dstW + (ox + sx)) * 4;
            dst[dstIdx] = src[srcIdx];
            dst[dstIdx + 1] = src[srcIdx + 1];
            dst[dstIdx + 2] = src[srcIdx + 2];
            dst[dstIdx + 3] = src[srcIdx + 3];
        }
    }
}

static void WritePixel(byte[] buf, uint w, uint x, uint y, Rgba color)
{
    uint idx = (y * w + x) * 4;
    buf[idx] = color.R;
    buf[idx + 1] = color.G;
    buf[idx + 2] = color.B;
    buf[idx + 3] = color.A;
}
