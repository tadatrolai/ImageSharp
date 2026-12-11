// Copyright (c) Six Labors.
// Licensed under the Six Labors Split License.

using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SixLabors.ImageSharp.Memory;
using SixLabors.ImageSharp.PixelFormats;

namespace SixLabors.ImageSharp.Processing.Processors.Convolution;

/// <summary>
/// Defines a box blur processor with horizontal and vertical radii.
/// </summary>
public sealed class BoxBlurProcessor : IImageProcessor
{
    /// <summary>
    /// The default radius used by the parameterless constructor.
    /// </summary>
    public const int DefaultRadius = 7;

    /// <summary>
    /// Periodic re-sum stride in pixels or rows to bound floating-point drift on wide and HDR images.
    /// </summary>
    internal const int ResumInterval = 256;

    /// <summary>
    /// Number of pixels (256 pixels = 4 KB) processed per L1-cache tile during initial vertical window summation.
    /// </summary>
    private const int TilePixels = 256;

    /// <summary>
    /// Initializes a new instance of the <see cref="BoxBlurProcessor"/> class.
    /// </summary>
    public BoxBlurProcessor()
        : this(DefaultRadius)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="BoxBlurProcessor"/> class.
    /// </summary>
    /// <param name="radius">The radius value representing the size of the area to sample along both axes.</param>
    public BoxBlurProcessor(int radius)
        : this(radius, radius, BorderWrappingMode.Repeat, BorderWrappingMode.Repeat)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="BoxBlurProcessor"/> class.
    /// </summary>
    /// <param name="radius">The radius value representing the size of the area to sample along both axes.</param>
    /// <param name="borderWrapModeX">The <see cref="BorderWrappingMode"/> to use when mapping pixels outside the border in the X direction.</param>
    /// <param name="borderWrapModeY">The <see cref="BorderWrappingMode"/> to use when mapping pixels outside the border in the Y direction.</param>
    public BoxBlurProcessor(int radius, BorderWrappingMode borderWrapModeX, BorderWrappingMode borderWrapModeY)
        : this(radius, radius, borderWrapModeX, borderWrapModeY)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="BoxBlurProcessor"/> class.
    /// </summary>
    /// <param name="radiusX">The horizontal sampling radius. Zero skips horizontal blurring.</param>
    /// <param name="radiusY">The vertical sampling radius. Zero skips vertical blurring.</param>
    public BoxBlurProcessor(int radiusX, int radiusY)
        : this(radiusX, radiusY, BorderWrappingMode.Repeat, BorderWrappingMode.Repeat)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="BoxBlurProcessor"/> class.
    /// </summary>
    /// <param name="radiusX">The horizontal sampling radius. Zero skips horizontal blurring.</param>
    /// <param name="radiusY">The vertical sampling radius. Zero skips vertical blurring.</param>
    /// <param name="borderWrapModeX">The <see cref="BorderWrappingMode"/> to use when mapping pixels outside the border in the X direction.</param>
    /// <param name="borderWrapModeY">The <see cref="BorderWrappingMode"/> to use when mapping pixels outside the border in the Y direction.</param>
    public BoxBlurProcessor(int radiusX, int radiusY, BorderWrappingMode borderWrapModeX, BorderWrappingMode borderWrapModeY)
    {
        const int maxRadius = (int.MaxValue - 1) / 2;
        Guard.MustBeBetweenOrEqualTo(radiusX, 0, maxRadius, nameof(radiusX));
        Guard.MustBeBetweenOrEqualTo(radiusY, 0, maxRadius, nameof(radiusY));

        this.RadiusX = radiusX;
        this.RadiusY = radiusY;
        this.BorderWrapModeX = borderWrapModeX;
        this.BorderWrapModeY = borderWrapModeY;
    }

    /// <summary>
    /// Defines SIMD forms of a single-side delta update (<c>Add</c> or <c>Subtract</c>) for <see cref="StepVerticalSum"/>.
    /// </summary>
    private interface IDeltaOperator
    {
        /// <summary>
        /// Applies the delta to one <see cref="Vector128{T}"/> pixel sum.
        /// </summary>
        /// <param name="sum">The current running sum.</param>
        /// <param name="delta">The entering or leaving row values.</param>
        /// <returns>The updated running sum.</returns>
        public static abstract Vector128<float> Invoke(Vector128<float> sum, Vector128<float> delta);

        /// <summary>
        /// Applies the delta to two <see cref="Vector256{T}"/> pixel sums.
        /// </summary>
        /// <param name="sum">The current running sum.</param>
        /// <param name="delta">The entering or leaving row values.</param>
        /// <returns>The updated running sum.</returns>
        public static abstract Vector256<float> Invoke(Vector256<float> sum, Vector256<float> delta);

        /// <summary>
        /// Applies the delta to four <see cref="Vector512{T}"/> pixel sums.
        /// </summary>
        /// <param name="sum">The current running sum.</param>
        /// <param name="delta">The entering or leaving row values.</param>
        /// <returns>The updated running sum.</returns>
        public static abstract Vector512<float> Invoke(Vector512<float> sum, Vector512<float> delta);
    }

    /// <summary>
    /// Gets the horizontal blur radius.
    /// </summary>
    public int RadiusX { get; }

    /// <summary>
    /// Gets the vertical blur radius.
    /// </summary>
    public int RadiusY { get; }

    /// <summary>
    /// Gets the <see cref="BorderWrappingMode"/> to use when mapping pixels outside the border in the X direction.
    /// </summary>
    public BorderWrappingMode BorderWrapModeX { get; }

    /// <summary>
    /// Gets the <see cref="BorderWrappingMode"/> to use when mapping pixels outside the border in the Y direction.
    /// </summary>
    public BorderWrappingMode BorderWrapModeY { get; }

    /// <inheritdoc />
    public IImageProcessor<TPixel> CreatePixelSpecificProcessor<TPixel>(Configuration configuration, Image<TPixel> source, Rectangle sourceRectangle)
        where TPixel : unmanaged, IPixel<TPixel>
        => new BoxBlurProcessor<TPixel>(configuration, this, source, sourceRectangle);

    /// <summary>
    /// Applies an O(1)-per-pixel horizontal box blur over a padded <see cref="Vector4"/> row.
    /// Kept on this non-generic type so JIT and NativeAOT compile it once across all pixel formats.
    /// </summary>
    /// <param name="paddedSource">The padded source row of length at least <c>target.Length + kernelWidth - 1</c>.</param>
    /// <param name="target">The destination row.</param>
    /// <param name="kernelWidth">The positive box window width (<c>2 * radiusX + 1</c>).</param>
    internal static void BlurHorizontalRow(
        ReadOnlySpan<Vector4> paddedSource,
        Span<Vector4> target,
        int kernelWidth)
    {
        int width = target.Length;
        float invWidth = 1F / kernelWidth;
        ref Vector4 srcBase = ref MemoryMarshal.GetReference(paddedSource);
        ref Vector4 dstBase = ref MemoryMarshal.GetReference(target);

        // Sliding-window subtraction accumulates rounding drift when large HDR values enter and leave the window.
        // Re-summing every ResumInterval pixels bounds drift while keeping amortized O(1) cost.
        for (int blockStart = 0; blockStart < width; blockStart += ResumInterval)
        {
            int blockEnd = Math.Min(blockStart + ResumInterval, width);
            Vector4 sum = Vector4.Zero;

            // Prime the window sum for the first pixel in this block.
            for (int k = 0; k < kernelWidth; k++)
            {
                sum += Unsafe.Add(ref srcBase, (uint)(blockStart + k));
            }

            // Slide the window right one pixel at a time; peel the final store to keep the inner loop branch-free.
            int lastX = blockEnd - 1;
            for (int x = blockStart; x < lastX; x++)
            {
                Unsafe.Add(ref dstBase, (uint)x) = sum * invWidth;
                sum += Unsafe.Add(ref srcBase, (uint)(x + kernelWidth)) - Unsafe.Add(ref srcBase, (uint)x);
            }

            Unsafe.Add(ref dstBase, (uint)lastX) = sum * invWidth;
        }
    }

    /// <summary>
    /// Initializes an O(1) vertical box-blur running sum across <paramref name="mappedRows"/> and stores the scaled row in <paramref name="target"/>.
    /// </summary>
    /// <param name="source">The compact intermediate float plane.</param>
    /// <param name="mappedRows">The vertical tap row indices; negative entries represent transparent zero.</param>
    /// <param name="invHeight">The reciprocal of the vertical window height.</param>
    /// <param name="runningSum">The running sum row to initialize.</param>
    /// <param name="target">The destination scaled row.</param>
    internal static void InitVerticalSum(
        Buffer2D<Vector4> source,
        ReadOnlySpan<int> mappedRows,
        float invHeight,
        Span<Vector4> runningSum,
        Span<Vector4> target)
    {
        int minRow = int.MaxValue;
        int maxRow = int.MinValue;

        for (int ky = 0; ky < mappedRows.Length; ky++)
        {
            int srcY = mappedRows[ky];
            if (srcY < 0)
            {
                continue;
            }

            if (srcY < minRow)
            {
                minRow = srcY;
            }

            if (srcY > maxRow)
            {
                maxRow = srcY;
            }
        }

        if (minRow > maxRow)
        {
            runningSum.Clear();
            target.Clear();
            return;
        }

        int width = runningSum.Length;
        int rowStride = source.Width;
        int requiredRows = maxRow - minRow + 1;
        Span<Vector4> blockSpan = source.DangerousGetRows(minRow, out int availableRows);
        bool contiguous = availableRows >= requiredRows;

        // Tile in 4 KB chunks (256 pixels) so runningSum stays in L1 cache while summing all kernelHeight rows and scaling.
        for (int chunkCol = 0; chunkCol < width; chunkCol += TilePixels)
        {
            int chunkCols = Math.Min(TilePixels, width - chunkCol);
            Span<float> sumChunk = MemoryMarshal.Cast<Vector4, float>(runningSum.Slice(chunkCol, chunkCols));
            Span<float> dstChunk = MemoryMarshal.Cast<Vector4, float>(target.Slice(chunkCol, chunkCols));
            bool initialized = false;

            for (int ky = 0; ky < mappedRows.Length; ky++)
            {
                int srcY = mappedRows[ky];
                if (srcY < 0)
                {
                    continue;
                }

                ReadOnlySpan<Vector4> srcVectors = contiguous
                    ? blockSpan.Slice(((srcY - minRow) * rowStride) + chunkCol, chunkCols)
                    : source.DangerousGetRowSpan(srcY).Slice(chunkCol, chunkCols);

                ReadOnlySpan<float> srcChunk = MemoryMarshal.Cast<Vector4, float>(srcVectors);

                if (!initialized)
                {
                    srcChunk.CopyTo(sumChunk);
                    initialized = true;
                }
                else
                {
                    TensorPrimitives.Add(sumChunk, srcChunk, sumChunk);
                }
            }

            TensorPrimitives.Multiply(sumChunk, invHeight, dstChunk);
        }
    }

    /// <summary>
    /// Advances an O(1) vertical box-blur running sum in one fused load/store pass:
    /// updates <paramref name="runningSum"/> by adding <paramref name="enteringRow"/> and subtracting <paramref name="leavingRow"/>,
    /// then writes <c>runningSum * invHeight</c> to <paramref name="target"/>.
    /// </summary>
    /// <param name="runningSum">The running sum row updated in place.</param>
    /// <param name="leavingRow">The row leaving the window, or empty when out of bounds under <see cref="BorderWrappingMode.None"/>.</param>
    /// <param name="enteringRow">The row entering the window, or empty when out of bounds under <see cref="BorderWrappingMode.None"/>.</param>
    /// <param name="invHeight">The reciprocal of the vertical window height.</param>
    /// <param name="target">The destination scaled row.</param>
    internal static void StepVerticalSum(
        Span<Vector4> runningSum,
        ReadOnlySpan<Vector4> leavingRow,
        ReadOnlySpan<Vector4> enteringRow,
        float invHeight,
        Span<Vector4> target)
    {
        bool hasLeaving = !leavingRow.IsEmpty;
        bool hasEntering = !enteringRow.IsEmpty;

        // Every branch performs a single fused load/store pass over runningSum and target.
        // floatCount = runningSum.Length * 4 is divisible by 4, so Vector128 handles both remainders and software fallback.
        if (hasLeaving && hasEntering)
        {
            StepVerticalBoth(runningSum, leavingRow, enteringRow, invHeight, target);
        }
        else if (hasEntering)
        {
            StepVerticalSingle<AddDeltaOperator>(runningSum, enteringRow, invHeight, target);
        }
        else if (hasLeaving)
        {
            StepVerticalSingle<SubtractDeltaOperator>(runningSum, leavingRow, invHeight, target);
        }
        else
        {
            TensorPrimitives.Multiply(
                MemoryMarshal.Cast<Vector4, float>(runningSum),
                invHeight,
                MemoryMarshal.Cast<Vector4, float>(target));
        }
    }

    /// <summary>
    /// Fused single-pass SIMD update when both leaving and entering rows are in bounds:
    /// updates <c>runningSum += enteringRow - leavingRow</c> and stores <c>runningSum * invHeight</c> into <paramref name="target"/>.
    /// </summary>
    /// <param name="runningSum">The running sum row updated in place.</param>
    /// <param name="leavingRow">The row leaving the vertical window.</param>
    /// <param name="enteringRow">The row entering the vertical window.</param>
    /// <param name="invHeight">The reciprocal of the vertical window height.</param>
    /// <param name="target">The destination scaled row.</param>
    private static void StepVerticalBoth(
        Span<Vector4> runningSum,
        ReadOnlySpan<Vector4> leavingRow,
        ReadOnlySpan<Vector4> enteringRow,
        float invHeight,
        Span<Vector4> target)
    {
        // Lane layout: contiguous interleaved [R, G, B, A] floats with unaligned LoadUnsafe/StoreUnsafe.
        // Fusing runningSum update and scaling reads runningSum once and writes runningSum and target once.
        // floatCount = runningSum.Length * 4 is divisible by 4, so Vector128 finishes both remainders and software fallback.
        Span<float> sumFloats = MemoryMarshal.Cast<Vector4, float>(runningSum);
        int floatCount = sumFloats.Length;
        ref float sumBase = ref MemoryMarshal.GetReference(sumFloats);
        ref float leaveBase = ref Unsafe.As<Vector4, float>(ref MemoryMarshal.GetReference(leavingRow));
        ref float enterBase = ref Unsafe.As<Vector4, float>(ref MemoryMarshal.GetReference(enteringRow));
        ref float dstBase = ref Unsafe.As<Vector4, float>(ref MemoryMarshal.GetReference(target));
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            nuint count = sumFloats.Vector512Count();
            if (count > 0)
            {
                Vector512<float> vScale = Vector512.Create(invHeight);

                // 4 pixels (16 floats) per step.
                for (nuint block = 0; block < count; block++, i += Vector512<float>.Count)
                {
                    nuint offset = (uint)i;
                    Vector512<float> sum = Vector512.LoadUnsafe(ref sumBase, offset) +
                        (Vector512.LoadUnsafe(ref enterBase, offset) - Vector512.LoadUnsafe(ref leaveBase, offset));

                    sum.StoreUnsafe(ref sumBase, offset);
                    (sum * vScale).StoreUnsafe(ref dstBase, offset);
                }
            }
        }

        if (Vector256.IsHardwareAccelerated)
        {
            nuint count = (floatCount - i).Vector256Count<float>();
            if (count > 0)
            {
                Vector256<float> vScale = Vector256.Create(invHeight);

                // 2 pixels (8 floats) per step; handles 2- or 3-pixel remainders after Vector512.
                for (nuint block = 0; block < count; block++, i += Vector256<float>.Count)
                {
                    nuint offset = (uint)i;
                    Vector256<float> sum = Vector256.LoadUnsafe(ref sumBase, offset) +
                        (Vector256.LoadUnsafe(ref enterBase, offset) - Vector256.LoadUnsafe(ref leaveBase, offset));

                    sum.StoreUnsafe(ref sumBase, offset);
                    (sum * vScale).StoreUnsafe(ref dstBase, offset);
                }
            }
        }

        nuint tailCount = (floatCount - i).Vector128Count<float>();
        if (tailCount > 0)
        {
            Vector128<float> vScale128 = Vector128.Create(invHeight);

            // 1 pixel (4 floats) per step; finishes all remaining pixels and serves as the non-accelerated path.
            for (nuint block = 0; block < tailCount; block++, i += Vector128<float>.Count)
            {
                nuint offset = (uint)i;
                Vector128<float> sum = Vector128.LoadUnsafe(ref sumBase, offset) +
                    (Vector128.LoadUnsafe(ref enterBase, offset) - Vector128.LoadUnsafe(ref leaveBase, offset));

                sum.StoreUnsafe(ref sumBase, offset);
                (sum * vScale128).StoreUnsafe(ref dstBase, offset);
            }
        }
    }

    /// <summary>
    /// Fused single-pass SIMD update when only one side of the vertical window crosses the image border under <see cref="BorderWrappingMode.None"/>.
    /// </summary>
    /// <typeparam name="TOperator">The delta operator (<see cref="AddDeltaOperator"/> or <see cref="SubtractDeltaOperator"/>).</typeparam>
    /// <param name="runningSum">The running sum row updated in place.</param>
    /// <param name="deltaRow">The entering or leaving row.</param>
    /// <param name="invHeight">The reciprocal of the vertical window height.</param>
    /// <param name="target">The destination scaled row.</param>
    private static void StepVerticalSingle<TOperator>(
        Span<Vector4> runningSum,
        ReadOnlySpan<Vector4> deltaRow,
        float invHeight,
        Span<Vector4> target)
        where TOperator : struct, IDeltaOperator
    {
        // Lane layout: contiguous interleaved [R, G, B, A] floats. floatCount = width * 4 terminates exactly at Vector128.
        Span<float> sumFloats = MemoryMarshal.Cast<Vector4, float>(runningSum);
        int floatCount = sumFloats.Length;
        ref float sumBase = ref MemoryMarshal.GetReference(sumFloats);
        ref float deltaBase = ref Unsafe.As<Vector4, float>(ref MemoryMarshal.GetReference(deltaRow));
        ref float dstBase = ref Unsafe.As<Vector4, float>(ref MemoryMarshal.GetReference(target));
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            nuint count = sumFloats.Vector512Count();
            if (count > 0)
            {
                Vector512<float> vScale = Vector512.Create(invHeight);

                for (nuint block = 0; block < count; block++, i += Vector512<float>.Count)
                {
                    nuint offset = (uint)i;
                    Vector512<float> sum = TOperator.Invoke(Vector512.LoadUnsafe(ref sumBase, offset), Vector512.LoadUnsafe(ref deltaBase, offset));
                    sum.StoreUnsafe(ref sumBase, offset);
                    (sum * vScale).StoreUnsafe(ref dstBase, offset);
                }
            }
        }

        if (Vector256.IsHardwareAccelerated)
        {
            nuint count = (floatCount - i).Vector256Count<float>();
            if (count > 0)
            {
                Vector256<float> vScale = Vector256.Create(invHeight);

                for (nuint block = 0; block < count; block++, i += Vector256<float>.Count)
                {
                    nuint offset = (uint)i;
                    Vector256<float> sum = TOperator.Invoke(Vector256.LoadUnsafe(ref sumBase, offset), Vector256.LoadUnsafe(ref deltaBase, offset));
                    sum.StoreUnsafe(ref sumBase, offset);
                    (sum * vScale).StoreUnsafe(ref dstBase, offset);
                }
            }
        }

        nuint tailCount = (floatCount - i).Vector128Count<float>();
        if (tailCount > 0)
        {
            Vector128<float> vScale128 = Vector128.Create(invHeight);

            for (nuint block = 0; block < tailCount; block++, i += Vector128<float>.Count)
            {
                nuint offset = (uint)i;
                Vector128<float> sum = TOperator.Invoke(Vector128.LoadUnsafe(ref sumBase, offset), Vector128.LoadUnsafe(ref deltaBase, offset));
                sum.StoreUnsafe(ref sumBase, offset);
                (sum * vScale128).StoreUnsafe(ref dstBase, offset);
            }
        }
    }

    /// <summary>
    /// Adds an entering row into the vertical running sum.
    /// </summary>
    private readonly struct AddDeltaOperator : IDeltaOperator
    {
        /// <inheritdoc/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Invoke(Vector128<float> sum, Vector128<float> delta) => sum + delta;

        /// <inheritdoc/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Invoke(Vector256<float> sum, Vector256<float> delta) => sum + delta;

        /// <inheritdoc/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Invoke(Vector512<float> sum, Vector512<float> delta) => sum + delta;
    }

    /// <summary>
    /// Subtracts a leaving row from the vertical running sum.
    /// </summary>
    private readonly struct SubtractDeltaOperator : IDeltaOperator
    {
        /// <inheritdoc/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Invoke(Vector128<float> sum, Vector128<float> delta) => sum - delta;

        /// <inheritdoc/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Invoke(Vector256<float> sum, Vector256<float> delta) => sum - delta;

        /// <inheritdoc/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Invoke(Vector512<float> sum, Vector512<float> delta) => sum - delta;
    }
}
