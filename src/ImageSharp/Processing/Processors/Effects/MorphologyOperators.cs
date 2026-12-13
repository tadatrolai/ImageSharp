// Copyright (c) Six Labors.
// Licensed under the Six Labors Split License.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SixLabors.ImageSharp.Memory;
using SixLabors.ImageSharp.Processing.Processors.Convolution;

namespace SixLabors.ImageSharp.Processing.Processors.Effects;

// Shared non-generic SIMD morphology operators over contiguous Vector4 rows where each pixel stores 4 floats [R, G, B, A].
//
// Algorithm:
// - Separable rectangular erosion (channel-wise min) and dilation (channel-wise max) decompose into a horizontal
//   1D pass followed by a vertical 1D pass because min and max are associative and commutative.
// - Each 1D pass uses the van Herk / Gil-Werman algorithm in O(1) operations per pixel regardless of radius:
//   partition the 1D sequence into blocks of size W = 2 * radius + 1, build running forward prefixes from each
//   block start and running backward suffixes from each block end. Because min and max are idempotent, at block
//   boundaries backward[lo] == forward[hi] == block extremum, so EVERY interior window [lo .. lo + W - 1] evaluates
//   as extremum(backward[lo], forward[lo + W - 1]) in ONE contiguous SIMD span pass across the entire interior.
//
// Data layout and SIMD strategy:
// - One pixel is 4 contiguous floats [R, G, B, A]. Vector512<float> holds 4 pixels (16 floats), Vector256<float>
//   holds 2 pixels (8 floats), and Vector128<float> holds 1 pixel (4 floats).
// - Because Vector128<float> emulates 1 pixel on non-accelerated targets, no separate scalar loop is required.
// - Span kernels unroll 4 vectors per step (16 pixels on AVX-512, 8 pixels on AVX2) with disjoint AVX-512 vs AVX2
//   dispatch so AVX-512 builds never emit an unreachable 4x-unrolled 256-bit loop.
// - All loads and stores are unaligned (LoadUnsafe / StoreUnsafe) because block-straddling slices shift by arbitrary
//   pixel offsets. Every SIMD width computes exact component-wise Min/Max on finite values.
// - Vertical strips process 64 columns at a time (at least 64 bytes per row even for 1-byte pixel formats, preventing
//   false sharing across threads) and stream two adjacent blocks (2 * min(W, height) * cols) at a time so working
//   memory stays L1/L2 cache-resident for typical radii.
//
// Border handling:
// - For a symmetric centered window [-r .. +r] with idempotent min/max, Mirror and Bounce visit the exact same set
//   of unique indices as Repeat for all extents and radii (every reflected index lands inside [max(0, x-r)..min(n-1, x+r)]).
//   Normalizing Mirror and Bounce to Repeat removes all reflection padding and modulo overhead.
// - Only Wrap requires padded aprons, and only when 2 * radius + 1 < extent (otherwise Wrap is full-coverage),
//   strictly bounding padded scratch to W < extent.
// - Whenever every window along an axis covers all [0 .. extent - 1] samples (Wrap with 2*r + 1 >= extent;
//   Repeat/None with r >= extent - 1), the entire axis collapses to one SIMD reduction (plus zero-border for None).
// - Unknown BorderWrappingMode enum values fall back to None, matching ConvolutionBorder.

/// <summary>
/// Shared non-generic SIMD operators for separable morphological erosion and dilation over <see cref="Vector4"/> rows.
/// </summary>
internal static class MorphologyOperators
{
    /// <summary>
    /// Column strip width for the vertical pass. 64 pixels guarantees at least 64 bytes per strip row even for
    /// 1-byte pixel formats (preventing cross-thread false sharing) and equals 4 unrolled AVX-512 steps (256 floats)
    /// or 8 unrolled AVX2 steps with zero remainder.
    /// </summary>
    public const int VerticalStripWidth = 64;

    /// <summary>
    /// Defines SIMD forms of the morphological extremum (<c>Min</c> for erosion, <c>Max</c> for dilation)
    /// so every horizontal and vertical kernel compiles without per-pixel or per-row mode branches.
    /// </summary>
    private interface IExtremumOperator
    {
        /// <summary>
        /// Computes the channel-wise extremum of two single-pixel 128-bit vectors.
        /// </summary>
        /// <param name="a">The first pixel vector.</param>
        /// <param name="b">The second pixel vector.</param>
        /// <returns>The channel-wise extremum.</returns>
        public static abstract Vector128<float> Invoke(Vector128<float> a, Vector128<float> b);

        /// <summary>
        /// Computes the channel-wise extremum of two pairs of pixels packed in 256-bit vectors.
        /// </summary>
        /// <param name="a">The first two pixels.</param>
        /// <param name="b">The second two pixels.</param>
        /// <returns>The channel-wise extremum.</returns>
        public static abstract Vector256<float> Invoke(Vector256<float> a, Vector256<float> b);

        /// <summary>
        /// Computes the channel-wise extremum of two groups of four pixels packed in 512-bit vectors.
        /// </summary>
        /// <param name="a">The first four pixels.</param>
        /// <param name="b">The second four pixels.</param>
        /// <returns>The channel-wise extremum.</returns>
        public static abstract Vector512<float> Invoke(Vector512<float> a, Vector512<float> b);
    }

    /// <summary>
    /// Callback invoked by the streaming vertical pass for each completed output strip row.
    /// </summary>
    public interface IVerticalRowWriter
    {
        /// <summary>
        /// Packs and writes one completed vertical strip row at zero-based row index <paramref name="y"/>.
        /// </summary>
        /// <param name="y">The zero-based output row index within the interest rectangle.</param>
        /// <param name="row">The completed associated <see cref="Vector4"/> strip row (mutable for destructive packing).</param>
        public void WriteRow(int y, Span<Vector4> row);
    }

    /// <summary>
    /// Normalizes a <see cref="BorderWrappingMode"/> for symmetric idempotent min/max filtering:
    /// <see cref="BorderWrappingMode.Mirror"/> and <see cref="BorderWrappingMode.Bounce"/> map to
    /// <see cref="BorderWrappingMode.Repeat"/>; unknown values fall back to <see cref="BorderWrappingMode.None"/>
    /// to match <see cref="ConvolutionBorder"/>.
    /// </summary>
    /// <param name="mode">The requested border wrapping mode.</param>
    /// <returns><see cref="BorderWrappingMode.Repeat"/>, <see cref="BorderWrappingMode.Wrap"/>, or <see cref="BorderWrappingMode.None"/>.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static BorderWrappingMode NormalizeBorderMode(BorderWrappingMode mode)
        => mode switch
        {
            BorderWrappingMode.Repeat or BorderWrappingMode.Mirror or BorderWrappingMode.Bounce => BorderWrappingMode.Repeat,
            BorderWrappingMode.Wrap => BorderWrappingMode.Wrap,
            _ => BorderWrappingMode.None
        };

    /// <summary>
    /// Returns whether every window of positive <paramref name="radius"/> along an axis of length <paramref name="extent"/>
    /// covers every sample in <c>[0 .. extent - 1]</c>, collapsing all outputs along that axis to one reduction.
    /// </summary>
    /// <param name="normalizedMode">The normalized border mode from <see cref="NormalizeBorderMode"/>.</param>
    /// <param name="extent">The positive axis length.</param>
    /// <param name="radius">The positive window radius.</param>
    /// <returns><see langword="true"/> when every window covers the entire axis.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsFullCoverage(BorderWrappingMode normalizedMode, int extent, int radius)
        => normalizedMode == BorderWrappingMode.Wrap ?
            (2L * radius) + 1L >= extent :
            radius >= extent - 1;

    /// <summary>
    /// Computes the horizontal input span length required for <paramref name="width"/> pixels.
    /// Only non-full-coverage <see cref="BorderWrappingMode.Wrap"/> pads by <paramref name="radius"/> on each side
    /// (strictly below <c>2 * width</c>); all other cases use <paramref name="width"/> with no apron.
    /// </summary>
    /// <param name="width">The logical row width.</param>
    /// <param name="radius">The positive horizontal radius.</param>
    /// <param name="normalizedMode">The normalized horizontal border mode.</param>
    /// <returns>The active input span length.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int GetHorizontalWorkLength(int width, int radius, BorderWrappingMode normalizedMode)
    {
        if (normalizedMode == BorderWrappingMode.Wrap &&
            !IsFullCoverage(normalizedMode, width, radius))
        {
            return width + (2 * radius);
        }

        return width;
    }

    /// <summary>
    /// Computes the total horizontal scratch length (input plus optional forward/backward spans) needed for
    /// <paramref name="width"/> pixels.
    /// </summary>
    /// <param name="width">The logical row width.</param>
    /// <param name="radius">The positive horizontal radius.</param>
    /// <param name="normalizedMode">The normalized horizontal border mode.</param>
    /// <returns>The required <see cref="Vector4"/> scratch length.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int GetHorizontalScratchLength(int width, int radius, BorderWrappingMode normalizedMode)
        => IsFullCoverage(normalizedMode, width, radius) ?
            width :
            GetHorizontalWorkLength(width, radius, normalizedMode) * 3;

    /// <summary>
    /// Computes the number of <see cref="Vector4"/> scratch elements required to stream one vertical strip of
    /// <paramref name="cols"/> columns across <paramref name="height"/> rows.
    /// </summary>
    /// <param name="cols">The strip column count.</param>
    /// <param name="height">The logical row count.</param>
    /// <param name="radiusY">The positive vertical radius.</param>
    /// <param name="normalizedModeY">The normalized vertical border mode.</param>
    /// <returns>The required <see cref="Vector4"/> scratch length.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int GetVerticalStripScratchLength(int cols, int height, int radiusY, BorderWrappingMode normalizedModeY)
    {
        if (IsFullCoverage(normalizedModeY, height, radiusY))
        {
            return cols;
        }

        long windowLong = (2L * radiusY) + 1L;
        int blockHeight = windowLong >= height ? height : (int)windowLong;

        // Two block buffers (forward + backward, each blockHeight * cols) plus one mutable output row of length cols.
        return (blockHeight * cols * 2) + cols;
    }

    /// <summary>
    /// Reduces one full-coverage horizontal row to a single <see cref="Vector4"/> extremum, incorporating transparent
    /// black when <paramref name="normalizedMode"/> is <see cref="BorderWrappingMode.None"/>.
    /// </summary>
    /// <param name="input">The row of <see cref="Vector4"/> pixels.</param>
    /// <param name="mode">The morphological operation.</param>
    /// <param name="normalizedMode">The normalized horizontal border mode.</param>
    /// <returns>The uniform row extremum.</returns>
    public static Vector4 ReduceFullCoverageRow(ReadOnlySpan<Vector4> input, MorphologyMode mode, BorderWrappingMode normalizedMode)
    {
        Vector128<float> extremum = mode == MorphologyMode.Dilate ?
            ReduceRow<DilateOperator>(input) :
            ReduceRow<ErodeOperator>(input);

        if (normalizedMode == BorderWrappingMode.None)
        {
            extremum = mode == MorphologyMode.Dilate ?
                Vector128.Max(extremum, Vector128<float>.Zero) :
                Vector128.Min(extremum, Vector128<float>.Zero);
        }

        return extremum.AsVector4();
    }

    /// <summary>
    /// Applies O(1)-per-pixel horizontal erosion or dilation to one non-full-coverage <see cref="Vector4"/> row.
    /// <paramref name="destination"/> may safely alias <paramref name="input"/> because all reads from
    /// <paramref name="input"/> finish during prefix/suffix construction before any write to <paramref name="destination"/>.
    /// </summary>
    /// <param name="input">
    /// The input row. For <see cref="BorderWrappingMode.Repeat"/> and <see cref="BorderWrappingMode.None"/>,
    /// contains <paramref name="width"/> pixels starting at index 0. For <see cref="BorderWrappingMode.Wrap"/>,
    /// contains <c>width + 2 * radius</c> pixels with aprons already filled by <see cref="ConvolutionBorder.FillHorizontalPadding"/>.
    /// </param>
    /// <param name="forward">Scratch buffer for block-aligned forward prefixes of the active input range.</param>
    /// <param name="backward">Scratch buffer for block-aligned backward suffixes of the active input range.</param>
    /// <param name="destination">The output row receiving <paramref name="width"/> filtered pixels.</param>
    /// <param name="width">The logical row width.</param>
    /// <param name="radius">The positive horizontal radius.</param>
    /// <param name="mode">The morphological operation.</param>
    /// <param name="normalizedMode">The normalized horizontal border mode.</param>
    /// <param name="lastBlockStart">Precomputed <c>((width - 1) / (2 * radius + 1)) * (2 * radius + 1)</c> when <c>2 * radius + 1 &lt; width</c>.</param>
    public static void FilterHorizontalRow(
        ReadOnlySpan<Vector4> input,
        Span<Vector4> forward,
        Span<Vector4> backward,
        Span<Vector4> destination,
        int width,
        int radius,
        MorphologyMode mode,
        BorderWrappingMode normalizedMode,
        int lastBlockStart)
    {
        if (mode == MorphologyMode.Dilate)
        {
            FilterHorizontalRowCore<DilateOperator>(input, forward, backward, destination, width, radius, normalizedMode, lastBlockStart);
        }
        else
        {
            FilterHorizontalRowCore<ErodeOperator>(input, forward, backward, destination, width, radius, normalizedMode, lastBlockStart);
        }
    }

    /// <summary>
    /// Reduces a vertical strip across all <paramref name="height"/> rows into <paramref name="extremum"/>
    /// for full-coverage vertical windows, incorporating zero when <paramref name="normalizedModeY"/> is
    /// <see cref="BorderWrappingMode.None"/>.
    /// </summary>
    /// <param name="work">The horizontally filtered float32 plane.</param>
    /// <param name="colOffset">The strip column offset inside <paramref name="work"/>.</param>
    /// <param name="cols">The strip column count.</param>
    /// <param name="height">The row count.</param>
    /// <param name="extremum">Receives the per-column vertical extremum across all rows.</param>
    /// <param name="mode">The morphological operation.</param>
    /// <param name="normalizedModeY">The normalized vertical border mode.</param>
    public static void ReduceVerticalStrip(
        Buffer2D<Vector4> work,
        int colOffset,
        int cols,
        int height,
        Span<Vector4> extremum,
        MorphologyMode mode,
        BorderWrappingMode normalizedModeY)
    {
        if (mode == MorphologyMode.Dilate)
        {
            ReduceVerticalStripCore<DilateOperator>(work, colOffset, cols, height, extremum, normalizedModeY);
        }
        else
        {
            ReduceVerticalStripCore<ErodeOperator>(work, colOffset, cols, height, extremum, normalizedModeY);
        }
    }

    /// <summary>
    /// Streams the vertical van Herk pass over one column strip using only two active blocks (<c>2 * min(W, height) * cols</c>)
    /// of scratch memory, invoking <paramref name="writer"/> for each completed output row in top-to-bottom order.
    /// </summary>
    /// <typeparam name="TWriter">The struct callback that packs each completed row into the destination pixel buffer.</typeparam>
    /// <param name="work">The horizontally filtered float32 plane.</param>
    /// <param name="scratch">Caller-owned scratch buffer of length at least <see cref="GetVerticalStripScratchLength"/>.</param>
    /// <param name="colOffset">The strip column offset inside <paramref name="work"/>.</param>
    /// <param name="cols">The strip column count.</param>
    /// <param name="height">The logical row count.</param>
    /// <param name="radiusY">The positive vertical radius.</param>
    /// <param name="mode">The morphological operation.</param>
    /// <param name="normalizedModeY">The normalized vertical border mode.</param>
    /// <param name="writer">The row writer receiving completed output rows.</param>
    public static void FilterVerticalStrip<TWriter>(
        Buffer2D<Vector4> work,
        Span<Vector4> scratch,
        int colOffset,
        int cols,
        int height,
        int radiusY,
        MorphologyMode mode,
        BorderWrappingMode normalizedModeY,
        TWriter writer)
        where TWriter : struct, IVerticalRowWriter
    {
        if (mode == MorphologyMode.Dilate)
        {
            FilterVerticalStripCore<DilateOperator, TWriter>(work, scratch, colOffset, cols, height, radiusY, normalizedModeY, writer);
        }
        else
        {
            FilterVerticalStripCore<ErodeOperator, TWriter>(work, scratch, colOffset, cols, height, radiusY, normalizedModeY, writer);
        }
    }

    /// <summary>
    /// Executes the horizontal van Herk / Gil-Werman pass specialized on <typeparamref name="TOperator"/>.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="input">The input row buffer.</param>
    /// <param name="forward">Scratch buffer for block forward prefixes.</param>
    /// <param name="backward">Scratch buffer for block backward suffixes.</param>
    /// <param name="destination">The destination row.</param>
    /// <param name="width">The logical row width.</param>
    /// <param name="radius">The positive horizontal radius.</param>
    /// <param name="normalizedMode">The normalized horizontal border mode.</param>
    /// <param name="lastBlockStart">Precomputed start index of the final van Herk block.</param>
    private static void FilterHorizontalRowCore<TOperator>(
        ReadOnlySpan<Vector4> input,
        Span<Vector4> forward,
        Span<Vector4> backward,
        Span<Vector4> destination,
        int width,
        int radius,
        BorderWrappingMode normalizedMode,
        int lastBlockStart)
        where TOperator : struct, IExtremumOperator
    {
        long windowLong = (2L * radius) + 1L;
        if (normalizedMode == BorderWrappingMode.Wrap)
        {
            // Non-full-coverage Wrap strictly guarantees window < width. Input has length width + 2 * radius,
            // so every output pixel x reads [x .. x + window - 1]. Because min/max are idempotent, at block
            // boundaries backward[lo] == forward[hi], so one single SIMD ApplySpan covers all width pixels.
            int paddedLength = width + (2 * radius);
            int window = (int)windowLong;

            BuildPrefixSuffix<TOperator>(input[..paddedLength], forward[..paddedLength], backward[..paddedLength], window);
            ApplySpan<TOperator>(backward[..width], forward.Slice(window - 1, width), destination[..width]);
            return;
        }

        // Repeat/None with width / 2 <= radius < width - 1: window >= width, so one full-row prefix/suffix sweep suffices.
        if (windowLong >= width)
        {
            FilterLargeRadiusRow<TOperator>(input[..width], forward[..width], backward[..width], destination[..width], radius, normalizedMode);
            return;
        }

        int win = (int)windowLong;
        BuildPrefixSuffix<TOperator>(input[..width], forward[..width], backward[..width], win);

        // Peel the left border [0 .. radius - 1] where lo = x - radius < 0; clamping lo to 0 leaves [0 .. x + radius],
        // which starts at block 0 and is already accumulated in forward[x + radius].
        forward.Slice(radius, radius).CopyTo(destination[..radius]);
        if (normalizedMode == BorderWrappingMode.None)
        {
            ApplyZeroBorder<TOperator>(destination[..radius]);
        }

        // Interior [radius .. width - radius - 1]: every window [x - radius .. x + radius] lies inside [0 .. width - 1].
        // Because min/max are idempotent, extremum(backward[lo], forward[lo + win - 1]) is exact even on block boundaries,
        // so one contiguous SIMD pass covers the entire interior without chunking or modulo.
        int interiorCount = width - (2 * radius);
        ApplySpan<TOperator>(backward[..interiorCount], forward.Slice(win - 1, interiorCount), destination.Slice(radius, interiorCount));

        // Peel the right border [width - radius .. width - 1] where hi = x + radius >= width.
        // Clamping hi to width - 1 turns the window into [lo .. width - 1].
        // Clamp straddleEnd into [rightStart, width] so width % win == 0 never overwrites interior pixel rightStart - 1.
        int rightStart = width - radius;
        int straddleEnd = Math.Clamp(lastBlockStart + radius, rightStart, width);

        // Straddling right-border positions (lo < lastBlockStart) combine backward[lo] with forward[width - 1].
        if (straddleEnd > rightStart)
        {
            int straddleCount = straddleEnd - rightStart;
            ApplyScalarBroadcast<TOperator>(
                backward.Slice(rightStart - radius, straddleCount),
                forward[width - 1],
                destination.Slice(rightStart, straddleCount));
        }

        // Remaining right-border positions (lo >= lastBlockStart) lie completely inside the final block's suffix.
        if (straddleEnd < width)
        {
            int suffixCount = width - straddleEnd;
            backward.Slice(straddleEnd - radius, suffixCount).CopyTo(destination.Slice(straddleEnd, suffixCount));
        }

        // BorderWrappingMode.None treats out-of-bounds pixels as transparent black (Vector4.Zero).
        if (normalizedMode == BorderWrappingMode.None)
        {
            ApplyZeroBorder<TOperator>(destination.Slice(rightStart, radius));
        }
    }

    /// <summary>
    /// Streams the vertical van Herk pass for one strip using two block buffers (<c>forward</c> and <c>backward</c>).
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <typeparam name="TWriter">The row writer callback.</typeparam>
    /// <param name="work">The horizontally filtered float32 plane.</param>
    /// <param name="scratch">The scratch buffer sized by <see cref="GetVerticalStripScratchLength"/>.</param>
    /// <param name="colOffset">The strip column offset inside <paramref name="work"/>.</param>
    /// <param name="cols">The strip column count.</param>
    /// <param name="height">The logical row count.</param>
    /// <param name="radiusY">The positive vertical radius.</param>
    /// <param name="normalizedModeY">The normalized vertical border mode.</param>
    /// <param name="writer">The row writer receiving completed output rows.</param>
    private static void FilterVerticalStripCore<TOperator, TWriter>(
        Buffer2D<Vector4> work,
        Span<Vector4> scratch,
        int colOffset,
        int cols,
        int height,
        int radiusY,
        BorderWrappingMode normalizedModeY,
        TWriter writer)
        where TOperator : struct, IExtremumOperator
        where TWriter : struct, IVerticalRowWriter
    {
        // Partition caller-owned scratch into two rolling block buffers (forward and backward) plus one output row.
        // Keeping only two blocks alive bounds per-thread working memory to O(min(W, height) * cols) instead of O(height * cols).
        long windowLong = (2L * radiusY) + 1L;
        int blockHeight = windowLong >= height ? height : (int)windowLong;
        int blockCells = blockHeight * cols;

        Span<Vector4> forward = scratch[..blockCells];
        Span<Vector4> backward = scratch.Slice(blockCells, blockCells);
        Span<Vector4> outRow = scratch.Slice(blockCells * 2, cols);

        if (normalizedModeY == BorderWrappingMode.Wrap)
        {
            // Non-full-coverage Wrap strictly guarantees window < height, so blockHeight == window always holds.
            // Stream over N = height + 2 * radiusY virtual rows with block size W = 2 * radiusY + 1;
            // output row y reads virtual window [y .. y + W - 1], which is always in bounds without border clamping.
            int window = (int)windowLong;
            int totalVirtual = height + (2 * radiusY);

            // Seed block 0 ([0 .. W - 1]) so both its full-block answer (forward[W - 1]) and suffixes (backward) are ready.
            BuildVerticalBlockForwardWrapped<TOperator>(work, forward, colOffset, cols, height, radiusY, 0, window);
            BuildVerticalBlockBackwardWrapped<TOperator>(work, backward, colOffset, cols, height, radiusY, 0, window);

            // Row y = 0 spans block 0; forward[W - 1] is never read again, so pass it directly for destructive packing.
            writer.WriteRow(0, forward.Slice((window - 1) * cols, cols));

            for (int blockStart = window; blockStart < totalVirtual; blockStart += window)
            {
                // Build forward prefixes for the incoming block while backward still holds the previous block's suffixes.
                int blockLen = Math.Min(window, totalVirtual - blockStart);
                BuildVerticalBlockForwardWrapped<TOperator>(work, forward, colOffset, cols, height, radiusY, blockStart, blockLen);

                // Emit every output row y whose right edge hi = y + window - 1 lands inside this block.
                // Rows before blockStart straddle the boundary (backward[loLocal] combined with forward[hiLocal]);
                // row y == blockStart spans this complete block (forward[window - 1], single-use so no copy needed).
                int firstY = blockStart - window + 1;
                int lastY = Math.Min(blockStart + blockLen - window, height - 1);

                for (int y = firstY; y <= lastY; y++)
                {
                    if (y == blockStart)
                    {
                        writer.WriteRow(y, forward.Slice((window - 1) * cols, cols));
                        continue;
                    }

                    int loLocal = y - (blockStart - window);
                    int hiLocal = y + window - 1 - blockStart;
                    ApplySpan<TOperator>(backward.Slice(loLocal * cols, cols), forward.Slice(hiLocal * cols, cols), outRow);
                    writer.WriteRow(y, outRow);
                }

                // Overwrite backward with the current block's suffixes only if another block follows.
                if (blockStart + window < totalVirtual)
                {
                    BuildVerticalBlockBackwardWrapped<TOperator>(work, backward, colOffset, cols, height, radiusY, blockStart, blockLen);
                }
            }

            return;
        }

        bool isNone = normalizedModeY == BorderWrappingMode.None;

        // Large-radius Repeat/None (height / 2 <= radiusY < height - 1): every row's window touches row 0 or row height - 1,
        // so one full-height forward and backward sweep answers every row in O(1).
        if (windowLong >= height)
        {
            BuildVerticalBlockForward<TOperator>(work, forward, colOffset, cols, 0, height);
            BuildVerticalBlockBackward<TOperator>(work, backward, colOffset, cols, 0, height);

            for (int y = 0; y < height; y++)
            {
                int lo = y - radiusY;
                bool hiOutOfBounds = y >= height - radiusY;
                bool outOfBounds = lo < 0 || hiOutOfBounds;
                int hiClamped = hiOutOfBounds ? height - 1 : y + radiusY;

                ReadOnlySpan<Vector4> chosen = lo <= 0 ?
                    forward.Slice(hiClamped * cols, cols) :
                    backward.Slice(lo * cols, cols);

                chosen.CopyTo(outRow);

                // Transparent black enters the extremum only when the window extends past the image edge.
                if (isNone && outOfBounds)
                {
                    ApplyZeroBorder<TOperator>(outRow);
                }

                writer.WriteRow(y, outRow);
            }

            return;
        }

        // Standard Repeat/None streaming pass (window < height): hold at most two blocks of height W = 2 * radiusY + 1.
        int win = (int)windowLong;
        BuildVerticalBlockForward<TOperator>(work, forward, colOffset, cols, 0, win);
        BuildVerticalBlockBackward<TOperator>(work, backward, colOffset, cols, 0, win);

        // Peel top border [0 .. radiusY - 1]: clamping lo < 0 to 0 yields [0 .. y + radiusY], stored in forward[y + radiusY].
        // Each forward[y + radiusY] (indices radiusY .. win - 2) is consumed once here and never read again.
        for (int y = 0; y < radiusY; y++)
        {
            Span<Vector4> topRow = forward.Slice((y + radiusY) * cols, cols);
            if (isNone)
            {
                ApplyZeroBorder<TOperator>(topRow);
            }

            writer.WriteRow(y, topRow);
        }

        // First interior row y = radiusY covers full block 0 ([0 .. win - 1]); forward[win - 1] is never read again.
        writer.WriteRow(radiusY, forward.Slice((win - 1) * cols, cols));

        for (int blockStart = win; blockStart < height; blockStart += win)
        {
            // Build forward prefixes for this block while backward still holds the previous block's suffixes.
            int blockLen = Math.Min(win, height - blockStart);
            int blockEnd = blockStart + blockLen;
            bool isFinalBlock = blockEnd == height;
            BuildVerticalBlockForward<TOperator>(work, forward, colOffset, cols, blockStart, blockLen);

            // Emit every interior row y whose bottom edge hi = y + radiusY lands in [blockStart .. blockEnd - 1].
            // Because win = 2 * radiusY + 1, hiLocal = hi - blockStart maps to loLocal = hiLocal + 1 in the previous block.
            for (int hiLocal = 0; hiLocal < blockLen; hiLocal++)
            {
                int y = blockStart + hiLocal - radiusY;
                if (hiLocal == win - 1)
                {
                    // Full block boundary: lo == blockStart and hi == blockStart + win - 1.
                    // Even on the final block (height % win == 0), bottomStart = blockStart + radiusY + 1 > blockStart + radiusY,
                    // so no straddling bottom row exists and forward[win - 1] is never read again.
                    writer.WriteRow(y, forward.Slice((win - 1) * cols, cols));
                    continue;
                }

                int loLocal = hiLocal + 1;
                ApplySpan<TOperator>(backward.Slice(loLocal * cols, cols), forward.Slice(hiLocal * cols, cols), outRow);
                writer.WriteRow(y, outRow);
            }

            if (!isFinalBlock)
            {
                // More blocks remain: replace backward with the current block's suffixes before advancing.
                BuildVerticalBlockBackward<TOperator>(work, backward, colOffset, cols, blockStart, blockLen);
                continue;
            }

            // Final block reached: peel bottom border [height - radiusY .. height - 1] where hi >= height clamps to height - 1.
            // Clamp straddleEnd into [bottomStart, height] so height % win == 0 never re-emits interior row bottomStart - 1.
            int bottomStart = height - radiusY;
            int prevBlockStart = blockStart - win;
            int straddleEnd = Math.Clamp(blockStart + radiusY, bottomStart, height);

            // Emit straddling bottom rows (lo < blockStart) first while the previous block's suffixes are still in backward.
            if (straddleEnd > bottomStart)
            {
                ReadOnlySpan<Vector4> finalForward = forward.Slice((blockLen - 1) * cols, cols);

                for (int y = bottomStart; y < straddleEnd; y++)
                {
                    int loLocal = y - radiusY - prevBlockStart;
                    ApplySpan<TOperator>(backward.Slice(loLocal * cols, cols), finalForward, outRow);
                    if (isNone)
                    {
                        ApplyZeroBorder<TOperator>(outRow);
                    }

                    writer.WriteRow(y, outRow);
                }
            }

            // Build backward suffixes for the final block to emit remaining bottom rows whose lo >= blockStart.
            // Each suffix row is consumed once and never read again, so pack in place without copying to outRow.
            if (straddleEnd < height)
            {
                BuildVerticalBlockBackward<TOperator>(work, backward, colOffset, cols, blockStart, blockLen);

                for (int y = straddleEnd; y < height; y++)
                {
                    int loLocal = y - radiusY - blockStart;
                    Span<Vector4> suffixRow = backward.Slice(loLocal * cols, cols);
                    if (isNone)
                    {
                        ApplyZeroBorder<TOperator>(suffixRow);
                    }

                    writer.WriteRow(y, suffixRow);
                }
            }
        }
    }

    /// <summary>
    /// Computes the channel-wise extremum of two contiguous <see cref="Vector4"/> spans using 4-vector unrolled
    /// <see cref="Vector512{T}"/> or <see cref="Vector256{T}"/> loops with <see cref="Vector128{T}"/> remainder handling.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="a">The first input span.</param>
    /// <param name="b">The second input span; must be at least as long as <paramref name="a"/>.</param>
    /// <param name="destination">The output span; must be at least as long as <paramref name="a"/>.</param>
    private static void ApplySpan<TOperator>(ReadOnlySpan<Vector4> a, ReadOnlySpan<Vector4> b, Span<Vector4> destination)
        where TOperator : struct, IExtremumOperator
    {
        // View Span<Vector4> as floats: 4 floats per pixel means floatCount is always a multiple of Vector128<float>.Count.
        ReadOnlySpan<float> aFloats = MemoryMarshal.Cast<Vector4, float>(a);
        int floatCount = aFloats.Length;
        ref float aRef = ref MemoryMarshal.GetReference(aFloats);
        ref float bRef = ref Unsafe.As<Vector4, float>(ref MemoryMarshal.GetReference(b));
        ref float dstRef = ref Unsafe.As<Vector4, float>(ref MemoryMarshal.GetReference(destination));
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            nuint count = aFloats.Vector512Count();
            nuint unrolled = count >> 2;

            // 4-vector unrolled tier: 16 contiguous [R, G, B, A] pixels (64 floats = 4 cache lines) per step.
            for (nuint block = 0; block < unrolled; block++, i += 64)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector512.LoadUnsafe(ref aRef, offset), Vector512.LoadUnsafe(ref bRef, offset)).StoreUnsafe(ref dstRef, offset);
                TOperator.Invoke(Vector512.LoadUnsafe(ref aRef, offset + 16), Vector512.LoadUnsafe(ref bRef, offset + 16)).StoreUnsafe(ref dstRef, offset + 16);
                TOperator.Invoke(Vector512.LoadUnsafe(ref aRef, offset + 32), Vector512.LoadUnsafe(ref bRef, offset + 32)).StoreUnsafe(ref dstRef, offset + 32);
                TOperator.Invoke(Vector512.LoadUnsafe(ref aRef, offset + 48), Vector512.LoadUnsafe(ref bRef, offset + 48)).StoreUnsafe(ref dstRef, offset + 48);
            }

            // Single 512-bit remainder: 4 pixels (16 floats) per step.
            nuint rem = count & 3;
            for (nuint block = 0; block < rem; block++, i += Vector512<float>.Count)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector512.LoadUnsafe(ref aRef, offset), Vector512.LoadUnsafe(ref bRef, offset)).StoreUnsafe(ref dstRef, offset);
            }

            // At most 3 pixels (12 floats) remain after 512-bit steps: one 256-bit op handles 2 pixels cleanly.
            if ((floatCount - i).Vector256Count<float>() > 0)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector256.LoadUnsafe(ref aRef, offset), Vector256.LoadUnsafe(ref bRef, offset)).StoreUnsafe(ref dstRef, offset);
                i += Vector256<float>.Count;
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            nuint count = aFloats.Vector256Count();
            nuint unrolled = count >> 2;

            // 4-vector unrolled tier: 8 contiguous pixels (32 floats) per step.
            for (nuint block = 0; block < unrolled; block++, i += 32)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector256.LoadUnsafe(ref aRef, offset), Vector256.LoadUnsafe(ref bRef, offset)).StoreUnsafe(ref dstRef, offset);
                TOperator.Invoke(Vector256.LoadUnsafe(ref aRef, offset + 8), Vector256.LoadUnsafe(ref bRef, offset + 8)).StoreUnsafe(ref dstRef, offset + 8);
                TOperator.Invoke(Vector256.LoadUnsafe(ref aRef, offset + 16), Vector256.LoadUnsafe(ref bRef, offset + 16)).StoreUnsafe(ref dstRef, offset + 16);
                TOperator.Invoke(Vector256.LoadUnsafe(ref aRef, offset + 24), Vector256.LoadUnsafe(ref bRef, offset + 24)).StoreUnsafe(ref dstRef, offset + 24);
            }

            // Single 256-bit remainder: 2 pixels (8 floats) per step.
            nuint rem = count & 3;
            for (nuint block = 0; block < rem; block++, i += Vector256<float>.Count)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector256.LoadUnsafe(ref aRef, offset), Vector256.LoadUnsafe(ref bRef, offset)).StoreUnsafe(ref dstRef, offset);
            }
        }

        // 1 pixel (4 floats) per 128-bit step; Vector128 handles 1-pixel tails and non-SIMD targets cleanly.
        nuint tailCount = (floatCount - i).Vector128Count<float>();
        for (nuint block = 0; block < tailCount; block++, i += Vector128<float>.Count)
        {
            nuint offset = (uint)i;
            TOperator.Invoke(Vector128.LoadUnsafe(ref aRef, offset), Vector128.LoadUnsafe(ref bRef, offset)).StoreUnsafe(ref dstRef, offset);
        }
    }

    /// <summary>
    /// Combines every pixel in <paramref name="source"/> with one broadcast pixel <paramref name="value"/> across
    /// <see cref="Vector512{T}"/>, <see cref="Vector256{T}"/>, and <see cref="Vector128{T}"/>.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="source">The input pixel span.</param>
    /// <param name="value">The constant pixel to combine with every element.</param>
    /// <param name="destination">The destination pixel span.</param>
    private static void ApplyScalarBroadcast<TOperator>(ReadOnlySpan<Vector4> source, Vector4 value, Span<Vector4> destination)
        where TOperator : struct, IExtremumOperator
    {
        ReadOnlySpan<float> srcFloats = MemoryMarshal.Cast<Vector4, float>(source);
        int floatCount = srcFloats.Length;
        ref float srcRef = ref MemoryMarshal.GetReference(srcFloats);
        ref float dstRef = ref Unsafe.As<Vector4, float>(ref MemoryMarshal.GetReference(destination));
        Vector128<float> v128 = value.AsVector128();
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            nuint count = srcFloats.Vector512Count();
            if (count > 0)
            {
                // Repeat the single [R, G, B, A] pixel four times across a 512-bit register so lanes stay channel-aligned.
                Vector256<float> pair = Vector256.Create(v128, v128);
                Vector512<float> v512 = Vector512.Create(pair, pair);
                nuint unrolled = count >> 2;

                for (nuint block = 0; block < unrolled; block++, i += 64)
                {
                    nuint offset = (uint)i;
                    TOperator.Invoke(Vector512.LoadUnsafe(ref srcRef, offset), v512).StoreUnsafe(ref dstRef, offset);
                    TOperator.Invoke(Vector512.LoadUnsafe(ref srcRef, offset + 16), v512).StoreUnsafe(ref dstRef, offset + 16);
                    TOperator.Invoke(Vector512.LoadUnsafe(ref srcRef, offset + 32), v512).StoreUnsafe(ref dstRef, offset + 32);
                    TOperator.Invoke(Vector512.LoadUnsafe(ref srcRef, offset + 48), v512).StoreUnsafe(ref dstRef, offset + 48);
                }

                nuint rem = count & 3;
                for (nuint block = 0; block < rem; block++, i += Vector512<float>.Count)
                {
                    nuint offset = (uint)i;
                    TOperator.Invoke(Vector512.LoadUnsafe(ref srcRef, offset), v512).StoreUnsafe(ref dstRef, offset);
                }
            }

            if ((floatCount - i).Vector256Count<float>() > 0)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector256.LoadUnsafe(ref srcRef, offset), Vector256.Create(v128, v128)).StoreUnsafe(ref dstRef, offset);
                i += Vector256<float>.Count;
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            nuint count = srcFloats.Vector256Count();
            if (count > 0)
            {
                // Repeat the single [R, G, B, A] pixel twice across a 256-bit register.
                Vector256<float> v256 = Vector256.Create(v128, v128);
                nuint unrolled = count >> 2;

                for (nuint block = 0; block < unrolled; block++, i += 32)
                {
                    nuint offset = (uint)i;
                    TOperator.Invoke(Vector256.LoadUnsafe(ref srcRef, offset), v256).StoreUnsafe(ref dstRef, offset);
                    TOperator.Invoke(Vector256.LoadUnsafe(ref srcRef, offset + 8), v256).StoreUnsafe(ref dstRef, offset + 8);
                    TOperator.Invoke(Vector256.LoadUnsafe(ref srcRef, offset + 16), v256).StoreUnsafe(ref dstRef, offset + 16);
                    TOperator.Invoke(Vector256.LoadUnsafe(ref srcRef, offset + 24), v256).StoreUnsafe(ref dstRef, offset + 24);
                }

                nuint rem = count & 3;
                for (nuint block = 0; block < rem; block++, i += Vector256<float>.Count)
                {
                    nuint offset = (uint)i;
                    TOperator.Invoke(Vector256.LoadUnsafe(ref srcRef, offset), v256).StoreUnsafe(ref dstRef, offset);
                }
            }
        }

        // Handle remaining single pixels (0..1 after AVX2, or full span on 128-bit/emulated targets).
        nuint tailCount = (floatCount - i).Vector128Count<float>();
        for (nuint block = 0; block < tailCount; block++, i += Vector128<float>.Count)
        {
            nuint offset = (uint)i;
            TOperator.Invoke(Vector128.LoadUnsafe(ref srcRef, offset), v128).StoreUnsafe(ref dstRef, offset);
        }
    }

    /// <summary>
    /// Combines every element in <paramref name="span"/> with transparent black (<see cref="Vector4.Zero"/>)
    /// across <see cref="Vector512{T}"/>, <see cref="Vector256{T}"/>, and <see cref="Vector128{T}"/>
    /// so <see cref="BorderWrappingMode.None"/> stays exact on both SDR and signed HDR values.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="span">The span to update in place.</param>
    private static void ApplyZeroBorder<TOperator>(Span<Vector4> span)
        where TOperator : struct, IExtremumOperator
    {
        // View Span<Vector4> as floats: 4 floats per pixel means floatCount is always a multiple of Vector128<float>.Count.
        Span<float> dstFloats = MemoryMarshal.Cast<Vector4, float>(span);
        int floatCount = dstFloats.Length;
        ref float dstRef = ref MemoryMarshal.GetReference(dstFloats);
        int i = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            nuint count = dstFloats.Vector512Count();
            nuint unrolled = count >> 2;

            // Combine 16 pixels (64 floats) per step against all-zero lanes, then 4-pixel and 2-pixel remainders.
            for (nuint block = 0; block < unrolled; block++, i += 64)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector512.LoadUnsafe(ref dstRef, offset), Vector512<float>.Zero).StoreUnsafe(ref dstRef, offset);
                TOperator.Invoke(Vector512.LoadUnsafe(ref dstRef, offset + 16), Vector512<float>.Zero).StoreUnsafe(ref dstRef, offset + 16);
                TOperator.Invoke(Vector512.LoadUnsafe(ref dstRef, offset + 32), Vector512<float>.Zero).StoreUnsafe(ref dstRef, offset + 32);
                TOperator.Invoke(Vector512.LoadUnsafe(ref dstRef, offset + 48), Vector512<float>.Zero).StoreUnsafe(ref dstRef, offset + 48);
            }

            nuint rem = count & 3;
            for (nuint block = 0; block < rem; block++, i += Vector512<float>.Count)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector512.LoadUnsafe(ref dstRef, offset), Vector512<float>.Zero).StoreUnsafe(ref dstRef, offset);
            }

            if ((floatCount - i).Vector256Count<float>() > 0)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector256.LoadUnsafe(ref dstRef, offset), Vector256<float>.Zero).StoreUnsafe(ref dstRef, offset);
                i += Vector256<float>.Count;
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            nuint count = dstFloats.Vector256Count();
            nuint unrolled = count >> 2;

            // Combine 8 pixels (32 floats) per step, then 2-pixel remainder steps.
            for (nuint block = 0; block < unrolled; block++, i += 32)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector256.LoadUnsafe(ref dstRef, offset), Vector256<float>.Zero).StoreUnsafe(ref dstRef, offset);
                TOperator.Invoke(Vector256.LoadUnsafe(ref dstRef, offset + 8), Vector256<float>.Zero).StoreUnsafe(ref dstRef, offset + 8);
                TOperator.Invoke(Vector256.LoadUnsafe(ref dstRef, offset + 16), Vector256<float>.Zero).StoreUnsafe(ref dstRef, offset + 16);
                TOperator.Invoke(Vector256.LoadUnsafe(ref dstRef, offset + 24), Vector256<float>.Zero).StoreUnsafe(ref dstRef, offset + 24);
            }

            nuint rem = count & 3;
            for (nuint block = 0; block < rem; block++, i += Vector256<float>.Count)
            {
                nuint offset = (uint)i;
                TOperator.Invoke(Vector256.LoadUnsafe(ref dstRef, offset), Vector256<float>.Zero).StoreUnsafe(ref dstRef, offset);
            }
        }

        // Combine remaining single pixels (0..1 after AVX2, or full span on 128-bit/emulated targets).
        nuint tailCount = (floatCount - i).Vector128Count<float>();
        for (nuint block = 0; block < tailCount; block++, i += Vector128<float>.Count)
        {
            nuint offset = (uint)i;
            TOperator.Invoke(Vector128.LoadUnsafe(ref dstRef, offset), Vector128<float>.Zero).StoreUnsafe(ref dstRef, offset);
        }
    }

    /// <summary>
    /// Partitions <paramref name="input"/> into blocks of length <paramref name="window"/> and computes
    /// running forward prefixes from each block start and backward suffixes from each block end.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="input">The source pixel row.</param>
    /// <param name="forward">Receives forward prefixes.</param>
    /// <param name="backward">Receives backward suffixes.</param>
    /// <param name="window">The block width (<c>2 * radius + 1</c>).</param>
    private static void BuildPrefixSuffix<TOperator>(
        ReadOnlySpan<Vector4> input,
        Span<Vector4> forward,
        Span<Vector4> backward,
        int window)
        where TOperator : struct, IExtremumOperator
    {
        // Each element depends sequentially on its predecessor inside the block, so Vector128<float> (1 pixel = 4 lanes)
        // updates all four RGBA channels in a single instruction per pixel.
        // Invariant within each block [start .. end):
        //   forward[i]  = extremum(input[start .. i])
        //   backward[i] = extremum(input[i .. end - 1])
        nuint length = (uint)input.Length;
        nuint win = (uint)window;
        ref Vector128<float> inRef = ref Unsafe.As<Vector4, Vector128<float>>(ref MemoryMarshal.GetReference(input));
        ref Vector128<float> fwdRef = ref Unsafe.As<Vector4, Vector128<float>>(ref MemoryMarshal.GetReference(forward));
        ref Vector128<float> bwdRef = ref Unsafe.As<Vector4, Vector128<float>>(ref MemoryMarshal.GetReference(backward));

        for (nuint start = 0; start < length; start += win)
        {
            nuint end = start + win <= length ? start + win : length;

            // Forward sweep from block start to block end.
            Vector128<float> acc = Unsafe.Add(ref inRef, start);
            Unsafe.Add(ref fwdRef, start) = acc;

            for (nuint i = start + 1; i < end; i++)
            {
                acc = TOperator.Invoke(acc, Unsafe.Add(ref inRef, i));
                Unsafe.Add(ref fwdRef, i) = acc;
            }

            // Backward sweep from block end to block start.
            nuint last = end - 1;
            acc = Unsafe.Add(ref inRef, last);
            Unsafe.Add(ref bwdRef, last) = acc;

            for (nuint i = last; i > start; i--)
            {
                nuint prev = i - 1;
                acc = TOperator.Invoke(acc, Unsafe.Add(ref inRef, prev));
                Unsafe.Add(ref bwdRef, prev) = acc;
            }
        }
    }

    /// <summary>
    /// Handles <see cref="BorderWrappingMode.Repeat"/> and <see cref="BorderWrappingMode.None"/> when
    /// <c>width / 2 &lt;= radius &lt; width - 1</c> using one full-row prefix and suffix sweep and contiguous slice copies.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="input">The source pixel row.</param>
    /// <param name="forward">Scratch buffer for the full-row forward prefix.</param>
    /// <param name="backward">Scratch buffer for the full-row backward suffix.</param>
    /// <param name="destination">The output row.</param>
    /// <param name="radius">The horizontal radius.</param>
    /// <param name="normalizedMode">Either <see cref="BorderWrappingMode.Repeat"/> or <see cref="BorderWrappingMode.None"/>.</param>
    private static void FilterLargeRadiusRow<TOperator>(
        ReadOnlySpan<Vector4> input,
        Span<Vector4> forward,
        Span<Vector4> backward,
        Span<Vector4> destination,
        int radius,
        BorderWrappingMode normalizedMode)
        where TOperator : struct, IExtremumOperator
    {
        int width = input.Length;
        BuildPrefixSuffix<TOperator>(input, forward, backward, width);

        // Because width / 2 <= radius < width - 1:
        //   - Left segment [0 .. width - 1 - radius]: lo <= 0 and hi = x + radius <= width - 1 -> forward[x + radius].
        //   - Middle segment [width - radius .. radius]: lo <= 0 and hi >= width - 1 -> full-row extremum forward[width - 1].
        //   - Right segment [radius + 1 .. width - 1]: lo = x - radius >= 1 and hi >= width -> backward[x - radius].
        int leftCount = width - radius;
        forward.Slice(radius, leftCount).CopyTo(destination[..leftCount]);

        // Equivalent to (2 * radius) - width + 1 without multiplying radius by 2.
        int middleCount = radius - leftCount + 1;
        if (middleCount > 0)
        {
            destination.Slice(leftCount, middleCount).Fill(forward[width - 1]);
        }

        int rightStart = radius + 1;
        int rightCount = width - rightStart;
        backward.Slice(1, rightCount).CopyTo(destination.Slice(rightStart, rightCount));

        if (normalizedMode == BorderWrappingMode.None)
        {
            // middleCount == 0 iff (2 * radius) + 1 == width: the single center pixel x = radius covers [0 .. width - 1]
            // (completely in bounds) and must NOT be combined with zero; every other pixel is out of bounds.
            if (middleCount == 0)
            {
                ApplyZeroBorder<TOperator>(destination[..radius]);
                ApplyZeroBorder<TOperator>(destination.Slice(radius + 1, rightCount));
            }
            else
            {
                ApplyZeroBorder<TOperator>(destination);
            }
        }
    }

    /// <summary>
    /// Reduces a non-empty <see cref="Vector4"/> span to its channel-wise extremum using a 4-way SIMD reduction tree.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="values">The non-empty input span.</param>
    /// <returns>The channel-wise extremum as a 128-bit <c>[R, G, B, A]</c> vector.</returns>
    private static Vector128<float> ReduceRow<TOperator>(ReadOnlySpan<Vector4> values)
        where TOperator : struct, IExtremumOperator
    {
        // Seed from pixel 0 so IExtremumOperator does not need an identity constant for non-empty spans.
        // Replicating acc128 into wider registers keeps every [R, G, B, A] lane aligned across the 512 -> 256 -> 128 fold.
        ReadOnlySpan<float> srcFloats = MemoryMarshal.Cast<Vector4, float>(values);
        int floatCount = srcFloats.Length;
        ref float srcRef = ref MemoryMarshal.GetReference(srcFloats);
        Vector128<float> acc128 = Vector128.LoadUnsafe(ref srcRef);
        int i = Vector128<float>.Count;

        if (Vector512.IsHardwareAccelerated)
        {
            nuint count = (floatCount - i).Vector512Count<float>();
            if (count > 0)
            {
                // Combine 4 loads in a tree before merging into acc512 so load bandwidth, not min/max latency, limits the loop.
                Vector256<float> pair = Vector256.Create(acc128, acc128);
                Vector512<float> acc512 = Vector512.Create(pair, pair);
                nuint unrolled = count >> 2;

                for (nuint block = 0; block < unrolled; block++, i += 64)
                {
                    nuint offset = (uint)i;
                    Vector512<float> first = TOperator.Invoke(Vector512.LoadUnsafe(ref srcRef, offset), Vector512.LoadUnsafe(ref srcRef, offset + 16));
                    Vector512<float> second = TOperator.Invoke(Vector512.LoadUnsafe(ref srcRef, offset + 32), Vector512.LoadUnsafe(ref srcRef, offset + 48));
                    acc512 = TOperator.Invoke(acc512, TOperator.Invoke(first, second));
                }

                nuint rem = count & 3;
                for (nuint block = 0; block < rem; block++, i += Vector512<float>.Count)
                {
                    acc512 = TOperator.Invoke(acc512, Vector512.LoadUnsafe(ref srcRef, (uint)i));
                }

                Vector256<float> folded256 = TOperator.Invoke(acc512.GetLower(), acc512.GetUpper());
                acc128 = TOperator.Invoke(folded256.GetLower(), folded256.GetUpper());
            }

            if ((floatCount - i).Vector256Count<float>() > 0)
            {
                Vector256<float> tail256 = Vector256.LoadUnsafe(ref srcRef, (uint)i);
                acc128 = TOperator.Invoke(acc128, TOperator.Invoke(tail256.GetLower(), tail256.GetUpper()));
                i += Vector256<float>.Count;
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            nuint count = (floatCount - i).Vector256Count<float>();
            if (count > 0)
            {
                // Same 4-load reduction tree on 256-bit registers.
                Vector256<float> acc256 = Vector256.Create(acc128, acc128);
                nuint unrolled = count >> 2;

                for (nuint block = 0; block < unrolled; block++, i += 32)
                {
                    nuint offset = (uint)i;
                    Vector256<float> first = TOperator.Invoke(Vector256.LoadUnsafe(ref srcRef, offset), Vector256.LoadUnsafe(ref srcRef, offset + 8));
                    Vector256<float> second = TOperator.Invoke(Vector256.LoadUnsafe(ref srcRef, offset + 16), Vector256.LoadUnsafe(ref srcRef, offset + 24));
                    acc256 = TOperator.Invoke(acc256, TOperator.Invoke(first, second));
                }

                nuint rem = count & 3;
                for (nuint block = 0; block < rem; block++, i += Vector256<float>.Count)
                {
                    acc256 = TOperator.Invoke(acc256, Vector256.LoadUnsafe(ref srcRef, (uint)i));
                }

                acc128 = TOperator.Invoke(acc256.GetLower(), acc256.GetUpper());
            }
        }

        // Fold any remaining single pixels (0..1 after AVX2, or full span on 128-bit/emulated targets).
        nuint tailCount = (floatCount - i).Vector128Count<float>();
        for (nuint block = 0; block < tailCount; block++, i += Vector128<float>.Count)
        {
            acc128 = TOperator.Invoke(acc128, Vector128.LoadUnsafe(ref srcRef, (uint)i));
        }

        return acc128;
    }

    /// <summary>
    /// Reduces a vertical strip across all <paramref name="height"/> rows using SIMD row-wise operations,
    /// applying zero-border when <paramref name="normalizedModeY"/> is <see cref="BorderWrappingMode.None"/>.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="work">The horizontally filtered float32 plane.</param>
    /// <param name="colOffset">The strip column offset.</param>
    /// <param name="cols">The strip column count.</param>
    /// <param name="height">The row count.</param>
    /// <param name="extremum">Receives the per-column vertical extremum.</param>
    /// <param name="normalizedModeY">The normalized vertical border mode.</param>
    private static void ReduceVerticalStripCore<TOperator>(
        Buffer2D<Vector4> work,
        int colOffset,
        int cols,
        int height,
        Span<Vector4> extremum,
        BorderWrappingMode normalizedModeY)
        where TOperator : struct, IExtremumOperator
    {
        work.DangerousGetRowSpan(0).Slice(colOffset, cols).CopyTo(extremum);

        for (int r = 1; r < height; r++)
        {
            ApplySpan<TOperator>(extremum, work.DangerousGetRowSpan(r).Slice(colOffset, cols), extremum);
        }

        // For BorderWrappingMode.None at full coverage (radiusY >= max(1, height - 1)), every row's window sees zero outside bounds.
        if (normalizedModeY == BorderWrappingMode.None)
        {
            ApplyZeroBorder<TOperator>(extremum);
        }
    }

    /// <summary>
    /// Builds forward running extrema for one unpadded vertical block starting at <paramref name="blockStart"/>.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="work">The horizontally filtered float32 plane.</param>
    /// <param name="forward">The destination block buffer of length at least <c>blockLen * cols</c>.</param>
    /// <param name="colOffset">The strip column offset.</param>
    /// <param name="cols">The strip column count.</param>
    /// <param name="blockStart">The first source row index of the block.</param>
    /// <param name="blockLen">The number of rows in the block.</param>
    private static void BuildVerticalBlockForward<TOperator>(
        Buffer2D<Vector4> work,
        Span<Vector4> forward,
        int colOffset,
        int cols,
        int blockStart,
        int blockLen)
        where TOperator : struct, IExtremumOperator
    {
        // Sweep row-major across the 64-column strip so every ApplySpan reads contiguous memory at full SIMD width.
        work.DangerousGetRowSpan(blockStart).Slice(colOffset, cols).CopyTo(forward[..cols]);

        for (int i = 1; i < blockLen; i++)
        {
            ApplySpan<TOperator>(
                forward.Slice((i - 1) * cols, cols),
                work.DangerousGetRowSpan(blockStart + i).Slice(colOffset, cols),
                forward.Slice(i * cols, cols));
        }
    }

    /// <summary>
    /// Builds backward running extrema for one unpadded vertical block starting at <paramref name="blockStart"/>.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="work">The horizontally filtered float32 plane.</param>
    /// <param name="backward">The destination block buffer of length at least <c>blockLen * cols</c>.</param>
    /// <param name="colOffset">The strip column offset.</param>
    /// <param name="cols">The strip column count.</param>
    /// <param name="blockStart">The first source row index of the block.</param>
    /// <param name="blockLen">The number of rows in the block.</param>
    private static void BuildVerticalBlockBackward<TOperator>(
        Buffer2D<Vector4> work,
        Span<Vector4> backward,
        int colOffset,
        int cols,
        int blockStart,
        int blockLen)
        where TOperator : struct, IExtremumOperator
    {
        // Sweep bottom-up row-major across the strip so backward[i] holds extremum(rows[blockStart + i .. blockStart + blockLen - 1]).
        int last = blockLen - 1;
        work.DangerousGetRowSpan(blockStart + last).Slice(colOffset, cols).CopyTo(backward.Slice(last * cols, cols));

        for (int i = last - 1; i >= 0; i--)
        {
            ApplySpan<TOperator>(
                backward.Slice((i + 1) * cols, cols),
                work.DangerousGetRowSpan(blockStart + i).Slice(colOffset, cols),
                backward.Slice(i * cols, cols));
        }
    }

    /// <summary>
    /// Builds forward running extrema for one virtual wrapped vertical block.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="work">The horizontally filtered float32 plane.</param>
    /// <param name="forward">The destination block buffer of length at least <c>blockLen * cols</c>.</param>
    /// <param name="colOffset">The strip column offset.</param>
    /// <param name="cols">The strip column count.</param>
    /// <param name="height">The logical row count.</param>
    /// <param name="radiusY">The positive vertical radius (<c>2 * radiusY + 1 &lt; height</c>).</param>
    /// <param name="blockStart">The first virtual row index of the block.</param>
    /// <param name="blockLen">The number of virtual rows in the block.</param>
    private static void BuildVerticalBlockForwardWrapped<TOperator>(
        Buffer2D<Vector4> work,
        Span<Vector4> forward,
        int colOffset,
        int cols,
        int height,
        int radiusY,
        int blockStart,
        int blockLen)
        where TOperator : struct, IExtremumOperator
    {
        // Because radiusY < height, signed row = v - radiusY lies in [-height + 1 .. 2 * height - 2],
        // so wrapping into [0 .. height - 1] needs at most one addition or subtraction of height (zero modulo).
        int mapped = WrapRowIndex(blockStart - radiusY, height);
        work.DangerousGetRowSpan(mapped).Slice(colOffset, cols).CopyTo(forward[..cols]);

        for (int i = 1; i < blockLen; i++)
        {
            if (++mapped == height)
            {
                mapped = 0;
            }

            ApplySpan<TOperator>(
                forward.Slice((i - 1) * cols, cols),
                work.DangerousGetRowSpan(mapped).Slice(colOffset, cols),
                forward.Slice(i * cols, cols));
        }
    }

    /// <summary>
    /// Builds backward running extrema for one virtual wrapped vertical block.
    /// </summary>
    /// <typeparam name="TOperator">The compile-time min/max SIMD operator.</typeparam>
    /// <param name="work">The horizontally filtered float32 plane.</param>
    /// <param name="backward">The destination block buffer of length at least <c>blockLen * cols</c>.</param>
    /// <param name="colOffset">The strip column offset.</param>
    /// <param name="cols">The strip column count.</param>
    /// <param name="height">The logical row count.</param>
    /// <param name="radiusY">The positive vertical radius (<c>2 * radiusY + 1 &lt; height</c>).</param>
    /// <param name="blockStart">The first virtual row index of the block.</param>
    /// <param name="blockLen">The number of virtual rows in the block.</param>
    private static void BuildVerticalBlockBackwardWrapped<TOperator>(
        Buffer2D<Vector4> work,
        Span<Vector4> backward,
        int colOffset,
        int cols,
        int height,
        int radiusY,
        int blockStart,
        int blockLen)
        where TOperator : struct, IExtremumOperator
    {
        // Step backward with a conditional wrap at 0 instead of per-row integer modulo.
        int last = blockLen - 1;
        int mapped = WrapRowIndex(blockStart + last - radiusY, height);
        work.DangerousGetRowSpan(mapped).Slice(colOffset, cols).CopyTo(backward.Slice(last * cols, cols));

        for (int i = last - 1; i >= 0; i--)
        {
            if (--mapped < 0)
            {
                mapped = height - 1;
            }

            ApplySpan<TOperator>(
                backward.Slice((i + 1) * cols, cols),
                work.DangerousGetRowSpan(mapped).Slice(colOffset, cols),
                backward.Slice(i * cols, cols));
        }
    }

    /// <summary>
    /// Wraps a signed row coordinate in <c>[-height .. 2 * height - 1]</c> into <c>[0 .. height - 1]</c> without division.
    /// </summary>
    /// <param name="row">The signed row index.</param>
    /// <param name="height">The positive row count.</param>
    /// <returns>The wrapped row index in <c>[0 .. height - 1]</c>.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int WrapRowIndex(int row, int height)
    {
        if (row < 0)
        {
            return row + height;
        }

        if (row >= height)
        {
            return row - height;
        }

        return row;
    }

    /// <summary>
    /// SIMD maximum operator for <see cref="MorphologyMode.Dilate"/>.
    /// </summary>
    private readonly struct DilateOperator : IExtremumOperator
    {
        /// <inheritdoc />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Invoke(Vector128<float> a, Vector128<float> b) => Vector128.Max(a, b);

        /// <inheritdoc />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Invoke(Vector256<float> a, Vector256<float> b) => Vector256.Max(a, b);

        /// <inheritdoc />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Invoke(Vector512<float> a, Vector512<float> b) => Vector512.Max(a, b);
    }

    /// <summary>
    /// SIMD minimum operator for <see cref="MorphologyMode.Erode"/>.
    /// </summary>
    private readonly struct ErodeOperator : IExtremumOperator
    {
        /// <inheritdoc />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Invoke(Vector128<float> a, Vector128<float> b) => Vector128.Min(a, b);

        /// <inheritdoc />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Invoke(Vector256<float> a, Vector256<float> b) => Vector256.Min(a, b);

        /// <inheritdoc />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Invoke(Vector512<float> a, Vector512<float> b) => Vector512.Min(a, b);
    }
}
