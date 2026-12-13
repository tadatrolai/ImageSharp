// Copyright (c) Six Labors.
// Licensed under the Six Labors Split License.

using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using SixLabors.ImageSharp.Advanced;
using SixLabors.ImageSharp.Memory;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing.Processors.Convolution;

namespace SixLabors.ImageSharp.Processing.Processors.Effects;

/// <summary>
/// Applies O(1) separable morphological erosion or dilation to the image.
/// </summary>
/// <typeparam name="TPixel">The pixel format.</typeparam>
internal sealed class MorphologyProcessor<TPixel> : ImageProcessor<TPixel>
    where TPixel : unmanaged, IPixel<TPixel>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="MorphologyProcessor{TPixel}"/> class.
    /// </summary>
    /// <param name="configuration">The configuration which allows altering default behaviour or extending the library.</param>
    /// <param name="definition">The <see cref="MorphologyProcessor"/> defining the processor parameters.</param>
    /// <param name="source">The source <see cref="Image{TPixel}"/> for the current processor instance.</param>
    /// <param name="sourceRectangle">The source area to process for the current processor instance.</param>
    public MorphologyProcessor(
        Configuration configuration,
        MorphologyProcessor definition,
        Image<TPixel> source,
        Rectangle sourceRectangle)
        : base(configuration, source, sourceRectangle)
    {
        this.Mode = definition.Mode;
        this.RadiusX = definition.RadiusX;
        this.RadiusY = definition.RadiusY;
        this.BorderWrapModeX = definition.BorderWrapModeX;
        this.BorderWrapModeY = definition.BorderWrapModeY;
    }

    /// <summary>
    /// Gets the morphological operation to apply.
    /// </summary>
    public MorphologyMode Mode { get; }

    /// <summary>
    /// Gets the horizontal neighborhood radius.
    /// </summary>
    public int RadiusX { get; }

    /// <summary>
    /// Gets the vertical neighborhood radius.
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
    protected override void OnFrameApply(ImageFrame<TPixel> source)
    {
        Rectangle interest = Rectangle.Intersect(this.SourceRectangle, source.Bounds);
        if (interest.Width == 0 || interest.Height == 0 || (this.RadiusX == 0 && this.RadiusY == 0))
        {
            return;
        }

        BorderWrappingMode normalizedModeX = MorphologyOperators.NormalizeBorderMode(this.BorderWrapModeX);

        // When radiusY is zero, filter each row horizontally in place without allocating an intermediate 2D plane.
        if (this.RadiusY == 0)
        {
            HorizontalInPlaceOperation inPlace = new(
                this.Configuration,
                interest,
                source.PixelBuffer,
                this.RadiusX,
                this.Mode,
                normalizedModeX);

            ParallelRowIterator.IterateRowIntervals<HorizontalInPlaceOperation, Vector4>(
                this.Configuration,
                interest,
                in inPlace);

            return;
        }

        // Store Pass 1 results in a compact associated float32 plane so Pass 2 avoids intermediate TPixel rounding.
        using Buffer2D<Vector4> intermediate = this.Configuration.MemoryAllocator.Allocate2D<Vector4>(interest.Size);

        if (this.RadiusX == 0)
        {
            // Vertical-only pass: convert rows directly into the intermediate plane without renting row scratch.
            CopyToIntermediateOperation copy = new(this.Configuration, interest, source.PixelBuffer, intermediate);
            ParallelRowIterator.IterateRowIntervals(this.Configuration, interest, in copy);
        }
        else
        {
            HorizontalToIntermediateOperation horizontal = new(
                this.Configuration,
                interest,
                source.PixelBuffer,
                intermediate,
                this.RadiusX,
                this.Mode,
                normalizedModeX);

            ParallelRowIterator.IterateRowIntervals<HorizontalToIntermediateOperation, Vector4>(
                this.Configuration,
                interest,
                in horizontal);
        }

        this.RunVerticalPass(intermediate, source.PixelBuffer, interest);
    }

    /// <summary>
    /// Streams the vertical pass across 64-column strips, renting one scratch buffer per worker thread
    /// and packing each completed row directly into <paramref name="target"/>.
    /// </summary>
    /// <param name="intermediate">The horizontally filtered float32 plane.</param>
    /// <param name="target">The destination pixel buffer.</param>
    /// <param name="interest">The target rectangle in frame coordinates.</param>
    private void RunVerticalPass(Buffer2D<Vector4> intermediate, Buffer2D<TPixel> target, Rectangle interest)
    {
        int width = interest.Width;
        int height = interest.Height;
        int radiusY = this.RadiusY;
        BorderWrappingMode normalizedModeY = MorphologyOperators.NormalizeBorderMode(this.BorderWrapModeY);
        int stripCount = (width + MorphologyOperators.VerticalStripWidth - 1) / MorphologyOperators.VerticalStripWidth;

        // Configuration.MaxDegreeOfParallelism uses -1 to signify unlimited concurrency.
        int configuredParallelism = this.Configuration.MaxDegreeOfParallelism;
        int maxDegree = configuredParallelism == -1 ? stripCount : Math.Min(configuredParallelism, stripCount);

        int maxCols = Math.Min(MorphologyOperators.VerticalStripWidth, width);
        int maxScratchLength = MorphologyOperators.GetVerticalStripScratchLength(maxCols, height, radiusY, normalizedModeY);
        bool fullCoverage = MorphologyOperators.IsFullCoverage(normalizedModeY, height, radiusY);

        // Avoid parallel dispatch and runner allocation on small frames; rent one scratch pair for the loop.
        if (maxDegree <= 1 || (long)width * height < 32 * 1024)
        {
            using VerticalThreadScratch scratch = VerticalPassRunner.AllocateScratch(
                this.Configuration.MemoryAllocator,
                maxScratchLength,
                fullCoverage,
                maxCols);

            for (int strip = 0; strip < stripCount; strip++)
            {
                VerticalPassRunner.ProcessStrip(
                    this.Configuration,
                    intermediate,
                    target,
                    interest,
                    radiusY,
                    this.Mode,
                    normalizedModeY,
                    fullCoverage,
                    strip,
                    scratch);
            }

            return;
        }

        VerticalPassRunner runner = new(
            this.Configuration,
            intermediate,
            target,
            interest,
            radiusY,
            this.Mode,
            normalizedModeY,
            fullCoverage,
            maxCols,
            maxScratchLength);

        // Parallel strips own disjoint 64-pixel column slices; each worker thread rents one scratch pair
        // via localInit and reuses it across all strips assigned to that thread.
        ParallelOptions parallelOptions = new() { MaxDegreeOfParallelism = maxDegree };
        _ = Parallel.For(
            0,
            stripCount,
            parallelOptions,
            runner.AllocateScratch,
            runner.InvokeParallel,
            static threadScratch => threadScratch.Dispose());
    }

    /// <summary>
    /// Holds per-worker pooled scratch buffers reused across all vertical strips assigned to one thread.
    /// </summary>
    private readonly struct VerticalThreadScratch : IDisposable
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="VerticalThreadScratch"/> struct.
        /// </summary>
        /// <param name="vectors">The pooled vector scratch buffer.</param>
        /// <param name="packed">Optional pooled packed-pixel buffer for full-coverage strips.</param>
        public VerticalThreadScratch(IMemoryOwner<Vector4> vectors, IMemoryOwner<TPixel>? packed)
        {
            this.Vectors = vectors;
            this.Packed = packed;
        }

        /// <summary>
        /// Gets the pooled vector scratch owner.
        /// </summary>
        public IMemoryOwner<Vector4> Vectors { get; }

        /// <summary>
        /// Gets the optional pooled packed-pixel owner.
        /// </summary>
        public IMemoryOwner<TPixel>? Packed { get; }

        /// <inheritdoc />
        public void Dispose()
        {
            this.Packed?.Dispose();
            this.Vectors.Dispose();
        }
    }

    /// <summary>
    /// Packs completed associated <see cref="Vector4"/> strip rows directly into <see cref="Buffer2D{TPixel}"/>.
    /// </summary>
    private readonly struct VerticalStripRowWriter : MorphologyOperators.IVerticalRowWriter
    {
        private readonly Configuration configuration;
        private readonly Buffer2D<TPixel> target;
        private readonly int targetX;
        private readonly int targetY;
        private readonly int cols;

        /// <summary>
        /// Initializes a new instance of the <see cref="VerticalStripRowWriter"/> struct.
        /// </summary>
        /// <param name="configuration">The pixel-conversion configuration.</param>
        /// <param name="target">The destination pixel buffer.</param>
        /// <param name="targetX">The destination column offset.</param>
        /// <param name="targetY">The destination top row offset.</param>
        /// <param name="cols">The strip column count.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public VerticalStripRowWriter(Configuration configuration, Buffer2D<TPixel> target, int targetX, int targetY, int cols)
        {
            this.configuration = configuration;
            this.target = target;
            this.targetX = targetX;
            this.targetY = targetY;
            this.cols = cols;
        }

        /// <inheritdoc />
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void WriteRow(int y, Span<Vector4> row)
        {
            Span<TPixel> dstPixels = this.target.DangerousGetRowSpan(this.targetY + y).Slice(this.targetX, this.cols);
            PixelOperations<TPixel>.Instance.FromAssociatedScaledVector4Destructive(this.configuration, row, dstPixels);
        }
    }

    /// <summary>
    /// Converts source rows directly into the float32 intermediate plane when <c>radiusX == 0</c>, renting no row scratch.
    /// </summary>
    private readonly struct CopyToIntermediateOperation : IRowIntervalOperation
    {
        private readonly Configuration configuration;
        private readonly Rectangle bounds;
        private readonly Buffer2D<TPixel> sourcePixels;
        private readonly Buffer2D<Vector4> intermediate;

        /// <summary>
        /// Initializes a new instance of the <see cref="CopyToIntermediateOperation"/> struct.
        /// </summary>
        /// <param name="configuration">The pixel-conversion configuration.</param>
        /// <param name="bounds">The processing rectangle in frame coordinates.</param>
        /// <param name="sourcePixels">The read-only source pixel buffer.</param>
        /// <param name="intermediate">The compact float32 destination buffer.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public CopyToIntermediateOperation(
            Configuration configuration,
            Rectangle bounds,
            Buffer2D<TPixel> sourcePixels,
            Buffer2D<Vector4> intermediate)
        {
            this.configuration = configuration;
            this.bounds = bounds;
            this.sourcePixels = sourcePixels;
            this.intermediate = intermediate;
        }

        /// <inheritdoc />
        public void Invoke(in RowInterval rows)
        {
            int boundsX = this.bounds.X;
            int boundsY = this.bounds.Y;
            int width = this.bounds.Width;
            PixelOperations<TPixel> ops = PixelOperations<TPixel>.Instance;

            for (int y = rows.Min; y < rows.Max; y++)
            {
                ReadOnlySpan<TPixel> sourceRow = this.sourcePixels.DangerousGetRowSpan(y).Slice(boundsX, width);
                Span<Vector4> targetRow = this.intermediate.DangerousGetRowSpan(y - boundsY);
                ops.ToAssociatedScaledVector4(this.configuration, sourceRow, targetRow);
            }
        }
    }

    /// <summary>
    /// Filters rows horizontally in place when <c>radiusY == 0</c>, aliasing output into the input scratch span
    /// to avoid allocating an extra per-thread output buffer.
    /// </summary>
    private readonly struct HorizontalInPlaceOperation : IRowIntervalOperation<Vector4>
    {
        private readonly Configuration configuration;
        private readonly Rectangle bounds;
        private readonly Buffer2D<TPixel> buffer;
        private readonly int radiusX;
        private readonly MorphologyMode mode;
        private readonly BorderWrappingMode normalizedModeX;
        private readonly int workLength;
        private readonly int scratchLength;
        private readonly bool fullCoverage;
        private readonly int lastBlockStart;

        /// <summary>
        /// Initializes a new instance of the <see cref="HorizontalInPlaceOperation"/> struct.
        /// </summary>
        /// <param name="configuration">The pixel-conversion configuration.</param>
        /// <param name="bounds">The processing rectangle in frame coordinates.</param>
        /// <param name="buffer">The source and destination pixel buffer.</param>
        /// <param name="radiusX">The positive horizontal radius.</param>
        /// <param name="mode">The morphological operation.</param>
        /// <param name="normalizedModeX">The normalized horizontal border mode.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public HorizontalInPlaceOperation(
            Configuration configuration,
            Rectangle bounds,
            Buffer2D<TPixel> buffer,
            int radiusX,
            MorphologyMode mode,
            BorderWrappingMode normalizedModeX)
        {
            this.configuration = configuration;
            this.bounds = bounds;
            this.buffer = buffer;
            this.radiusX = radiusX;
            this.mode = mode;
            this.normalizedModeX = normalizedModeX;
            this.fullCoverage = MorphologyOperators.IsFullCoverage(normalizedModeX, bounds.Width, radiusX);
            this.workLength = MorphologyOperators.GetHorizontalWorkLength(bounds.Width, radiusX, normalizedModeX);
            this.scratchLength = MorphologyOperators.GetHorizontalScratchLength(bounds.Width, radiusX, normalizedModeX);

            long winLong = (2L * radiusX) + 1L;
            this.lastBlockStart = winLong < bounds.Width ? ((bounds.Width - 1) / (int)winLong) * (int)winLong : 0;
        }

        /// <inheritdoc />
        [MethodImpl(InliningOptions.ShortMethod)]
        public int GetRequiredBufferLength(Rectangle bounds) => this.scratchLength;

        /// <inheritdoc />
        public void Invoke(in RowInterval rows, Span<Vector4> scratch)
        {
            int boundsX = this.bounds.X;
            int width = this.bounds.Width;
            PixelOperations<TPixel> ops = PixelOperations<TPixel>.Instance;

            // Full-coverage horizontal pass: reduce to 1 Vector4, pack 1 pixel, and fill the row directly.
            if (this.fullCoverage)
            {
                Span<Vector4> rowVectors = scratch[..width];
                for (int y = rows.Min; y < rows.Max; y++)
                {
                    Span<TPixel> row = this.buffer.DangerousGetRowSpan(y).Slice(boundsX, width);
                    ops.ToAssociatedScaledVector4(this.configuration, row, rowVectors);
                    Vector4 extremum = MorphologyOperators.ReduceFullCoverageRow(rowVectors, this.mode, this.normalizedModeX);
                    row.Fill(TPixel.FromAssociatedScaledVector4(extremum));
                }

                return;
            }

            int workLen = this.workLength;
            bool padded = workLen > width;
            Span<Vector4> input = scratch[..workLen];
            Span<Vector4> forward = scratch.Slice(workLen, workLen);
            Span<Vector4> backward = scratch.Slice(workLen * 2, workLen);
            Span<Vector4> output = input[..width];

            for (int y = rows.Min; y < rows.Max; y++)
            {
                // Convert in associated alpha so transparent pixels carry zero RGB and cannot bleed into neighbors.
                Span<TPixel> row = this.buffer.DangerousGetRowSpan(y).Slice(boundsX, width);
                if (padded)
                {
                    ops.ToAssociatedScaledVector4(this.configuration, row, input.Slice(this.radiusX, width));
                    ConvolutionBorder.FillHorizontalPadding(input, width, this.radiusX, this.radiusX, this.normalizedModeX);
                }
                else
                {
                    ops.ToAssociatedScaledVector4(this.configuration, row, input);
                }

                // FilterHorizontalRow completes all reads from input before writing destination, so output aliases input[..width].
                MorphologyOperators.FilterHorizontalRow(
                    input,
                    forward,
                    backward,
                    output,
                    width,
                    this.radiusX,
                    this.mode,
                    this.normalizedModeX,
                    this.lastBlockStart);

                ops.FromAssociatedScaledVector4Destructive(this.configuration, output, row);
            }
        }
    }

    /// <summary>
    /// Converts source rows into the compact float32 intermediate plane with O(1) horizontal morphology.
    /// </summary>
    private readonly struct HorizontalToIntermediateOperation : IRowIntervalOperation<Vector4>
    {
        private readonly Configuration configuration;
        private readonly Rectangle bounds;
        private readonly Buffer2D<TPixel> sourcePixels;
        private readonly Buffer2D<Vector4> intermediate;
        private readonly int radiusX;
        private readonly MorphologyMode mode;
        private readonly BorderWrappingMode normalizedModeX;
        private readonly int workLength;
        private readonly int scratchLength;
        private readonly bool fullCoverage;
        private readonly int lastBlockStart;

        /// <summary>
        /// Initializes a new instance of the <see cref="HorizontalToIntermediateOperation"/> struct.
        /// </summary>
        /// <param name="configuration">The pixel-conversion configuration.</param>
        /// <param name="bounds">The processing rectangle in frame coordinates.</param>
        /// <param name="sourcePixels">The read-only source pixel buffer.</param>
        /// <param name="intermediate">The compact float32 destination buffer.</param>
        /// <param name="radiusX">The positive horizontal radius.</param>
        /// <param name="mode">The morphological operation.</param>
        /// <param name="normalizedModeX">The normalized horizontal border mode.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public HorizontalToIntermediateOperation(
            Configuration configuration,
            Rectangle bounds,
            Buffer2D<TPixel> sourcePixels,
            Buffer2D<Vector4> intermediate,
            int radiusX,
            MorphologyMode mode,
            BorderWrappingMode normalizedModeX)
        {
            this.configuration = configuration;
            this.bounds = bounds;
            this.sourcePixels = sourcePixels;
            this.intermediate = intermediate;
            this.radiusX = radiusX;
            this.mode = mode;
            this.normalizedModeX = normalizedModeX;
            this.fullCoverage = MorphologyOperators.IsFullCoverage(normalizedModeX, bounds.Width, radiusX);
            this.workLength = MorphologyOperators.GetHorizontalWorkLength(bounds.Width, radiusX, normalizedModeX);
            this.scratchLength = MorphologyOperators.GetHorizontalScratchLength(bounds.Width, radiusX, normalizedModeX);

            long winLong = (2L * radiusX) + 1L;
            this.lastBlockStart = winLong < bounds.Width ? ((bounds.Width - 1) / (int)winLong) * (int)winLong : 0;
        }

        /// <inheritdoc />
        [MethodImpl(InliningOptions.ShortMethod)]
        public int GetRequiredBufferLength(Rectangle bounds) => this.scratchLength;

        /// <inheritdoc />
        public void Invoke(in RowInterval rows, Span<Vector4> scratch)
        {
            int boundsX = this.bounds.X;
            int boundsY = this.bounds.Y;
            int width = this.bounds.Width;
            PixelOperations<TPixel> ops = PixelOperations<TPixel>.Instance;

            if (this.fullCoverage)
            {
                Span<Vector4> rowVectors = scratch[..width];
                for (int y = rows.Min; y < rows.Max; y++)
                {
                    ReadOnlySpan<TPixel> sourceRow = this.sourcePixels.DangerousGetRowSpan(y).Slice(boundsX, width);
                    ops.ToAssociatedScaledVector4(this.configuration, sourceRow, rowVectors);
                    Vector4 extremum = MorphologyOperators.ReduceFullCoverageRow(rowVectors, this.mode, this.normalizedModeX);
                    this.intermediate.DangerousGetRowSpan(y - boundsY).Fill(extremum);
                }

                return;
            }

            int workLen = this.workLength;
            bool padded = workLen > width;
            Span<Vector4> input = scratch[..workLen];
            Span<Vector4> forward = scratch.Slice(workLen, workLen);
            Span<Vector4> backward = scratch.Slice(workLen * 2, workLen);

            for (int y = rows.Min; y < rows.Max; y++)
            {
                // Convert in associated alpha so transparent pixels carry zero RGB and cannot bleed into neighbors.
                ReadOnlySpan<TPixel> sourceRow = this.sourcePixels.DangerousGetRowSpan(y).Slice(boundsX, width);
                if (padded)
                {
                    ops.ToAssociatedScaledVector4(this.configuration, sourceRow, input.Slice(this.radiusX, width));
                    ConvolutionBorder.FillHorizontalPadding(input, width, this.radiusX, this.radiusX, this.normalizedModeX);
                }
                else
                {
                    ops.ToAssociatedScaledVector4(this.configuration, sourceRow, input);
                }

                MorphologyOperators.FilterHorizontalRow(
                    input,
                    forward,
                    backward,
                    this.intermediate.DangerousGetRowSpan(y - boundsY),
                    width,
                    this.radiusX,
                    this.mode,
                    this.normalizedModeX,
                    this.lastBlockStart);
            }
        }
    }

    /// <summary>
    /// Encapsulates vertical strip execution state so parallel dispatch allocates no multi-variable closure class.
    /// </summary>
    private sealed class VerticalPassRunner
    {
        private readonly Configuration configuration;
        private readonly Buffer2D<Vector4> intermediate;
        private readonly Buffer2D<TPixel> target;
        private readonly Rectangle interest;
        private readonly int radiusY;
        private readonly MorphologyMode mode;
        private readonly BorderWrappingMode normalizedModeY;
        private readonly bool fullCoverage;
        private readonly int maxCols;
        private readonly int maxScratchLength;

        /// <summary>
        /// Initializes a new instance of the <see cref="VerticalPassRunner"/> class.
        /// </summary>
        /// <param name="configuration">The processing configuration.</param>
        /// <param name="intermediate">The horizontally filtered float32 plane.</param>
        /// <param name="target">The destination pixel buffer.</param>
        /// <param name="interest">The interest rectangle in frame coordinates.</param>
        /// <param name="radiusY">The positive vertical radius.</param>
        /// <param name="mode">The morphological operation.</param>
        /// <param name="normalizedModeY">The normalized vertical border mode.</param>
        /// <param name="fullCoverage">Whether every vertical window covers the full height.</param>
        /// <param name="maxCols">The maximum column count of any strip.</param>
        /// <param name="maxScratchLength">The scratch length required for a full-width strip.</param>
        public VerticalPassRunner(
            Configuration configuration,
            Buffer2D<Vector4> intermediate,
            Buffer2D<TPixel> target,
            Rectangle interest,
            int radiusY,
            MorphologyMode mode,
            BorderWrappingMode normalizedModeY,
            bool fullCoverage,
            int maxCols,
            int maxScratchLength)
        {
            this.configuration = configuration;
            this.intermediate = intermediate;
            this.target = target;
            this.interest = interest;
            this.radiusY = radiusY;
            this.mode = mode;
            this.normalizedModeY = normalizedModeY;
            this.fullCoverage = fullCoverage;
            this.maxCols = maxCols;
            this.maxScratchLength = maxScratchLength;
        }

        /// <summary>
        /// Rents one reusable per-thread scratch buffer pair, safely disposing the first allocation if the second throws.
        /// </summary>
        /// <param name="allocator">The memory allocator.</param>
        /// <param name="maxScratchLength">The vector scratch length required for a full strip.</param>
        /// <param name="fullCoverage">Whether the strip needs a packed pixel buffer.</param>
        /// <param name="maxCols">The maximum strip width.</param>
        /// <returns>The thread-local scratch container.</returns>
        public static VerticalThreadScratch AllocateScratch(
            MemoryAllocator allocator,
            int maxScratchLength,
            bool fullCoverage,
            int maxCols)
        {
            IMemoryOwner<Vector4> vectors = allocator.Allocate<Vector4>(maxScratchLength);
            if (!fullCoverage)
            {
                return new VerticalThreadScratch(vectors, null);
            }

            try
            {
                return new VerticalThreadScratch(vectors, allocator.Allocate<TPixel>(maxCols));
            }
            catch
            {
                vectors.Dispose();
                throw;
            }
        }

        /// <summary>
        /// Executes the vertical pass for a single 64-column strip using <paramref name="threadScratch"/>.
        /// </summary>
        /// <param name="configuration">The processing configuration.</param>
        /// <param name="intermediate">The horizontally filtered float32 plane.</param>
        /// <param name="target">The destination pixel buffer.</param>
        /// <param name="interest">The interest rectangle in frame coordinates.</param>
        /// <param name="radiusY">The positive vertical radius.</param>
        /// <param name="mode">The morphological operation.</param>
        /// <param name="normalizedModeY">The normalized vertical border mode.</param>
        /// <param name="fullCoverage">Whether every vertical window covers the full height.</param>
        /// <param name="stripIndex">The zero-based strip index.</param>
        /// <param name="threadScratch">The reusable thread-local scratch buffers.</param>
        public static void ProcessStrip(
            Configuration configuration,
            Buffer2D<Vector4> intermediate,
            Buffer2D<TPixel> target,
            Rectangle interest,
            int radiusY,
            MorphologyMode mode,
            BorderWrappingMode normalizedModeY,
            bool fullCoverage,
            int stripIndex,
            VerticalThreadScratch threadScratch)
        {
            int colOffset = stripIndex * MorphologyOperators.VerticalStripWidth;
            int cols = Math.Min(MorphologyOperators.VerticalStripWidth, interest.Width - colOffset);
            Span<Vector4> scratch = threadScratch.Vectors.Memory.Span;

            // When every vertical window covers the full height, reduce once, pack to TPixel once,
            // and copy the identical strip to every output row.
            if (fullCoverage && threadScratch.Packed is IMemoryOwner<TPixel> packed)
            {
                Span<Vector4> extremum = scratch[..cols];
                Span<TPixel> packedSlice = packed.Memory.Span[..cols];

                MorphologyOperators.ReduceVerticalStrip(intermediate, colOffset, cols, interest.Height, extremum, mode, normalizedModeY);
                PixelOperations<TPixel>.Instance.FromAssociatedScaledVector4Destructive(configuration, extremum, packedSlice);

                for (int y = 0; y < interest.Height; y++)
                {
                    packedSlice.CopyTo(target.DangerousGetRowSpan(interest.Y + y).Slice(interest.X + colOffset, cols));
                }

                return;
            }

            // Stream the vertical pass two blocks at a time and pack each completed row immediately into target.
            VerticalStripRowWriter writer = new(configuration, target, interest.X + colOffset, interest.Y, cols);
            MorphologyOperators.FilterVerticalStrip(
                intermediate,
                scratch,
                colOffset,
                cols,
                interest.Height,
                radiusY,
                mode,
                normalizedModeY,
                writer);
        }

        /// <summary>
        /// Rents one reusable per-thread scratch buffer pair for parallel execution.
        /// </summary>
        /// <returns>The thread-local scratch container.</returns>
        public VerticalThreadScratch AllocateScratch()
            => AllocateScratch(this.configuration.MemoryAllocator, this.maxScratchLength, this.fullCoverage, this.maxCols);

        /// <summary>
        /// Parallel body delegate invoked by <see cref="Parallel"/> for each strip index.
        /// </summary>
        /// <param name="stripIndex">The zero-based strip index.</param>
        /// <param name="state">The parallel loop state.</param>
        /// <param name="threadScratch">The worker thread's scratch container.</param>
        /// <returns>The same <paramref name="threadScratch"/> for reuse on subsequent strips.</returns>
        public VerticalThreadScratch InvokeParallel(int stripIndex, ParallelLoopState state, VerticalThreadScratch threadScratch)
        {
            _ = state;
            ProcessStrip(
                this.configuration,
                this.intermediate,
                this.target,
                this.interest,
                this.radiusY,
                this.mode,
                this.normalizedModeY,
                this.fullCoverage,
                stripIndex,
                threadScratch);

            return threadScratch;
        }
    }
}
