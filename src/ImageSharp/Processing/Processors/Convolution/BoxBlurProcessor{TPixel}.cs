// Copyright (c) Six Labors.
// Licensed under the Six Labors Split License.

using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using SixLabors.ImageSharp.Advanced;
using SixLabors.ImageSharp.Memory;
using SixLabors.ImageSharp.PixelFormats;

namespace SixLabors.ImageSharp.Processing.Processors.Convolution;

/// <summary>
/// Applies O(1) separable box blur processing to the image.
/// </summary>
/// <typeparam name="TPixel">The pixel format.</typeparam>
internal class BoxBlurProcessor<TPixel> : ImageProcessor<TPixel>
    where TPixel : unmanaged, IPixel<TPixel>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="BoxBlurProcessor{TPixel}"/> class.
    /// </summary>
    /// <param name="configuration">The configuration which allows altering default behaviour or extending the library.</param>
    /// <param name="definition">The <see cref="BoxBlurProcessor"/> defining the processor parameters.</param>
    /// <param name="source">The source <see cref="Image{TPixel}"/> for the current processor instance.</param>
    /// <param name="sourceRectangle">The source area to process for the current processor instance.</param>
    public BoxBlurProcessor(
        Configuration configuration,
        BoxBlurProcessor definition,
        Image<TPixel> source,
        Rectangle sourceRectangle)
        : base(configuration, source, sourceRectangle)
    {
        this.RadiusX = definition.RadiusX;
        this.RadiusY = definition.RadiusY;
        this.BorderWrapModeX = definition.BorderWrapModeX;
        this.BorderWrapModeY = definition.BorderWrapModeY;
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

    /// <inheritdoc/>
    protected override void OnFrameApply(ImageFrame<TPixel> source)
    {
        Rectangle interest = Rectangle.Intersect(this.SourceRectangle, source.Bounds);
        if (interest.Width == 0 || interest.Height == 0 || (this.RadiusX == 0 && this.RadiusY == 0))
        {
            return;
        }

        // When radiusY is zero, blur each row horizontally in place with no intermediate 2D buffer.
        if (this.RadiusY == 0)
        {
            HorizontalInPlaceOperation horizontalOnly = new(
                this.Configuration,
                interest,
                source.PixelBuffer,
                this.RadiusX,
                this.BorderWrapModeX);

            ParallelRowIterator.IterateRowIntervals<HorizontalInPlaceOperation, Vector4>(
                this.Configuration,
                interest,
                in horizontalOnly);

            return;
        }

        // Store Pass 1 results in a compact float32 plane so Pass 2's sliding running sum stays exact without TPixel rounding.
        using Buffer2D<Vector4> intermediate = this.Configuration.MemoryAllocator.Allocate2D<Vector4>(interest.Size);

        if (this.RadiusX == 0)
        {
            CopyToIntermediateOperation copyOperation = new(
                this.Configuration,
                interest,
                source.PixelBuffer,
                intermediate);

            ParallelRowIterator.IterateRowIntervals(
                this.Configuration,
                interest,
                in copyOperation);
        }
        else
        {
            HorizontalToIntermediateOperation horizontalOperation = new(
                this.Configuration,
                interest,
                source.PixelBuffer,
                intermediate,
                this.RadiusX,
                this.BorderWrapModeX);

            ParallelRowIterator.IterateRowIntervals<HorizontalToIntermediateOperation, Vector4>(
                this.Configuration,
                interest,
                in horizontalOperation);
        }

        VerticalToSourceOperation verticalOperation = new(
            this.Configuration,
            interest,
            intermediate,
            source.PixelBuffer,
            this.RadiusY,
            this.BorderWrapModeY);

        ParallelRowIterator.IterateRowIntervals<VerticalToSourceOperation, Vector4>(
            this.Configuration,
            interest,
            in verticalOperation);
    }

    /// <summary>
    /// Converts source rows directly into the compact float32 intermediate plane when <c>radiusX == 0</c>, renting no scratch buffer.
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

        /// <inheritdoc/>
        public void Invoke(in RowInterval rows)
        {
            int boundsX = this.bounds.X;
            int boundsY = this.bounds.Y;
            int width = this.bounds.Width;

            for (int y = rows.Min; y < rows.Max; y++)
            {
                ReadOnlySpan<TPixel> sourceRow = this.sourcePixels.DangerousGetRowSpan(y).Slice(boundsX, width);
                Span<Vector4> targetRow = this.intermediate.DangerousGetRowSpan(y - boundsY);
                PixelOperations<TPixel>.Instance.ToAssociatedScaledVector4(this.configuration, sourceRow, targetRow);
            }
        }
    }

    /// <summary>
    /// Converts source rows into the compact float32 intermediate plane with O(1) horizontal box blur.
    /// </summary>
    private readonly struct HorizontalToIntermediateOperation : IRowIntervalOperation<Vector4>
    {
        private readonly Configuration configuration;
        private readonly Rectangle bounds;
        private readonly Buffer2D<TPixel> sourcePixels;
        private readonly Buffer2D<Vector4> intermediate;
        private readonly int radiusX;
        private readonly BorderWrappingMode borderWrapModeX;

        /// <summary>
        /// Initializes a new instance of the <see cref="HorizontalToIntermediateOperation"/> struct.
        /// </summary>
        /// <param name="configuration">The pixel-conversion configuration.</param>
        /// <param name="bounds">The processing rectangle in frame coordinates.</param>
        /// <param name="sourcePixels">The read-only source pixel buffer.</param>
        /// <param name="intermediate">The compact float32 destination buffer.</param>
        /// <param name="radiusX">The positive horizontal blur radius.</param>
        /// <param name="borderWrapModeX">The horizontal border wrapping mode.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public HorizontalToIntermediateOperation(
            Configuration configuration,
            Rectangle bounds,
            Buffer2D<TPixel> sourcePixels,
            Buffer2D<Vector4> intermediate,
            int radiusX,
            BorderWrappingMode borderWrapModeX)
        {
            this.configuration = configuration;
            this.bounds = bounds;
            this.sourcePixels = sourcePixels;
            this.intermediate = intermediate;
            this.radiusX = radiusX;
            this.borderWrapModeX = borderWrapModeX;
        }

        /// <inheritdoc/>
        [MethodImpl(InliningOptions.ShortMethod)]
        public int GetRequiredBufferLength(Rectangle bounds)
            => bounds.Width + (this.radiusX * 2);

        /// <inheritdoc/>
        public void Invoke(in RowInterval rows, Span<Vector4> buffer)
        {
            int boundsX = this.bounds.X;
            int boundsY = this.bounds.Y;
            int width = this.bounds.Width;
            int radiusX = this.radiusX;
            int kernelWidth = (radiusX * 2) + 1;
            Span<Vector4> paddedRow = buffer[..(width + (radiusX * 2))];
            Span<Vector4> interior = paddedRow.Slice(radiusX, width);

            for (int y = rows.Min; y < rows.Max; y++)
            {
                ReadOnlySpan<TPixel> sourceRow = this.sourcePixels.DangerousGetRowSpan(y).Slice(boundsX, width);
                PixelOperations<TPixel>.Instance.ToAssociatedScaledVector4(this.configuration, sourceRow, interior);
                ConvolutionBorder.FillHorizontalPadding(paddedRow, width, radiusX, radiusX, this.borderWrapModeX);
                BoxBlurProcessor.BlurHorizontalRow(paddedRow, this.intermediate.DangerousGetRowSpan(y - boundsY), kernelWidth);
            }
        }
    }

    /// <summary>
    /// Runs O(1) horizontal box blur in place when <c>radiusY == 0</c>.
    /// </summary>
    private readonly struct HorizontalInPlaceOperation : IRowIntervalOperation<Vector4>
    {
        private readonly Configuration configuration;
        private readonly Rectangle bounds;
        private readonly Buffer2D<TPixel> pixels;
        private readonly int radiusX;
        private readonly BorderWrappingMode borderWrapModeX;

        /// <summary>
        /// Initializes a new instance of the <see cref="HorizontalInPlaceOperation"/> struct.
        /// </summary>
        /// <param name="configuration">The pixel-conversion configuration.</param>
        /// <param name="bounds">The processing rectangle in frame coordinates.</param>
        /// <param name="pixels">The pixel buffer modified in place.</param>
        /// <param name="radiusX">The positive horizontal blur radius.</param>
        /// <param name="borderWrapModeX">The horizontal border wrapping mode.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public HorizontalInPlaceOperation(
            Configuration configuration,
            Rectangle bounds,
            Buffer2D<TPixel> pixels,
            int radiusX,
            BorderWrappingMode borderWrapModeX)
        {
            this.configuration = configuration;
            this.bounds = bounds;
            this.pixels = pixels;
            this.radiusX = radiusX;
            this.borderWrapModeX = borderWrapModeX;
        }

        /// <inheritdoc/>
        [MethodImpl(InliningOptions.ShortMethod)]
        public int GetRequiredBufferLength(Rectangle bounds)
            => (bounds.Width * 2) + (this.radiusX * 2);

        /// <inheritdoc/>
        public void Invoke(in RowInterval rows, Span<Vector4> buffer)
        {
            int boundsX = this.bounds.X;
            int width = this.bounds.Width;
            int radiusX = this.radiusX;
            int kernelWidth = (radiusX * 2) + 1;
            int paddedWidth = width + (radiusX * 2);
            Span<Vector4> paddedRow = buffer[..paddedWidth];
            Span<Vector4> interior = paddedRow.Slice(radiusX, width);
            Span<Vector4> targetRow = buffer.Slice(paddedWidth, width);

            for (int y = rows.Min; y < rows.Max; y++)
            {
                Span<TPixel> pixelRow = this.pixels.DangerousGetRowSpan(y).Slice(boundsX, width);
                PixelOperations<TPixel>.Instance.ToAssociatedScaledVector4(this.configuration, pixelRow, interior);
                ConvolutionBorder.FillHorizontalPadding(paddedRow, width, radiusX, radiusX, this.borderWrapModeX);
                BoxBlurProcessor.BlurHorizontalRow(paddedRow, targetRow, kernelWidth);
                PixelOperations<TPixel>.Instance.FromAssociatedScaledVector4Destructive(this.configuration, targetRow, pixelRow);
            }
        }
    }

    /// <summary>
    /// Runs O(1) vertical sliding-window box blur from the compact float plane back into <c>targetPixels</c>.
    /// </summary>
    private readonly struct VerticalToSourceOperation : IRowIntervalOperation<Vector4>
    {
        private readonly Configuration configuration;
        private readonly Rectangle bounds;
        private readonly Buffer2D<Vector4> intermediate;
        private readonly Buffer2D<TPixel> targetPixels;
        private readonly int radiusY;
        private readonly BorderWrappingMode borderWrapModeY;

        /// <summary>
        /// Initializes a new instance of the <see cref="VerticalToSourceOperation"/> struct.
        /// </summary>
        /// <param name="configuration">The pixel-conversion configuration.</param>
        /// <param name="bounds">The processing rectangle in frame coordinates.</param>
        /// <param name="intermediate">The compact float32 intermediate buffer from Pass 1.</param>
        /// <param name="targetPixels">The frame pixel buffer updated in place.</param>
        /// <param name="radiusY">The positive vertical blur radius.</param>
        /// <param name="borderWrapModeY">The vertical border wrapping mode.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public VerticalToSourceOperation(
            Configuration configuration,
            Rectangle bounds,
            Buffer2D<Vector4> intermediate,
            Buffer2D<TPixel> targetPixels,
            int radiusY,
            BorderWrappingMode borderWrapModeY)
        {
            this.configuration = configuration;
            this.bounds = bounds;
            this.intermediate = intermediate;
            this.targetPixels = targetPixels;
            this.radiusY = radiusY;
            this.borderWrapModeY = borderWrapModeY;
        }

        /// <inheritdoc/>
        [MethodImpl(InliningOptions.ShortMethod)]
        public int GetRequiredBufferLength(Rectangle bounds)
            => bounds.Width * 2;

        /// <inheritdoc/>
        public void Invoke(in RowInterval rows, Span<Vector4> buffer)
        {
            int boundsX = this.bounds.X;
            int boundsY = this.bounds.Y;
            int width = this.bounds.Width;
            int height = this.bounds.Height;
            int radiusY = this.radiusY;
            int kernelHeight = (radiusY * 2) + 1;
            float invHeight = 1F / kernelHeight;

            // Worker buffer layout: [runningSum (width) | targetRow (width)].
            Span<Vector4> runningSum = buffer[..width];
            Span<Vector4> targetRow = buffer.Slice(width, width);

            // Allocate vertical tap-index scratch once per worker strip; fall back to MemoryAllocator for large radii.
            using IMemoryOwner<int>? rentedIndices = kernelHeight > 256
                ? this.configuration.MemoryAllocator.Allocate<int>(kernelHeight)
                : null;

            Span<int> mappedRows = rentedIndices is not null
                ? rentedIndices.Memory.Span
                : stackalloc int[kernelHeight];

            for (int y = rows.Min; y < rows.Max; y++)
            {
                int localY = y - boundsY;
                int step = y - rows.Min;

                // Initialize runningSum at strip start and re-sum every ResumInterval rows to prevent floating-point drift.
                if (step == 0 || (step % BoxBlurProcessor.ResumInterval) == 0)
                {
                    ConvolutionBorder.ResolveVerticalIndices(
                        localY,
                        height,
                        kernelHeight,
                        radiusY,
                        this.borderWrapModeY,
                        mappedRows);

                    BoxBlurProcessor.InitVerticalSum(
                        this.intermediate,
                        mappedRows,
                        invHeight,
                        runningSum,
                        targetRow);
                }
                else
                {
                    // Advancing window [localY - 1 - radiusY .. localY - 1 + radiusY] -> [localY - radiusY .. localY + radiusY]
                    // subtracts MapIndex(localY - 1 - radiusY) and adds MapIndex(localY + radiusY), which is exact for all five border modes.
                    int leaveY = ConvolutionBorder.MapIndex(localY - 1 - radiusY, height, this.borderWrapModeY);
                    int enterY = ConvolutionBorder.MapIndex(localY + radiusY, height, this.borderWrapModeY);

                    // When leaving and entering rows match, the sum is unchanged; skipping add/subtract saves two row reads and avoids HDR Inf - Inf = NaN.
                    if (leaveY == enterY)
                    {
                        BoxBlurProcessor.StepVerticalSum(runningSum, default, default, invHeight, targetRow);
                    }
                    else
                    {
                        ReadOnlySpan<Vector4> leaveRow = leaveY >= 0 ? this.intermediate.DangerousGetRowSpan(leaveY) : default;
                        ReadOnlySpan<Vector4> enterRow = enterY >= 0 ? this.intermediate.DangerousGetRowSpan(enterY) : default;

                        BoxBlurProcessor.StepVerticalSum(runningSum, leaveRow, enterRow, invHeight, targetRow);
                    }
                }

                Span<TPixel> pixelRow = this.targetPixels.DangerousGetRowSpan(y).Slice(boundsX, width);
                PixelOperations<TPixel>.Instance.FromAssociatedScaledVector4Destructive(this.configuration, targetRow, pixelRow);
            }
        }
    }
}
