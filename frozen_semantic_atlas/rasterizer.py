"""3-Channel Spatio-Temporal Semantic Grid Rasterizer.

This module implements the **3-Channel Rasterization** - a core novel contribution
that transforms temporal log sequences into spatial image representations with
three complementary information channels:

Channel Architecture:
-------------------
    ┌─────────────────────────────────────────────────────────────────┐
    │  STRUCTURE CHANNEL (Bresenham Lines)                            │
    │  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
    │  Captures: Transition patterns between log templates            │
    │  Method:   Bresenham line drawing between consecutive events    │
    │  Insight:  Common transitions create bright "highways"          │
    ├─────────────────────────────────────────────────────────────────┤
    │  RHYTHM CHANNEL (STFT Spectrogram)                              │
    │  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
    │  Captures: Temporal rhythm and periodicity                      │
    │  Method:   Short-Time Fourier Transform of event counts         │
    │  Insight:  Attacks often disrupt normal periodic patterns       │
    ├─────────────────────────────────────────────────────────────────┤
    │  MEANING CHANNEL (Gaussian Blobs)                               │
    │  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
    │  Captures: Semantic event density distribution                  │
    │  Method:   Gaussian kernel accumulation at event coordinates    │
    │  Insight:  Anomalies activate unusual semantic regions          │
    └─────────────────────────────────────────────────────────────────┘

The resulting 3×H×W tensor encodes structural, temporal, and semantic
information in a format directly usable by CNNs.

Example:
-------
    >>> from frozen_semantic_atlas.semantic_atlas import SemanticAtlas, AtlasConfig
    >>> from frozen_semantic_atlas.rasterizer import Rasterizer, RasterizerConfig
    >>> 
    >>> atlas = SemanticAtlas(AtlasConfig())
    >>> atlas.fit({"E1": "User login", "E2": "File access"})
    >>> 
    >>> rasterizer = Rasterizer(atlas, RasterizerConfig())
    >>> rasterizer.fit(training_windows)  # Learn normalization stats
    >>> 
    >>> grid = rasterizer.rasterize(window)  # Shape: (3, 64, 64)
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import numpy as np

from .data_engine import Window
from .semantic_atlas import SemanticAtlas


@dataclass
class RasterizerConfig:
    """Configuration for the 3-Channel Rasterizer.
    
    Attributes:
        grid_size: Output grid dimensions (grid_size × grid_size).
            Larger grids capture finer spatial detail but increase
            computation. Default: 64.
        sigma: Gaussian kernel standard deviation for Meaning channel.
            Controls blob spread. Larger sigma = softer, broader blobs.
            Default: 1.5 pixels.
        rhythm_bins: Number of temporal bins for Rhythm channel histogram.
            Higher values capture finer temporal resolution. Default: 128.
        stft_nperseg: STFT segment length for Rhythm channel.
            Affects frequency resolution vs time resolution tradeoff.
            Default: 32.
        stft_noverlap: STFT overlap between segments.
            Higher overlap = smoother spectrogram. Default: 16.
        log_scaling: Whether to apply log1p() to Structure channel.
            Compresses dynamic range for heavily-traversed paths.
            Default: True.
            
    Example:
        >>> config = RasterizerConfig(
        ...     grid_size=128,
        ...     sigma=2.0,
        ...     rhythm_bins=256
        ... )
    """
    grid_size: int = 64
    sigma: float = 1.5
    rhythm_bins: int = 64
    stft_nperseg: int = 32
    stft_noverlap: int = 16
    log_scaling: bool = True
    
    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        if self.grid_size < 8:
            raise ValueError(f"grid_size must be >= 8, got {self.grid_size}")
        if self.sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")
        if self.rhythm_bins < 4:
            raise ValueError(f"rhythm_bins must be >= 4, got {self.rhythm_bins}")
        if self.stft_nperseg < 2:
            raise ValueError(f"stft_nperseg must be >= 2, got {self.stft_nperseg}")
        if self.stft_noverlap >= self.stft_nperseg:
            raise ValueError(
                f"stft_noverlap ({self.stft_noverlap}) must be < stft_nperseg ({self.stft_nperseg})"
            )


class Rasterizer:
    """3-Channel Spatio-Temporal Grid Rasterizer.
    
    Converts temporal log sequences into 3-channel image tensors by
    encoding structural transitions, temporal rhythm, and semantic
    density in separate channels.
    
    Channels:
        - **Structure** (Ch0): Bresenham lines between consecutive events
        - **Rhythm** (Ch1): STFT spectrogram of temporal event density
        - **Meaning** (Ch2): Gaussian blob accumulation at event locations
        
    The rasterizer must be fit() on training data to learn per-channel
    normalization statistics, ensuring consistent [0,1] scaling.
    
    Attributes:
        atlas: SemanticAtlas for template → coordinate mapping
        config: Rasterization parameters
        channel_stats: Per-channel (min, max) for normalization
        
    Example:
        >>> rasterizer = Rasterizer(atlas, RasterizerConfig())
        >>> rasterizer.fit(train_windows)  # Learn normalization
        >>> grid = rasterizer.rasterize(window)  # (3, 64, 64) tensor
    """
    
    def __init__(self, atlas: SemanticAtlas, config: RasterizerConfig) -> None:
        """Initialize the rasterizer.
        
        Args:
            atlas: Fitted SemanticAtlas for coordinate lookups
            config: Rasterization configuration
        """
        self.atlas = atlas
        self.config = config
        self.channel_stats: Dict[str, Tuple[float, float]] = {
            "structure": (0.0, 1.0),
            "rhythm": (0.0, 1.0),
            "meaning": (0.0, 1.0),
        }
        self.rhythm_time_bins: Optional[np.ndarray] = None
        self.rhythm_freq_bins: Optional[np.ndarray] = None
        self._gaussian_kernel, self._gaussian_radius = self._build_gaussian_kernel()
        self._is_fitted = False

    def fit(self, windows: List[Window]) -> "Rasterizer":
        """Fit normalization statistics on training windows.
        
        Computes per-channel min/max values across all training windows
        to enable consistent [0,1] normalization during inference.
        
        Args:
            windows: List of training Window objects
            
        Returns:
            self (for method chaining)
            
        Note:
            Should be called on training data only. Using validation/test
            data would cause data leakage.
        """
        if not windows:
            return self
            
        mins = [np.inf, np.inf, np.inf]
        maxs = [-np.inf, -np.inf, -np.inf]
        
        for window in windows:
            ch1, ch2, ch3 = self._rasterize_raw(window)
            mins[0] = min(mins[0], float(ch1.min()))
            maxs[0] = max(maxs[0], float(ch1.max()))
            mins[1] = min(mins[1], float(ch2.min()))
            maxs[1] = max(maxs[1], float(ch2.max()))
            mins[2] = min(mins[2], float(ch3.min()))
            maxs[2] = max(maxs[2], float(ch3.max()))
            
        self.channel_stats = {
            "structure": (mins[0], maxs[0]),
            "rhythm": (mins[1], maxs[1]),
            "meaning": (mins[2], maxs[2]),
        }
        self._is_fitted = True
        
        return self

    def rasterize(self, window: Window, normalize: bool = True) -> np.ndarray:
        """Convert a window to a 3-channel grid tensor.
        
        Args:
            window: Window object containing log events
            normalize: Whether to apply min-max normalization.
                Set False to get raw channel values. Default: True.
                
        Returns:
            Tensor of shape (3, grid_size, grid_size) with dtype float32.
            Channels: [structure, rhythm, meaning]
            
        Example:
            >>> grid = rasterizer.rasterize(window)
            >>> grid.shape
            (3, 64, 64)
            >>> grid.dtype
            dtype('float32')
        """
        ch1, ch2, ch3 = self._rasterize_raw(window)
        
        if normalize:
            ch1 = self._minmax(ch1, *self.channel_stats["structure"])
            ch2 = self._minmax(ch2, *self.channel_stats["rhythm"])
            ch3 = self._minmax(ch3, *self.channel_stats["meaning"])
            
        stacked = np.stack([ch1, ch2, ch3], axis=0)
        return stacked.astype(np.float32)

    def _rasterize_raw(
        self, window: Window
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute raw (unnormalized) channel grids.
        
        Args:
            window: Window to rasterize
            
        Returns:
            Tuple of (structure, rhythm, meaning) 2D arrays
        """
        structure = self._structure_channel(window)
        rhythm = self._rhythm_channel(window)
        meaning = self._meaning_channel(window)
        return structure, rhythm, meaning

    def _structure_channel(self, window: Window) -> np.ndarray:
        """Render the Structure channel using Bresenham line drawing.
        
        Draws lines between consecutive log events on the semantic grid,
        accumulating intensity at each pixel. Common transition paths
        become "highways" with high intensity.
        
        Visual Interpretation:
            - Bright pixels: Frequently traversed transitions
            - Dark regions: Rare or absent transitions
            - Line patterns: Sequential flow of events
            
        Args:
            window: Window containing log events
            
        Returns:
            2D array of shape (grid_size, grid_size)
        """
        grid = np.zeros(
            (self.config.grid_size, self.config.grid_size), 
            dtype=np.float32
        )
        events = window.events
        
        if len(events) < 2:
            return grid
            
        # Draw lines between consecutive events
        for prev, curr in zip(events[:-1], events[1:]):
            x0, y0 = self.atlas.get_coord(prev.template_id)
            x1, y1 = self.atlas.get_coord(curr.template_id)
            
            for x, y in bresenham_line(x0, y0, x1, y1):
                grid[y, x] += 1.0
                
        # Log scaling compresses dynamic range
        if self.config.log_scaling:
            grid = np.log1p(grid)
            
        return grid

    def _rhythm_channel(self, window: Window) -> np.ndarray:
        """Render the Rhythm channel using STFT spectrogram.
        
        Computes the Short-Time Fourier Transform of the temporal
        event density histogram, revealing periodic patterns and
        their frequency content.
        
        Visual Interpretation:
            - Y-axis: Frequency (low at bottom, high at top)
            - X-axis: Time within window
            - Brightness: Power at that time-frequency point
            - Horizontal bands: Periodic event patterns
            - Vertical streaks: Burst activity
            
        Args:
            window: Window containing log events
            
        Returns:
            2D array of shape (grid_size, grid_size)
        """
        events = window.events
        
        if not events:
            return np.zeros(
                (self.config.grid_size, self.config.grid_size), 
                dtype=np.float32
            )
            
        start = window.start_ts
        end = window.end_ts
        bins = self.config.rhythm_bins
        
        # Histogram of event timestamps
        edges = np.linspace(start, end, bins + 1)
        counts, _ = np.histogram([e.timestamp for e in events], bins=edges)
        
        # Compute STFT spectrogram
        magnitude, time_bins, freq_bins = compute_stft(
            counts.astype(np.float32),
            nperseg=self.config.stft_nperseg,
            noverlap=self.config.stft_noverlap,
        )
        
        # Store for potential analysis
        self.rhythm_time_bins = time_bins
        self.rhythm_freq_bins = freq_bins
        
        # Resize to grid dimensions
        resized = resize_2d(magnitude, self.config.grid_size)
        return resized

    def _meaning_channel(self, window: Window) -> np.ndarray:
        """Render the Meaning channel using Gaussian blob accumulation.
        
        Places a Gaussian blob at each event's semantic coordinates,
        accumulating to show semantic density distribution.
        
        Visual Interpretation:
            - Bright regions: High concentration of events
            - Blob spread: Controlled by sigma parameter
            - Hot spots: Frequently occurring templates
            
        Args:
            window: Window containing log events
            
        Returns:
            2D array of shape (grid_size, grid_size)
        """
        grid = np.zeros(
            (self.config.grid_size, self.config.grid_size), 
            dtype=np.float32
        )
        events = window.events
        
        if not events:
            return grid
            
        radius = self._gaussian_radius
        kernel = self._gaussian_kernel
        
        # Accumulate Gaussian blobs at each event location
        for event in events:
            x, y = self.atlas.get_coord(event.template_id)
            
            # Compute kernel placement bounds (handle edges)
            x0 = max(0, x - radius)
            y0 = max(0, y - radius)
            x1 = min(self.config.grid_size, x + radius + 1)
            y1 = min(self.config.grid_size, y + radius + 1)
            
            # Corresponding kernel region
            kx0 = x0 - (x - radius)
            ky0 = y0 - (y - radius)
            kx1 = kx0 + (x1 - x0)
            ky1 = ky0 + (y1 - y0)
            
            # Add kernel to grid
            grid[y0:y1, x0:x1] += kernel[ky0:ky1, kx0:kx1]
            
        return grid

    def _build_gaussian_kernel(self) -> Tuple[np.ndarray, int]:
        """Pre-compute the Gaussian kernel for Meaning channel.
        
        The kernel is computed once at initialization and reused
        for all events, improving performance.
        
        Returns:
            Tuple of (kernel array, radius in pixels)
            Kernel is normalized to have max value of 1.0
        """
        sigma = self.config.sigma
        radius = int(3 * sigma)  # 3-sigma captures 99.7% of distribution
        size = 2 * radius + 1
        
        ax = np.arange(-radius, radius + 1)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        
        # Normalize to max=1 (not sum=1, to control peak intensity)
        kernel /= kernel.max() if kernel.size else 1.0
        
        return kernel.astype(np.float32), radius

    @staticmethod
    def _minmax(array: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
        """Apply min-max normalization to [0, 1] range.
        
        Args:
            array: Input array
            min_val: Minimum value (maps to 0)
            max_val: Maximum value (maps to 1)
            
        Returns:
            Normalized array. Returns zeros if min >= max.
        """
        if max_val <= min_val:
            return np.zeros_like(array, dtype=np.float32)
        return (array - min_val) / (max_val - min_val)
    
    def get_stats(self) -> Dict:
        """Get rasterizer statistics for reporting.
        
        Returns:
            Dictionary with configuration and channel statistics
        """
        return {
            "grid_size": self.config.grid_size,
            "sigma": self.config.sigma,
            "rhythm_bins": self.config.rhythm_bins,
            "stft_nperseg": self.config.stft_nperseg,
            "stft_noverlap": self.config.stft_noverlap,
            "log_scaling": self.config.log_scaling,
            "is_fitted": self._is_fitted,
            "channel_stats": self.channel_stats,
            "gaussian_radius": self._gaussian_radius,
        }


class GridRasterizer:
    """DataFrame-based 3-Channel Grid Rasterizer.
    
    Alternative rasterizer that works directly with pandas DataFrames
    instead of Window objects. Useful for batch processing and
    integration with data pipelines.
    
    Produces the same 3-channel representation as Rasterizer:
        - Ch0: Structure (Bresenham transition lines)
        - Ch1: Rhythm (STFT temporal spectrogram)
        - Ch2: Meaning (Gaussian semantic blobs)
    
    Attributes:
        atlas: SemanticAtlas for coordinate lookups
        grid_size: Output grid dimensions
        
    Example:
        >>> rasterizer = GridRasterizer(atlas, grid_size=64)
        >>> grid = rasterizer.rasterize(window_df)
        >>> grid.shape
        (3, 64, 64)
    """

    def __init__(
        self,
        atlas: SemanticAtlas,
        grid_size: int = 64,
        sigma: float = 1.5,
        rhythm_bins: int = 64,
        stft_nperseg: int = 32,
        stft_noverlap: int = 16,
    ) -> None:
        """Initialize the DataFrame-based rasterizer.
        
        Args:
            atlas: Fitted SemanticAtlas for coordinate lookups
            grid_size: Output grid dimensions (default: 64)
            sigma: Gaussian kernel sigma for Meaning channel (default: 1.5)
            rhythm_bins: Temporal bins for Rhythm channel (default: 64)
            stft_nperseg: STFT segment length (default: 32)
            stft_noverlap: STFT overlap (default: 16)
        """
        self.atlas = atlas
        self.grid_size = grid_size
        self.sigma = sigma
        self.rhythm_bins = rhythm_bins
        self.stft_nperseg = stft_nperseg
        self.stft_noverlap = stft_noverlap
        self._gaussian_kernel, self._gaussian_radius = self._build_gaussian_kernel()

    def rasterize(self, window_df) -> np.ndarray:
        """Convert a DataFrame window to a 3-channel grid tensor.
        
        Args:
            window_df: pandas DataFrame with 'template_id' and 'timestamp' columns
            
        Returns:
            Tensor of shape (3, grid_size, grid_size), normalized to [0, 1]
        """
        structure = self._structure_channel(window_df)
        rhythm = self._rhythm_channel(window_df)
        meaning = self._meaning_channel(window_df)
        stacked = np.stack([structure, rhythm, meaning], axis=0).astype(np.float32)
        return self._normalize(stacked)

    def _structure_channel(self, window_df) -> np.ndarray:
        """Render Structure channel from DataFrame.
        
        Draws Bresenham lines between consecutive template_id entries.
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        
        if window_df is None or len(window_df) < 2:
            return grid
            
        template_ids = window_df["template_id"].tolist()
        
        for prev_id, curr_id in zip(template_ids[:-1], template_ids[1:]):
            x0, y0 = self.atlas.get_coord(prev_id)
            x1, y1 = self.atlas.get_coord(curr_id)
            for x, y in bresenham_line(x0, y0, x1, y1):
                grid[y, x] += 1.0
                
        return np.log1p(grid)

    def _rhythm_channel(self, window_df) -> np.ndarray:
        """Render Rhythm channel from DataFrame timestamps.
        
        Computes STFT spectrogram of temporal event density.
        """
        if window_df is None or len(window_df) == 0:
            return np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
            
        timestamps = window_df["timestamp"].to_numpy(dtype=np.float32)
        start = float(timestamps.min())
        end = float(timestamps.max())
        
        if end <= start:
            counts = np.zeros(self.rhythm_bins, dtype=np.float32)
        else:
            edges = np.linspace(start, end, self.rhythm_bins + 1)
            counts, _ = np.histogram(timestamps, bins=edges)
            counts = counts.astype(np.float32)
            
        magnitude, _, _ = compute_stft(
            counts, nperseg=self.stft_nperseg, noverlap=self.stft_noverlap
        )
        resized = resize_2d(magnitude, self.grid_size)
        return np.log1p(resized)

    def _meaning_channel(self, window_df) -> np.ndarray:
        """Render Meaning channel from DataFrame template_ids.
        
        Accumulates Gaussian blobs at each template's coordinates.
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        
        if window_df is None or len(window_df) == 0:
            return grid
            
        radius = self._gaussian_radius
        kernel = self._gaussian_kernel
        
        for template_id in window_df["template_id"].tolist():
            x, y = self.atlas.get_coord(template_id)
            
            x0 = max(0, x - radius)
            y0 = max(0, y - radius)
            x1 = min(self.grid_size, x + radius + 1)
            y1 = min(self.grid_size, y + radius + 1)
            
            kx0 = x0 - (x - radius)
            ky0 = y0 - (y - radius)
            kx1 = kx0 + (x1 - x0)
            ky1 = ky0 + (y1 - y0)
            
            grid[y0:y1, x0:x1] += kernel[ky0:ky1, kx0:kx1]
            
        return grid

    def _build_gaussian_kernel(self) -> Tuple[np.ndarray, int]:
        """Pre-compute Gaussian kernel for efficiency."""
        radius = int(3 * self.sigma)
        size = 2 * radius + 1
        ax = np.arange(-radius, radius + 1)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2 * self.sigma**2))
        kernel /= kernel.max() if kernel.size else 1.0
        return kernel.astype(np.float32), radius

    @staticmethod
    def _normalize(tensor: np.ndarray) -> np.ndarray:
        """Normalize tensor to [0, 1] range using global max."""
        max_val = float(np.max(tensor)) if tensor.size else 0.0
        if max_val <= 0:
            return tensor.astype(np.float32)
        return (tensor / max_val).astype(np.float32)


# =============================================================================
# Utility Functions
# =============================================================================

def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
    """Generate pixel coordinates along a line using Bresenham's algorithm.
    
    Efficiently computes all integer pixel coordinates that approximate
    a straight line between two points. Uses only integer arithmetic
    for speed.
    
    Args:
        x0, y0: Starting point coordinates
        x1, y1: Ending point coordinates
        
    Returns:
        List of (x, y) tuples representing pixel coordinates along the line,
        including both endpoints.
        
    Example:
        >>> bresenham_line(0, 0, 3, 2)
        [(0, 0), (1, 1), (2, 1), (3, 2)]
        
    Note:
        This is a fundamental computer graphics algorithm, chosen for
        its efficiency in drawing structure channel transition paths.
    """
    points = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
            
    return points


def compute_stft(
    signal: np.ndarray, 
    nperseg: int, 
    noverlap: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Short-Time Fourier Transform magnitude spectrogram.
    
    Analyzes the frequency content of a signal over time by computing
    FFTs over overlapping windows. Used for the Rhythm channel to
    reveal temporal periodicity patterns.
    
    Args:
        signal: 1D time-series signal (event counts over time bins)
        nperseg: Number of samples per FFT segment
        noverlap: Number of overlapping samples between segments
        
    Returns:
        Tuple of (magnitude, time_bins, freq_bins):
        - magnitude: 2D spectrogram array (freq × time)
        - time_bins: Array of time bin indices
        - freq_bins: Array of frequency values
        
    Note:
        Uses scipy.signal.stft if available, falls back to manual
        implementation otherwise. The manual implementation uses
        numpy.fft.rfft for real-valued signals.
    """
    try:
        from scipy.signal import stft
        freqs, times, zxx = stft(signal, nperseg=nperseg, noverlap=noverlap)
        return np.abs(zxx), times, freqs
    except ImportError:
        # Fallback implementation without scipy
        if nperseg <= 0:
            raise ValueError("nperseg must be positive")
            
        step = max(1, nperseg - noverlap)
        frames = []
        
        for start in range(0, max(1, len(signal) - nperseg + 1), step):
            window = signal[start : start + nperseg]
            
            # Zero-pad if needed
            if len(window) < nperseg:
                pad = np.zeros(nperseg - len(window), dtype=signal.dtype)
                window = np.concatenate([window, pad])
                
            # Compute FFT magnitude
            spectrum = np.fft.rfft(window)
            frames.append(np.abs(spectrum))
            
        if not frames:
            magnitude = np.zeros((nperseg // 2 + 1, 1), dtype=np.float32)
        else:
            magnitude = np.stack(frames, axis=1).astype(np.float32)
            
        times = np.arange(magnitude.shape[1])
        freqs = np.fft.rfftfreq(nperseg, d=1.0)
        
        return magnitude, times, freqs


def resize_2d(array: np.ndarray, size: int) -> np.ndarray:
    """Resize a 2D array to (size × size) dimensions.
    
    Attempts to use the best available resampling method:
    1. skimage.transform.resize (best quality)
    2. scipy.ndimage.zoom (good quality)
    3. Nearest-neighbor (fallback)
    
    Args:
        array: Input 2D array
        size: Target size for both dimensions
        
    Returns:
        Resized array of shape (size, size) with dtype float32
        
    Note:
        The fallback nearest-neighbor method may produce artifacts
        but ensures the code works without optional dependencies.
    """
    if array.shape == (size, size):
        return array.astype(np.float32)
        
    # Try skimage (best quality)
    try:
        from skimage.transform import resize
        resized = resize(array, (size, size), mode="reflect", anti_aliasing=False)
        return resized.astype(np.float32)
    except ImportError:
        pass
    
    # Try scipy (good quality)
    try:
        from scipy.ndimage import zoom
        zoom_factors = (size / array.shape[0], size / array.shape[1])
        resized = zoom(array, zoom_factors, order=1)
        return resized.astype(np.float32)
    except ImportError:
        pass
    
    # Fallback: nearest-neighbor resampling
    idx0 = np.round(np.linspace(0, array.shape[0] - 1, size)).astype(int)
    idx1 = np.round(np.linspace(0, array.shape[1] - 1, size)).astype(int)
    resized = array[np.ix_(idx0, idx1)]
    
    return resized.astype(np.float32)
