from typing import Iterable, List, Tuple

import numpy as np

from .data_engine import DataEngine, Window
from .log_parser import DrainLogParser, LogEvent
from .rasterizer import Rasterizer, RasterizerConfig
from .semantic_atlas import AtlasConfig, SemanticAtlas


class FrozenSemanticAtlasPipeline:
    """End-to-end pipeline wiring parser, atlas, and rasterizer."""

    def __init__(
        self,
        parser: DrainLogParser,
        atlas_config: AtlasConfig,
        rasterizer_config: RasterizerConfig,
    ) -> None:
        self.parser = parser
        self.data_engine = DataEngine(parser)
        self.atlas = SemanticAtlas(atlas_config)
        self.rasterizer = Rasterizer(self.atlas, rasterizer_config)

    def fit(
        self,
        raw_lines: Iterable[str],
        delta_t: float,
        stride: float,
        train_ratio: float = 0.8,
    ) -> Tuple[List[Window], List[Window], float]:
        train_events, test_events, split_time = self.data_engine.fit_transform(
            raw_lines, train_ratio=train_ratio
        )
        self._fit_atlas(train_events)
        train_windows = self.data_engine.make_windows(train_events, delta_t=delta_t, stride=stride)
        test_windows = self.data_engine.make_windows(test_events, delta_t=delta_t, stride=stride)
        self.rasterizer.fit(train_windows)
        return train_windows, test_windows, split_time

    def _fit_atlas(self, train_events: List[LogEvent]) -> None:
        template_map = {event.template_id: event.template for event in train_events}
        self.atlas.fit(template_map)

    def rasterize_windows(self, windows: List[Window]) -> np.ndarray:
        tensors = [self.rasterizer.rasterize(window) for window in windows]
        if not tensors:
            return np.zeros((0, 3, self.rasterizer.config.grid_size, self.rasterizer.config.grid_size))
        return np.stack(tensors, axis=0)


# Backward-compatible alias for older internal code paths.
HIDSPipeline = FrozenSemanticAtlasPipeline
