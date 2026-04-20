from frozen_semantic_atlas.data_engine import Window
from frozen_semantic_atlas.log_parser import LogEvent
from frozen_semantic_atlas.rasterizer import Rasterizer, RasterizerConfig
from frozen_semantic_atlas.semantic_atlas import AtlasConfig, SemanticAtlas


def test_rasterizer_outputs_normalized_three_channel_grid() -> None:
    atlas = SemanticAtlas(AtlasConfig(grid_size=16, random_state=42))
    atlas.fit(
        {
            "T00001": "user login ok",
            "T00002": "service started",
            "T00003": "file access denied",
        }
    )
    window = Window(
        start_ts=0.0,
        end_ts=3.0,
        events=[
            LogEvent(timestamp=0.0, template_id="T00001", template="user login ok", raw="raw1"),
            LogEvent(timestamp=1.0, template_id="T00002", template="service started", raw="raw2"),
            LogEvent(timestamp=2.0, template_id="T00003", template="file access denied", raw="raw3"),
        ],
    )
    rasterizer = Rasterizer(atlas, RasterizerConfig(grid_size=16, rhythm_bins=16, stft_nperseg=8, stft_noverlap=4))
    rasterizer.fit([window])
    grid = rasterizer.rasterize(window)
    assert grid.shape == (3, 16, 16)
    assert float(grid.min()) >= 0.0
    assert float(grid.max()) <= 1.0
