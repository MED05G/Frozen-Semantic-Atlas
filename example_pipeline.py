from frozen_semantic_atlas.log_parser import DrainLogParser
from frozen_semantic_atlas.pipeline import FrozenSemanticAtlasPipeline
from frozen_semantic_atlas.rasterizer import RasterizerConfig
from frozen_semantic_atlas.semantic_atlas import AtlasConfig


def main() -> None:
    raw_lines = [
        "2024-01-01T00:00:00Z user login ok",
        "2024-01-01T00:00:01Z service started",
        "2024-01-01T00:00:03Z file access denied",
        "2024-01-01T00:00:06Z network connection reset",
    ]

    parser = DrainLogParser(depth=4, sim_th=0.4)
    atlas_config = AtlasConfig(grid_size=64, unk_ring_thickness=2, embed_dim=64)
    raster_config = RasterizerConfig(grid_size=64, sigma=1.5)

    pipeline = FrozenSemanticAtlasPipeline(parser, atlas_config, raster_config)
    train_windows, test_windows, split_time = pipeline.fit(
        raw_lines, delta_t=5.0, stride=2.5, train_ratio=0.8
    )

    x_train = pipeline.rasterize_windows(train_windows)
    x_test = pipeline.rasterize_windows(test_windows)

    print("Split time:", split_time)
    print("Train tensor shape:", x_train.shape)
    print("Test tensor shape:", x_test.shape)


if __name__ == "__main__":
    main()
