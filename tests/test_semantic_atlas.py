from frozen_semantic_atlas.semantic_atlas import AtlasConfig, SemanticAtlas


def test_atlas_coordinates_are_deterministic_for_same_seed() -> None:
    templates = {
        "T00001": "user login ok",
        "T00002": "file access denied",
        "T00003": "service started successfully",
    }
    atlas_a = SemanticAtlas(AtlasConfig(grid_size=32, random_state=42))
    atlas_b = SemanticAtlas(AtlasConfig(grid_size=32, random_state=42))
    atlas_a.fit(templates)
    atlas_b.fit(templates)
    assert atlas_a.template_coords == atlas_b.template_coords
