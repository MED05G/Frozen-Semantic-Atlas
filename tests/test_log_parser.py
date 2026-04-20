from frozen_semantic_atlas.log_parser import DrainLogParser


def test_parser_freeze_returns_unk_for_unseen_pattern() -> None:
    parser = DrainLogParser()
    template_id, template = parser.parse_message("User 123 logged in from 10.0.0.1")
    assert template_id.startswith("T")
    assert "<*>" in template

    parser.freeze()
    unknown_id, unknown_template = parser.parse_message("Totally new event signature here")
    assert unknown_id == "UNK"
    assert unknown_template == "UNK"
