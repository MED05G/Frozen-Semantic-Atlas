import importlib.util
import inspect
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script_module(name: str, relative_path: str):
    script_path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_example_pipeline_exposes_no_dataset_smoke_entrypoint() -> None:
    module = load_script_module("example_pipeline", "example_pipeline.py")
    assert callable(module.main)


def test_training_loop_is_validation_only_helper() -> None:
    train = load_script_module("train_script", "train.py")
    params = inspect.signature(train.train_with_validation).parameters
    assert not any("test" in name for name in params)
