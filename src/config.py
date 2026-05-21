from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ArchitectureConfig:
    type: str
    depth: int


@dataclass
class PreprocessingConfig:
    mode: str


@dataclass
class ModelConfig:
    weights_path: Path
    image_size: int
    num_classes: int
    architecture: ArchitectureConfig
    preprocessing: PreprocessingConfig


@dataclass
class InferenceConfig:
    class_names: list[str]
    prediction_every_n_frames: int
    top_k: int


@dataclass
class TelloConfig:
    host: str
    command_timeout_seconds: int
    show_battery_on_start: bool
    auto_takeoff: bool
    land_on_exit: bool
    minimum_battery_for_takeoff: int


@dataclass
class DisplayConfig:
    window_name: str
    font_scale: float
    line_height: int
    text_color_bgr: tuple[int, int, int]
    alert_color_bgr: tuple[int, int, int]


@dataclass
class AppConfig:
    project_root: Path
    model: ModelConfig
    inference: InferenceConfig
    tello: TelloConfig
    display: DisplayConfig


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    path = Path(config_path).resolve()
    project_root = path.parent

    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    model = raw["model"]
    inference = raw["inference"]
    tello = raw["tello"]
    display = raw["display"]

    weights_path = Path(model["weights_path"])
    if not weights_path.is_absolute():
        weights_path = (project_root / weights_path).resolve()

    return AppConfig(
        project_root=project_root,
        model=ModelConfig(
            weights_path=weights_path,
            image_size=int(model["image_size"]),
            num_classes=int(model["num_classes"]),
            architecture=ArchitectureConfig(
                type=str(model["architecture"]["type"]),
                depth=int(model["architecture"]["depth"]),
            ),
            preprocessing=PreprocessingConfig(
                mode=str(model["preprocessing"]["mode"]),
            ),
        ),
        inference=InferenceConfig(
            class_names=list(inference["class_names"]),
            prediction_every_n_frames=int(inference["prediction_every_n_frames"]),
            top_k=int(inference["top_k"]),
        ),
        tello=TelloConfig(
            host=str(tello["host"]),
            command_timeout_seconds=int(tello["command_timeout_seconds"]),
            show_battery_on_start=bool(tello["show_battery_on_start"]),
            auto_takeoff=bool(tello["auto_takeoff"]),
            land_on_exit=bool(tello["land_on_exit"]),
            minimum_battery_for_takeoff=int(tello["minimum_battery_for_takeoff"]),
        ),
        display=DisplayConfig(
            window_name=str(display["window_name"]),
            font_scale=float(display["font_scale"]),
            line_height=int(display["line_height"]),
            text_color_bgr=tuple(display["text_color_bgr"]),
            alert_color_bgr=tuple(display["alert_color_bgr"]),
        ),
    )
