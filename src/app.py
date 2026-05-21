from __future__ import annotations

import time
import traceback

import cv2

from src.config import AppConfig, load_config
from src.inference import PredictionResult, predict_top_k
from src.model import load_cifar10_model
from src.preprocessing import preprocess_frame
from src.tello_client import TelloCamera


def _draw_prediction_overlay(
    frame,
    result: PredictionResult | None,
    fps: float,
    battery_text: str,
    config: AppConfig,
):
    x = 10
    y = 30
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.display.font_scale,
        config.display.text_color_bgr,
        2,
        cv2.LINE_AA,
    )
    y += config.display.line_height

    cv2.putText(
        frame,
        f"Mode: {'takeoff' if config.tello.auto_takeoff else 'camera only'}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.display.font_scale,
        config.display.text_color_bgr,
        2,
        cv2.LINE_AA,
    )
    y += config.display.line_height

    cv2.putText(
        frame,
        battery_text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.display.font_scale,
        config.display.text_color_bgr,
        2,
        cv2.LINE_AA,
    )
    y += config.display.line_height

    if result is None:
        cv2.putText(
            frame,
            "Waiting for prediction...",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.display.font_scale,
            config.display.alert_color_bgr,
            2,
            cv2.LINE_AA,
        )
        return

    top_label, top_score = result.top_k[0]
    cv2.putText(
        frame,
        f"Top-1: {top_label} ({top_score * 100:.1f}%)",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.display.font_scale,
        config.display.text_color_bgr,
        2,
        cv2.LINE_AA,
    )
    y += config.display.line_height

    for rank, (label, score) in enumerate(result.top_k[1:], start=2):
        cv2.putText(
            frame,
            f"Top-{rank}: {label} ({score * 100:.1f}%)",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.display.font_scale,
            config.display.text_color_bgr,
            2,
            cv2.LINE_AA,
        )
        y += config.display.line_height

    cv2.putText(
        frame,
        "q: land and quit",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.display.font_scale,
        config.display.text_color_bgr,
        2,
        cv2.LINE_AA,
    )
    y += config.display.line_height
def main(auto_takeoff_override: bool | None = None) -> None:
    config = load_config()
    if auto_takeoff_override is not None:
        config.tello.auto_takeoff = auto_takeoff_override

    loaded = load_cifar10_model(
        weights_path=config.model.weights_path,
        image_size=config.model.image_size,
        num_classes=config.model.num_classes,
        architecture_type=config.model.architecture.type,
        depth=config.model.architecture.depth,
    )

    camera = TelloCamera(timeout_seconds=config.tello.command_timeout_seconds)
    prediction = None
    battery_text = "Battery: unknown"
    battery_level = None
    frame_count = 0
    total_frames = 0
    fps = 0.0
    last_fps_time = time.perf_counter()
    should_land_on_exit = False
    exit_reason = "normal_shutdown"

    try:
        print(f"Loaded model from {loaded.source}: {config.model.weights_path}")
        camera.connect()
        if config.tello.show_battery_on_start:
            battery_level = camera.get_battery()
            battery_text = f"Battery: {battery_level}%"
            print(battery_text)

        camera.start_stream()
        print("Stream started.")
        print(f"Mode: {'takeoff' if config.tello.auto_takeoff else 'camera only'}")

        if config.tello.auto_takeoff:
            if battery_level is None:
                battery_level = camera.get_battery()
                battery_text = f"Battery: {battery_level}%"

            if battery_level < config.tello.minimum_battery_for_takeoff:
                exit_reason = "startup_battery_check_failed"
                raise RuntimeError(
                    "Battery too low for auto takeoff: "
                    f"{battery_level}% < {config.tello.minimum_battery_for_takeoff}%"
                )

            print("Taking off...")
            camera.takeoff()
            should_land_on_exit = config.tello.land_on_exit
            print("Drone is hovering. Press 'q' to land and quit.")
        else:
            print("Camera-only mode. Press 'q' to quit.")

        while True:
            frame = camera.get_frame()
            if frame is None:
                continue

            frame_count += 1
            total_frames += 1
            now = time.perf_counter()
            elapsed = now - last_fps_time
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                last_fps_time = now

            if total_frames % config.inference.prediction_every_n_frames == 0:
                batch = preprocess_frame(
                    frame_bgr=frame,
                    image_size=config.model.image_size,
                    mode=config.model.preprocessing.mode,
                )
                prediction = predict_top_k(
                    model=loaded.model,
                    batch=batch,
                    class_names=config.inference.class_names,
                    top_k=config.inference.top_k,
                )

            display_frame = frame.copy()
            _draw_prediction_overlay(display_frame, prediction, fps, battery_text, config)
            cv2.imshow(config.display.window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                exit_reason = "user_pressed_q"
                break
    except Exception as exc:
        if exit_reason == "normal_shutdown":
            exit_reason = f"exception: {exc}"
        print(f"Shutdown reason: {exit_reason}")
        print("Traceback:")
        print(traceback.format_exc())
        raise
    finally:
        print(f"Shutdown reason: {exit_reason}")
        if should_land_on_exit:
            try:
                print(f"Landing because: {exit_reason}")
                camera.land()
            except Exception as exc:
                print(f"Landing failed: {exc}")
        camera.close()
        cv2.destroyAllWindows()
