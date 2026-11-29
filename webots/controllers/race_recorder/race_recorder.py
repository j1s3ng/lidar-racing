"""Synchronized rendered LiDAR/RGB, labels kept separate from detector inputs."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from controller import Supervisor
from race_lidar.baseline import detect
from race_lidar.io import write_frame
from race_lidar.remote import remote_detect


def pose(node, angle, radius=65):
    node.getField("translation").setSFVec3f([radius * math.cos(angle), radius * math.sin(angle), 0])
    node.getField("rotation").setSFRotation([0, 0, 1, angle + math.pi / 2])


def main():
    robot = Supervisor()
    step = int(robot.getBasicTimeStep())
    lidar = robot.getDevice("race_lidar")
    camera = robot.getDevice("race_camera")
    lidar.enable(step)
    lidar.enablePointCloud()
    camera.enable(step)
    keyboard = robot.getKeyboard()
    keyboard.enable(step)
    ego = robot.getSelf()
    opponents = [robot.getFromDef(f"OPPONENT_{i}") for i in range(3)]
    output = Path(os.environ.get("RACE_RECORDING", str(ROOT / "runs/webots/recording")))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.jsonl").exists():
        raise RuntimeError(f"Recording exists: {output}. Select a new output to preserve it.")
    limit = int(os.environ.get("RACE_FRAMES", "400"))
    endpoint = os.environ.get("RACE_DETECTOR_URL", "")
    angles = [0, .28, .66, 1.12]
    speeds = [18, 16, 18.5, 20]
    radius = 65.
    latencies = []
    started = time.perf_counter()
    predictions_file = (output.parent / "live_predictions.jsonl").open("x")
    print(f"Recording to {output}; W/S speed, A/D lane, Q finish. Detector: {'LAN' if endpoint else 'cluster'}", flush=True)
    try:
        for i in range(limit):
            pose(ego, angles[0], radius)
            for opponent, angle in zip(opponents, angles[1:]):
                pose(opponent, angle)
            if robot.step(step) == -1:
                break
            key = keyboard.getKey()
            if key == ord("Q"):
                break
            if key == ord("W"): speeds[0] = min(speeds[0] + .5, 35)
            if key == ord("S"): speeds[0] = max(speeds[0] - .5, 0)
            if key == ord("A"): radius = max(radius - .2, 60)
            if key == ord("D"): radius = min(radius + .2, 70)
            cloud = lidar.getPointCloud()
            xyz = np.asarray([(p.x, p.y, p.z + 1.55) for p in cloud], dtype=np.float32)
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            # Webots has geometric returns, no measured reflectance intensity.
            points = np.column_stack((xyz, np.ones(len(xyz), dtype=np.float32)))
            image = np.frombuffer(camera.getImage(), np.uint8).reshape(camera.getHeight(), camera.getWidth(), 4)
            image = image[:, :, [2, 1, 0]].copy()  # BGRA to RGB
            # Sensor data and labels refer to the same completed simulation step.
            origin = np.asarray(ego.getPosition())
            rot = np.asarray(ego.getOrientation()).reshape(3, 3)
            labels = []
            for opponent in opponents:
                center = rot.T @ (np.asarray(opponent.getPosition()) + [0, 0, .57] - origin)
                rel = rot.T @ np.asarray(opponent.getOrientation()).reshape(3, 3)
                labels.append({"center": center.tolist(), "size": [5., 2.2, 1.14],
                               "yaw": math.atan2(rel[1, 0], rel[0, 0])})
            fid = f"{i:06d}"
            write_frame(output, fid, points, round(robot.getTime() * 1e9), "webots_race_loop", labels, image,
                        source="webots_rendered_sensor")
            before = time.perf_counter()
            boxes = remote_detect(points, endpoint) if endpoint else detect(points)
            latencies.append(1000 * (time.perf_counter() - before))
            predictions_file.write(json.dumps({"frame_id": fid, "scene_id": "webots_race_loop",
                                               "timestamp_ns": round(robot.getTime()*1e9), "boxes": boxes}) + "\n")
            if i % 20 == 0:
                print(f"Frame {i}: {len(points)} returns, {len(boxes)} boxes, {latencies[-1]:.1f} ms", flush=True)
            for j in range(4): angles[j] += speeds[j] * step / 1000 / (radius if j == 0 else 65)
    finally:
        predictions_file.close()
    summary = {"source": "Webots R2025b nightly 2026-11-12", "frames": len(latencies),
               "wall_seconds": time.perf_counter()-started, "sensor_period_ms": step,
               "detector": "remote" if endpoint else "geometric_cluster_uncalibrated",
               "motion": "scripted kinematics; no vehicle dynamics benchmark",
               "intensity": "constant 1.0 placeholder, not physical reflectance",
               "lidar_to_ego_translation_m": [0, 0, 1.55],
               "camera_to_ego_translation_m": [1.6, 0, 1.2], "camera_horizontal_fov_rad": 1.4,
               "coordinate_frame": "ego_x_forward_y_left_z_up",
               "coordinate_origin": "ego_vehicle_reference_at_ground",
               "inference_median_ms": float(np.median(latencies)) if latencies else None,
               "inference_p95_ms": float(np.percentile(latencies, 95)) if latencies else None}
    (output / "sensor_metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    robot.simulationQuit(0)


if __name__ == "__main__":
    main()
