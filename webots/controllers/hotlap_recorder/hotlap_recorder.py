"""Physical Webots hot lap following the approximate public F1 position line.

The only pose placement is the world's initial spawn. Every subsequent position
comes from wheel torque, tire contact and Webots rigid-body integration.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from vehicle import Car
from race_lidar.hotlap_driver import (RacingReference, ProgressTracker, PurePursuit,
                                     longitudinal_control, wrap_angle, VisionTraffic, project_near)
from race_lidar.io import write_frame
from race_lidar.remote import remote_detect


def number(name, fallback):
    value = float(os.environ.get(name, fallback))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def pose_state(node):
    position = np.asarray(node.getPosition(), float)
    rotation = np.asarray(node.getOrientation(), float).reshape(3, 3)
    velocity = np.asarray(node.getVelocity(), float)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    speed = float(np.linalg.norm(velocity[:2]))
    forward_speed = float(np.dot(velocity[:2], [math.cos(yaw), math.sin(yaw)]))
    return position, rotation, yaw, speed, forward_speed


def draw_detection_boxes(draw, boxes, position, body_rotation, yaw, width, height):
    c,s = math.cos(yaw),math.sin(yaw)
    level = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    camera_rotation = level.T @ body_rotation
    camera_position = camera_rotation @ np.array([3.2,0,.85]) + [0,0,position[2]]
    focal = width/(2*math.tan(.7))
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for box in boxes:
        if box.get("score",0)<.35: continue
        length,box_width,box_height = box["size"]
        corners = np.array([[x*length/2,y*box_width/2,z*box_height/2] for z in [-1,1]
                            for x,y in [(1,1),(1,-1),(-1,-1),(-1,1)]])
        angle = box["yaw"]
        box_rotation = np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]])
        corners = (corners @ box_rotation.T + box["center"] - camera_position) @ camera_rotation
        pixels = np.full((8,2),np.nan)
        visible = corners[:,0]>.2
        pixels[visible,0] = (width-1)/2-focal*corners[visible,1]/corners[visible,0]
        pixels[visible,1] = (height-1)/2-focal*corners[visible,2]/corners[visible,0]
        for a,b in edges:
            if visible[a] and visible[b]: draw.line([tuple(pixels[a]),tuple(pixels[b])],fill=(50,235,255),width=2)


def footprint_overlap(position_a,yaw_a,position_b,yaw_b):
    """Conservative car-envelope overlap for audit only; never used by policy."""
    axes = [np.array([math.cos(yaw),math.sin(yaw)]) for yaw in [yaw_a,yaw_b]]
    all_axes = [axes[0],np.array([-axes[0][1],axes[0][0]]),axes[1],np.array([-axes[1][1],axes[1][0]])]
    separation = np.asarray(position_b)[:2]-np.asarray(position_a)[:2]
    for axis in all_axes:
        extent_a = 2.5*abs(np.dot(axis,all_axes[0]))+1.05*abs(np.dot(axis,all_axes[1]))
        extent_b = 2.5*abs(np.dot(axis,all_axes[2]))+1.05*abs(np.dot(axis,all_axes[3]))
        if abs(np.dot(separation,axis))>=extent_a+extent_b:return False
    return True


def hud(rgb, reference, position, elapsed, speed, target_speed, progress, throttle, brake, complete,
        *, boxes=(),body_rotation=None,yaw=0.,policy_active=False,lane_offset=0.,traffic=None,passes=0):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    if body_rotation is not None: draw_detection_boxes(draw,boxes,position,body_rotation,yaw,image.width,image.height)
    try: font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc",13)
    except OSError: font = ImageFont.load_default()
    draw.rectangle((0, 0, image.width, 73), fill=(8, 15, 25))
    minutes, seconds = divmod(elapsed, 60)
    draw.text((12, 6), f"YAS MARINA | {int(minutes)}:{seconds:06.3f} | {'LAP COMPLETE' if complete else 'HOT LAP'}",font=font,fill=(245, 247, 250))
    draw.text((12, 27), f"{speed*3.6:5.1f} km/h | target {target_speed*3.6:5.1f} | {min(progress/reference.length,1)*100:5.1f}%",font=font,fill=(100, 235, 220))
    draw.text((12,48),f"{'NEURAL DRIVER' if policy_active else 'REFERENCE DRIVER'} | lane {lane_offset:+.1f}m | tracks {len(traffic or [])} | passes {passes}",font=font,fill=(245,210,90))
    origin = np.array([image.width - 164, 85.])
    extent = np.ptp(reference.xy, axis=0)
    scale = min(148 / max(extent[0], 1), 100 / max(extent[1], 1))
    mini = (reference.xy - reference.xy.min(0)) * scale
    mini[:, 1] = 100 - mini[:, 1]
    mini += origin
    draw.rectangle((image.width-173, 78, image.width-7, 194), fill=(8, 15, 25))
    draw.line([tuple(point) for point in mini[::5]] + [tuple(mini[0])], fill=(80, 180, 135), width=2)
    current = (position[:2] - reference.xy.min(0)) * scale
    current[1] = 100 - current[1]
    current += origin
    draw.ellipse((current[0]-3,current[1]-3,current[0]+3,current[1]+3),fill=(255,220,70))
    for row in traffic or []:
        point = (np.asarray(row["position_m"])-reference.xy.min(0))*scale
        point[1] = 100-point[1]
        point += origin
        draw.ellipse((point[0]-2,point[1]-2,point[0]+2,point[1]+2),fill=(40,235,255))
    draw.rectangle((0, image.height-30, image.width, image.height), fill=(8,15,25))
    draw.text((10,image.height-22),"ML + LiDAR perception | physical tires" if policy_active else "Webots tire/vehicle physics | F1 reference",font=font,fill=(205,220,230))
    draw.rectangle((image.width-110,image.height-22,image.width-60,image.height-13),outline=(80,100,110))
    draw.rectangle((image.width-110,image.height-22,image.width-110+50*throttle,image.height-13),fill=(70,220,130))
    draw.rectangle((image.width-55,image.height-22,image.width-5,image.height-13),outline=(80,100,110))
    draw.rectangle((image.width-55,image.height-22,image.width-55+50*brake,image.height-13),fill=(240,70,70))
    return image


def main():
    driver = Car()
    car = driver.getSelf()
    physics_step_ms = int(driver.getBasicTimeStep())
    dt = physics_step_ms / 1000.
    sensor_period_ms = int(number("RACE_SENSOR_PERIOD_MS", 100))
    if sensor_period_ms % physics_step_ms:
        raise ValueError("Sensor period must be a multiple of the physics timestep")
    capture_stride = sensor_period_ms // physics_step_ms
    capture = os.environ.get("RACE_CAPTURE", "1") != "0"
    reference_path = Path(os.environ.get("RACE_REFERENCE", str(ROOT / ".local/f1-reference/reference.npz")))
    reference = RacingReference.from_npz(reference_path, max_speed=number("RACE_MAX_SPEED_MPS",60),
                   lateral_accel=number("RACE_LATERAL_ACCEL_MPS2",8), brake_decel=number("RACE_BRAKE_DECEL_MPS2",8),
                   acceleration=number("RACE_ACCEL_MPS2",5))
    output = Path(os.environ.get("RACE_RECORDING", str(ROOT / "runs/hotlap/recording")))
    output.mkdir(parents=True, exist_ok=True)
    run = output.parent
    if (output / "manifest.jsonl").exists() or (run / "control_trace.jsonl").exists():
        raise ValueError(f"Choose a fresh hot-lap output directory: {run}")
    endpoint = os.environ.get("RACE_DETECTOR_URL", "")
    maximum_seconds = number("RACE_HOTLAP_MAX_SECONDS",360)
    target_laps = int(number("RACE_HOTLAP_TARGET_LAPS",1))
    if target_laps < 1: raise ValueError("At least one lap must be requested")
    track_error_limit = number("RACE_MAX_TRACK_ERROR_M",6)
    braking_preview_seconds = number("RACE_BRAKING_PREVIEW_S",1.0)
    actuator_brake_decel = number("RACE_ACTUATOR_BRAKE_MPS2",max(8.,reference.brake_decel))
    wheelbase = float(driver.getWheelbase())
    wheel_radius = float(driver.getRearWheelRadius())
    try:
        brake_coefficient = float(car.getField("brakeCoefficient").getSFFloat())
    except (AttributeError,TypeError):
        brake_coefficient = 700.
    pursuit = PurePursuit(wheelbase=wheelbase,lookahead_seconds=number("RACE_LOOKAHEAD_SECONDS",.28),
                          max_steer=number("RACE_MAX_STEER_RAD",.50))
    tracker = ProgressTracker(reference)
    traffic = VisionTraffic(reference)
    driver_model_path = os.environ.get("RACE_DRIVER_MODEL","")
    learned = None
    if driver_model_path:
        from race_lidar.learned_driver import LearnedDriver
        learned = LearnedDriver.from_npz(driver_model_path)
    lane_rate = number("RACE_LANE_RATE_MPS",1.2)
    lane_offset,desired_lane_offset,learned_speed = 0.,0.,reference.max_speed
    latest_vision_frame = None
    latest_observation = {"front_distance_m":60.,"front_lateral_m":0.,"front_speed_mps":0.,
                          "left_clearance_m":10.,"right_clearance_m":10.,"confirmed_tracks":[],"lead_track_id":None}
    policy_decisions,vision_changed_actions,traffic_guard_steps = 0,0,0
    neural_brake_caps, lane_action_frames = 0,0
    evaluation_nodes = []
    evaluation_trackers = []
    for index in range(int(os.environ.get("RACE_BACKMARKERS","0"))):
        node = driver.getFromDef(f"BACKMARKER_{index}")
        if node is not None:
            evaluation_nodes.append(node)
            bm_xy = np.asarray(node.getPosition())[:2]
            # Evaluation may inspect every simulator car, including cars far
            # beyond perception range. Initialize its own global ordered tracker;
            # the ego-local vision projection is not valid for distant GT cars.
            nearest = int(np.argmin(np.linalg.norm(reference.xy-bm_xy,axis=1)))
            bm_tracker = ProgressTracker(reference)
            bm_tracker.progress = float(reference.s[nearest])
            evaluation_trackers.append(bm_tracker)
    evaluation_passed = set()
    evaluation_ahead = set()
    envelope_overlap_samples = 0
    min_evaluation_distance = float("inf")
    driver.setGear(1)
    driver.setThrottle(0)
    driver.setBrakeIntensity(1)
    lidar, camera, video = None, None, None
    if capture:
        import cv2
        lidar = driver.getDevice("race_lidar")
        camera = driver.getDevice("race_camera")
        lidar.enable(sensor_period_ms)
        lidar.enablePointCloud()
        camera.enable(sensor_period_ms)
        video = cv2.VideoWriter(str(run / "hotlap_onboard.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),
                                1000/sensor_period_ms,(camera.getWidth(),camera.getHeight()))
        if not video.isOpened(): raise RuntimeError("Could not open the onboard MP4 writer")
    # Settle suspension under gravity at the initial world spawn, without resetting
    # or moving the body to the desired trajectory after physics starts.
    for _ in range(max(1,int(round(1/dt)))):
        if driver.step() == -1: return
    start_simulation = driver.getTime()
    wall_started = time.perf_counter()
    elapsed, tick, frames = 0., 0, 0
    lap_time, finish_position = None, None
    reason, status = "time_limit", "incomplete"
    latencies, errors, speeds = [], [], []
    distance_driven = 0.
    maximum_roll = 0.
    position, rotation, yaw, speed, forward_speed = pose_state(car)
    previous_position = position.copy()
    progress = tracker.update(position,speed,dt)
    last_print = -1
    print(f"Physical hot lap: {reference.length:.1f} m, generic grip {reference.lateral_accel:.1f} m/s², "
          f"max {reference.max_speed*3.6:.0f} km/h, capture={capture}, detector={'remote' if endpoint else 'none'}",flush=True)
    predictions = (run / "live_predictions.jsonl").open("x")
    trace = (run / "control_trace.jsonl").open("x")
    policy_actions = (run / "policy_actions.jsonl").open("x")
    evaluation = (run / "traffic_evaluation.jsonl").open("x")
    failure = None
    throttle, brake, target_speed = 0., 1., 0.
    try:
        while elapsed < maximum_seconds:
            _, reference_yaw, target_speed, curvature = reference.sample(progress.progress_m)
            # The pointwise profile assumes immediate deceleration. Preview all
            # intervening apex samples to compensate for body-speed feedback lag.
            target_speed = reference.minimum_speed(progress.progress_m,3.+speed*braking_preview_seconds)
            feasible_speed = target_speed
            if learned is not None:
                if tick % capture_stride == 0:
                    latest_observation = traffic.observation(progress.progress_m,speed,driver.getTime())
                    state = {"progress_fraction":(progress.progress_m/reference.length)%1.,"body_speed_mps":speed,
                             "heading_error_rad":wrap_angle(reference_yaw-yaw),"cross_track_m":progress.cross_track_m,
                             "curvature_ahead":[reference.sample(progress.progress_m+d)[3] for d in (0,5,10,20,40,80,120)],
                             "last_target_offset_m":lane_offset,"reference_speed_mps":feasible_speed,
                             **{key:latest_observation[key] for key in ("front_distance_m","front_lateral_m","front_speed_mps","left_clearance_m","right_clearance_m")}}
                    raw_action = learned.predict(state)
                    neutral = {**state,"front_distance_m":60.,"front_lateral_m":0.,"front_speed_mps":speed,
                               "left_clearance_m":10.,"right_clearance_m":10.}
                    counterfactual = learned.predict(neutral)
                    learned_speed = float(np.clip(raw_action["target_speed_mps"],3.,reference.max_speed))
                    desired_lane_offset = float(np.clip(raw_action["target_offset_m"],-3.2,3.2))
                    model_delta = (abs(raw_action["target_speed_mps"]-counterfactual["target_speed_mps"])>.5 or
                                   abs(raw_action["target_offset_m"]-counterfactual["target_offset_m"])>.2)
                    if latest_observation["lead_track_id"] is not None and model_delta:vision_changed_actions+=1
                    if abs(desired_lane_offset)>.75:lane_action_frames+=1
                    policy_decisions += 1
                    policy_actions.write(json.dumps({"timestamp_ns":round(driver.getTime()*1e9),"vision_frame_id":latest_vision_frame,
                        "inputs":state,"raw_neural_action":raw_action,"no_traffic_counterfactual":counterfactual,
                        "vision_changed_neural_action":bool(model_delta and latest_observation["lead_track_id"] is not None),
                        "feasible_speed_cap_mps":feasible_speed,"requested_lane_m":desired_lane_offset,
                        "lead_track_id":latest_observation["lead_track_id"],"confirmed_tracks":latest_observation["confirmed_tracks"]},allow_nan=False)+"\n")
                lane_offset += float(np.clip(desired_lane_offset-lane_offset,-lane_rate*dt,lane_rate*dt))
                target_speed = min(learned_speed,feasible_speed)
                if learned_speed > feasible_speed:neural_brake_caps+=1
                # A measured-object gap guard is independent of simulator labels.
                gap = latest_observation["front_distance_m"]
                lead_speed = latest_observation["front_speed_mps"]
                lateral_gap = abs(latest_observation["front_lateral_m"]-lane_offset)
                closing = max(0,speed-lead_speed)
                if latest_observation["lead_track_id"] is not None and gap>0 and lateral_gap<2.3:
                    if gap < max(18.,8.+closing*closing/(2*actuator_brake_decel)):
                        guarded = max(0.,lead_speed+.35*(gap-9.))
                        if guarded < target_speed:
                            traffic_guard_steps += 1
                            target_speed = guarded
            # Recover line errors before demanding high lateral grip again.
            target_speed *= float(np.clip(1 - .06 * abs(progress.cross_track_m-lane_offset), .55,1.))
            if abs(wrap_angle(reference_yaw-yaw)) > .4:
                target_speed = min(target_speed,12.)
            steering_left, lookahead = pursuit.control(reference,progress.progress_m,position,yaw,speed,dt,lateral_offset=lane_offset)
            wheel_speed = max(0.,float(driver.getCurrentSpeed())/3.6)
            throttle, brake = longitudinal_control(target_speed,max(0.,forward_speed),wheel_speed,
                         mass=880.,wheel_radius=wheel_radius,brake_coefficient=brake_coefficient,
                         max_accel=reference.acceleration,max_decel=actuator_brake_decel)
            if lap_time is not None:
                throttle, brake = 0., .3
            # Webots steering is positive-right, unlike the path frame.
            driver.setSteeringAngle(-steering_left)
            driver.setThrottle(throttle)
            driver.setBrakeIntensity(brake)
            if driver.step() == -1:
                reason = "simulation_closed"
                break
            tick += 1
            elapsed = driver.getTime() - start_simulation
            position, rotation, yaw, speed, forward_speed = pose_state(car)
            if not np.isfinite(np.r_[position,rotation.ravel(),speed]).all():
                raise RuntimeError("Nonfinite physical vehicle state")
            distance_driven += float(np.linalg.norm(position[:2]-previous_position[:2]))
            previous_position = position.copy()
            progress = tracker.update(position,speed,dt)
            roll = math.atan2(rotation[2,1],rotation[2,2])
            maximum_roll = max(maximum_roll,abs(roll))
            if lap_time is None:
                errors.append(abs(progress.cross_track_m))
                speeds.append(speed)
            if progress.distance_m > 25 or abs(roll) > 1.0 or position[2] > 3:
                status, reason = "failed", "vehicle_left_reference_corridor_or_rolled"
                break
            if lap_time is None and progress.progress_m >= reference.length*target_laps:
                finish_distance = float(np.linalg.norm(position[:2]-reference.xy[0]))
                finish_heading = abs(wrap_angle(yaw-reference.heading[0]))
                if finish_distance < 8 and finish_heading < .8 and elapsed > 10:
                    lap_time, finish_position = elapsed, position.tolist()
                    status = "completed" if max(errors,default=0) <= track_error_limit else "completed_with_track_limit_violations"
                    reason = "crossed_finish_after_full_ordered_path"
                    print(f"FINISH: {lap_time:.3f} s, path {progress.progress_m:.1f}/{reference.length:.1f} m, "
                          f"max line error {max(errors):.2f} m",flush=True)
            row = {"time_s":elapsed,"simulation_time_s":driver.getTime(),"timestamp_ns":round(driver.getTime()*1e9),
                   "position_m":position.tolist(),"yaw_rad":yaw,"speed_mps":speed,"forward_speed_mps":forward_speed,
                   "wheel_speed_mps":wheel_speed,"target_speed_mps":target_speed,"progress_m":progress.progress_m,
                   "cross_track_error_m":progress.cross_track_m,"reference_distance_m":progress.distance_m,
                   "steering_left_rad":steering_left,"webots_steering_rad":-steering_left,
                   "throttle":throttle,"brake":brake,"roll_rad":roll,"reference_curvature_inv_m":curvature}
            row.update(neural_driver=learned is not None,neural_target_speed_mps=learned_speed if learned else None,
                       target_lane_offset_m=lane_offset,raw_neural_lane_offset_m=desired_lane_offset if learned else None,
                       confirmed_vision_tracks=len(latest_observation["confirmed_tracks"]),vision_passes=traffic.pass_count)
            trace.write(json.dumps(row,allow_nan=False)+"\n")
            # Ground-truth traffic is confined to logging/evaluation. Neither this
            # list nor these node poses are passed to the neural policy or guards.
            gt_labels,eval_rows = [],[]
            c,s = math.cos(yaw),math.sin(yaw)
            level_rotation = np.array([[c,-s,0],[s,c,0],[0,0,1]])
            ego_center = position[:2]+rotation[:2,:2]@np.array([1.6,0])
            for index,node in enumerate(evaluation_nodes):
                bm_position,bm_rotation,bm_yaw,bm_speed,_ = pose_state(node)
                center_world = bm_position+bm_rotation@np.array([1.6,0,.2])
                ego_origin = np.array([position[0],position[1],0.])
                center = level_rotation.T@(center_world-ego_origin)
                gt_labels.append({"center":center.tolist(),"size":[5.,2.1,1.1],"yaw":wrap_angle(bm_yaw-yaw)})
                bm_progress = evaluation_trackers[index].update(bm_position,bm_speed,dt)
                relative = bm_progress.progress_m-progress.progress_m
                if 0<relative<90:evaluation_ahead.add(index)
                if index in evaluation_ahead and relative < -12:evaluation_passed.add(index)
                distance = float(np.linalg.norm(center_world[:2]-ego_center))
                min_evaluation_distance = min(min_evaluation_distance,distance)
                overlap = footprint_overlap(ego_center,yaw,center_world[:2],bm_yaw)
                if overlap:envelope_overlap_samples += 1
                eval_rows.append({"backmarker_index":index,"relative_progress_m":relative,"track_lateral_m":bm_progress.cross_track_m,
                                  "speed_mps":bm_speed,"center_distance_m":distance,"conservative_envelope_overlap":overlap})
            if evaluation_nodes and tick%capture_stride==0:
                evaluation.write(json.dumps({"timestamp_ns":round(driver.getTime()*1e9),"backmarkers":eval_rows},allow_nan=False)+"\n")
            if capture and tick % capture_stride == 0:
                raw = np.asarray([(p.x,p.y,p.z) for p in lidar.getPointCloud()],np.float32)
                raw = raw[np.isfinite(raw).all(axis=1)]
                c,s = math.cos(yaw),math.sin(yaw)
                level_rotation = np.array([[c,-s,0],[s,c,0],[0,0,1]])
                body_to_ground = level_rotation.T @ rotation
                xyz = (raw + [1.6,0,1.2]) @ body_to_ground.T + [0,0,position[2]]
                points = np.column_stack((xyz,np.ones(len(xyz),np.float32))).astype(np.float32)
                rgb = np.frombuffer(camera.getImage(),np.uint8).reshape(camera.getHeight(),camera.getWidth(),4)[:,:,[2,1,0]].copy()
                fid = f"{frames:06d}"
                timestamp = round(driver.getTime()*1e9)
                write_frame(output,fid,points,timestamp,"hotlap_yas_marina",gt_labels,rgb,source="webots_physical_hotlap")
                if endpoint:
                    before = time.perf_counter()
                    boxes = remote_detect(points,endpoint,timeout=60)
                    latency = (time.perf_counter()-before)*1000
                    latencies.append(latency)
                else:
                    boxes, latency = [], None
                traffic.update(boxes,position,yaw,progress.progress_m,driver.getTime())
                latest_vision_frame = fid
                predictions.write(json.dumps({"frame_id":fid,"scene_id":"hotlap_yas_marina","timestamp_ns":timestamp,
                                               "inference_ms":latency,"boxes":boxes},allow_nan=False)+"\n")
                frame_image = hud(rgb,reference,position,lap_time if lap_time is not None else elapsed,
                                  speed,target_speed,progress.progress_m,throttle,brake,lap_time is not None,
                                  boxes=boxes,body_rotation=rotation,yaw=yaw,policy_active=learned is not None,
                                  lane_offset=lane_offset,traffic=latest_observation["confirmed_tracks"],passes=traffic.pass_count)
                video.write(cv2.cvtColor(np.asarray(frame_image),cv2.COLOR_RGB2BGR))
                if frames % 100 == 0: frame_image.save(run/f"onboard_{frames:06d}.jpg",quality=90)
                frames += 1
                trace.flush()
                predictions.flush()
                policy_actions.flush()
                evaluation.flush()
            if int(elapsed)//5 != last_print:
                last_print = int(elapsed)//5
                print(f"{elapsed:6.1f}s | {100*progress.progress_m/reference.length:5.1f}% | "
                      f"{speed*3.6:5.1f}/{target_speed*3.6:5.1f} km/h | line error {progress.cross_track_m:+.2f} m",flush=True)
            if lap_time is not None and elapsed >= lap_time+1:
                break
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        status, reason = "failed", "controller_exception"
        print(failure,flush=True)
    finally:
        driver.setThrottle(0)
        driver.setBrakeIntensity(1)
        predictions.close()
        trace.close()
        policy_actions.close()
        evaluation.close()
        if video is not None: video.release()
    summary = {"status":status,"reason":reason,"lap_complete":lap_time is not None,
               "valid_lap":status=="completed","lap_time_s":lap_time,"elapsed_simulation_s":elapsed,
               "lap_start_simulation_time_s":start_simulation,"wall_seconds":time.perf_counter()-wall_started,
               "reference_length_m":reference.length,"ordered_progress_m":progress.progress_m,
               "physical_distance_driven_m":distance_driven,"target_laps":target_laps,
               "maximum_reference_error_m":max(errors,default=0.),"track_error_limit_m":track_error_limit,
               "maximum_speed_kph":max(speeds,default=0.)*3.6,"maximum_roll_rad":maximum_roll,
               "finish_position_m":finish_position,"frames":frames,"physics_steps":tick,"physics_step_ms":physics_step_ms,
               "sensor_period_ms":sensor_period_ms,"capture":capture,"detector":"remote" if endpoint and capture else "none",
               "inference_median_ms":float(np.median(latencies)) if latencies else None,
               "inference_p95_ms":float(np.percentile(latencies,95)) if latencies else None,
               "vehicle_model":"Webots Car rigid-body/wheel/tire contact physics, electric engine torque mode",
               "tires":"generic Webots VehicleWheel with configured contact friction; not calibrated F1 tires",
               "wheelbase_m":wheelbase,"wheel_radius_m":wheel_radius,"brake_coefficient":brake_coefficient,
               "max_speed_mps":reference.max_speed,"lateral_accel_budget_mps2":reference.lateral_accel,
               "longitudinal_accel_budget_mps2":reference.acceleration,"braking_budget_mps2":reference.brake_decel,
               "braking_preview_seconds":braking_preview_seconds,"actuator_braking_budget_mps2":actuator_brake_decel,
               "reference_sha256":hashlib.sha256(reference_path.read_bytes()).hexdigest(),
               "reference_quality":"approximate public F1 timing position line, spatially smoothed before tracking",
               "position_resets_after_spawn":0,"failure":failure}
    summary.update(neural_driver_used=learned is not None,neural_driver_checkpoint_sha256=learned.checkpoint_sha256 if learned else None,
                   policy_decisions=policy_decisions,vision_changed_neural_actions=vision_changed_actions,
                   neural_lane_action_frames=lane_action_frames,feasibility_cap_control_steps=neural_brake_caps,
                   traffic_gap_guard_steps=traffic_guard_steps,vision_encounters=traffic.encounter_count,
                   vision_passes=traffic.pass_count,evaluation_backmarkers=len(evaluation_nodes),
                   evaluation_passed_backmarkers=len(evaluation_passed),conservative_envelope_overlap_samples=envelope_overlap_samples,
                   minimum_ground_truth_center_distance_m=min_evaluation_distance if evaluation_nodes else None,
                   perception_control_source="VoxelNeXt boxes confirmed across frames; no simulator traffic poses in policy/guards")
    (run/"lap_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    metadata = {**summary,"source":"Webots physical hot lap","coordinate_frame":"ego_x_forward_y_left_z_up",
                "coordinate_origin":"rear_axle_XY_at_ground","intensity":"constant 1.0 placeholder",
                "lidar_to_ego_nominal_translation_m":[1.6,0,1.55],"camera_to_ego_nominal_translation_m":[3.2,0,1.2],
                "camera_horizontal_fov_rad":1.4,"extrinsic_note":"roll/pitch/bodyheight from control_trace transform each LiDAR frame to level ego ground axes"}
    (output/"sensor_metadata.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    driver.simulationQuit(0 if status=="completed" else 2)


if __name__ == "__main__":
    main()
