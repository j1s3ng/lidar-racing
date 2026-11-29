"""Slower physical traffic following the reference's right-hand lane.

Initial spawn is set only by the world. Steering, throttle and brakes drive all
subsequent motion through the same tire/rigid-body physics as the ego car.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))

import numpy as np
from vehicle import Car
from race_lidar.hotlap_driver import RacingReference,ProgressTracker,PurePursuit,longitudinal_control,wrap_angle


def state(node):
    position=np.asarray(node.getPosition(),float)
    rotation=np.asarray(node.getOrientation(),float).reshape(3,3)
    velocity=np.asarray(node.getVelocity(),float)
    yaw=math.atan2(rotation[1,0],rotation[0,0])
    speed=float(np.linalg.norm(velocity[:2]))
    forward=float(np.dot(velocity[:2],[math.cos(yaw),math.sin(yaw)]))
    return position,yaw,speed,forward


def main():
    driver=Car()
    node=driver.getSelf()
    if len(sys.argv)!=4:
        raise ValueError('Backmarker controllerArgs must be start_progress_m,lane_offset_m,speed_scale')
    start_progress,lane_offset,arg_scale=map(float,sys.argv[1:])
    scale=float(os.environ.get('RACE_BACKMARKER_SPEED_SCALE',arg_scale))
    if not np.isfinite([start_progress,lane_offset,scale]).all() or not 0<scale<=1 or abs(lane_offset)>5:
        raise ValueError('Invalid backmarker progress, lane offset or speed scale')
    reference_path=Path(os.environ.get('RACE_REFERENCE',ROOT/'.local/f1-reference/reference.npz'))
    reference=RacingReference.from_npz(reference_path,max_speed=60.,lateral_accel=6.,brake_decel=6.,acceleration=3.)
    tracker=ProgressTracker(reference)
    tracker.progress=start_progress
    pursuit=PurePursuit(wheelbase=float(driver.getWheelbase()),lookahead_seconds=.35,max_steer=.50)
    radius=float(driver.getRearWheelRadius())
    step_ms=int(driver.getBasicTimeStep())
    dt=step_ms/1000
    driver.setGear(1)
    driver.setThrottle(0)
    driver.setBrakeIntensity(1)
    for _ in range(max(1,round(1/dt))):
        if driver.step()==-1:return
    run=Path(os.environ.get('RACE_RECORDING',ROOT/'runs/backmarker-test/recording')).parent
    logs=run/'backmarkers';logs.mkdir(parents=True,exist_ok=True)
    vehicle_name=driver.getName()
    log=(logs/f'{vehicle_name}.jsonl').open('x')
    start_time=driver.getTime()
    position,yaw,speed,forward=state(node)
    progress=tracker.update(position,speed,dt)
    tick=0
    max_lane_error=0.
    status='simulation_closed'
    try:
        while True:
            _,reference_yaw,_,_=reference.sample(progress.progress_m)
            target=min(27.,scale*reference.minimum_speed(progress.progress_m,3.+speed*1.2))
            lane_error=progress.cross_track_m-lane_offset
            target*=float(np.clip(1-.07*abs(lane_error),.5,1.))
            if abs(wrap_angle(reference_yaw-yaw))>.4:target=min(target,10.)
            steer,_=pursuit.control(reference,progress.progress_m,position,yaw,speed,dt,lateral_offset=lane_offset)
            wheel_speed=max(0.,float(driver.getCurrentSpeed())/3.6)
            throttle,brake=longitudinal_control(target,max(0.,forward),wheel_speed,mass=880.,wheel_radius=radius,
                                              brake_coefficient=700.,max_accel=3.,max_decel=8.)
            if progress.distance_m>15 or abs(position[2])>3:
                throttle,brake=0.,1.
                status='left_reference_corridor_braking'
            driver.setSteeringAngle(-steer)
            driver.setThrottle(throttle)
            driver.setBrakeIntensity(brake)
            if driver.step()==-1:break
            position,yaw,speed,forward=state(node)
            if not np.isfinite(np.r_[position,yaw,speed,forward]).all():
                raise RuntimeError('Nonfinite backmarker physical state')
            progress=tracker.update(position,speed,dt)
            max_lane_error=max(max_lane_error,abs(progress.cross_track_m-lane_offset))
            tick+=1
            if tick%5==0:
                log.write(json.dumps({'time_s':driver.getTime()-start_time,'position_m':position.tolist(),
                                      'progress_m':progress.progress_m,'lane_offset_m':lane_offset,
                                      'lane_error_m':progress.cross_track_m-lane_offset,'speed_mps':speed,
                                      'target_speed_mps':target,'throttle':throttle,'brake':brake})+'\n')
                log.flush()
    finally:
        log.close()
        (logs/f'{vehicle_name}.summary.json').write_text(json.dumps({'name':vehicle_name,'status':status,
            'start_progress_m':start_progress,'final_progress_m':progress.progress_m,'lane_offset_m':lane_offset,
            'speed_scale':scale,'maximum_lane_error_m':max_lane_error,
            'motion':'wheel torque, tire contact and rigid-body integration; no scripted poses'},indent=2)+'\n')


if __name__=='__main__':
    main()
