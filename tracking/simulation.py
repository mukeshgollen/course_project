"""Closed-loop drone tracking of an enemy UGV in the obstacle world.

The UGV follows its policy, the drone fuses IMU, GPS and body-frame vision in a
joint factor graph, and its controller follows the UGV from those estimates.
"""
from dataclasses import asdict
import json
import numpy as np
from tracking.tracking_environment import TrackingConfig, ObstacleWorld, EnemyMotion
from tracking.ugv_estimator import UGVEstimator
from tracking.drone_controller import DroneController


def simulate(policy, cfg=None, seed=7, sensor_seed=None):
    """Run one episode and return truth, measurements, estimates and covariances.

    `seed` fixes the UGV trajectory and, by default, the sensor noise.
    `sensor_seed` redraws the sensor noise while keeping the UGV trajectory.
    """
    cfg = cfg or TrackingConfig()
    world = ObstacleWorld(cfg.ugv_radius)
    enemy = EnemyMotion(world, cfg, policy, seed)
    # Sensor RNG is independent of random policy decisions.
    rng = np.random.default_rng(seed+10000 if sensor_seed is None else sensor_seed)
    n = cfg.steps(cfg.duration)+1
    time = np.arange(n)*cfg.dt
    ground, drone = np.zeros((n, 6)), np.zeros((n, 6))
    ground[0] = enemy.state
    drone[0, :2] = ground[0, :2]
    drone[0, 4:] = rng.normal(0, cfg.initial_bias_sigma, 2)
    gps, vision = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    gps[0] = drone[0, :2]+rng.normal(0, cfg.gps_sigma, 2)
    vision[0] = ground[0, :2]-drone[0, :2]+rng.normal(0, cfg.vision_sigma, 2)
    estimator = UGVEstimator(gps[0], vision[0], dt=cfg.dt,
        gps_sigma=cfg.gps_sigma, imu_sigma=cfg.imu_sigma,
        vision_sigma=cfg.vision_sigma, bias_sigma=cfg.initial_bias_sigma,
        bias_walk=cfg.bias_walk, acceleration_walk=cfg.acceleration_walk)
    controller = DroneController()
    ugv_est, drone_est = np.zeros_like(ground), np.zeros_like(drone)
    ugv_cov, drone_cov = np.zeros((n, 6, 6)), np.zeros((n, 2, 2))
    ugv_est[0], drone_est[0] = estimator.ugv, estimator.x
    ugv_cov[0], drone_cov[0] = estimator.ugv_covariance, estimator.covariance[:2, :2]
    commands, imu = np.zeros((n-1, 2)), np.zeros((n-1, 2))
    for k in range(1, n):
        # Neither policy, obstacle route nor ground truth enters this controller.
        a = controller.command(estimator.position, estimator.velocity,
                               estimator.ugv[:2], estimator.ugv[2:4], estimator.ugv[4:])
        commands[k-1] = a
        ground[k] = enemy.step()
        drone[k, :2] = drone[k-1, :2]+cfg.dt*drone[k-1, 2:4]+0.5*cfg.dt**2*a
        drone[k, 2:4] = drone[k-1, 2:4]+cfg.dt*a
        bias = drone[k-1, 4:]
        drone[k, 4:] = bias+rng.normal(0, cfg.bias_walk*np.sqrt(cfg.dt), 2)
        imu[k-1] = a+bias+rng.normal(0, cfg.imu_sigma, 2)
        gps_sample, vision_sample = None, None
        if k % cfg.every(cfg.gps_hz) == 0:
            gps[k] = drone[k, :2]+rng.normal(0, cfg.gps_sigma, 2)
            gps_sample = gps[k]
        if k % cfg.every(cfg.vision_hz) == 0:
            vision[k] = ground[k, :2]-drone[k, :2]+rng.normal(0, cfg.vision_sigma, 2)
            vision_sample = vision[k]
        ugv_est[k] = estimator.step(imu[k-1], gps_sample, vision_sample)
        drone_est[k] = estimator.x
        ugv_cov[k], drone_cov[k] = estimator.ugv_covariance, estimator.covariance[:2, :2]
    return dict(time=time, ugv_true=ground, drone_true=drone,
                ugv_est=ugv_est, drone_est=drone_est, gps=gps, vision=vision,
                ugv_state_cov=ugv_cov, ugv_position_cov=ugv_cov[:, :2, :2],
                drone_position_cov=drone_cov,
                imu=imu, commands=commands, obstacles=world.obstacles,
                policy=np.array(policy), config=np.array(json.dumps(asdict(cfg))))
