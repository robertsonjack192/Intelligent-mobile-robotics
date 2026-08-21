"""
Copyright (c) 2026 The uos_feeg6043_build Authors.
Authors: Blair Thornton, Sam Fenton, Miquel Massot

Rewritten with Particle Path SLAM pose estimation.
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from drivers.aruco_udp_driver import ArUcoUDPDriver
from math_feeg6043 import Vector, l2m, Inverse, HomogeneousTransformation
from model_feeg6043 import ActuatorConfiguration, RangeAngleKinematics, TrajectoryGenerate, feedback_control, ParticlePathSLAM
from zeroros import Publisher, Subscriber
from zeroros.datalogger import DataLogger
from zeroros.messages import Header, PoseStamped, Quaternion, RBLaserScan, Vector3Stamped
from zeroros.rate import Rate
import csv

class LaptopPilot:
    def __init__(self, simulation):
        aruco_params = {
            "port": 50001,
            "marker_id": 24,
        }
        self.robot_ip = "192.168.90.1"

        self.sim_time_offset = 0.0
        self.sim_init = False
        self.simulation = simulation
        self.spread_log = [] ################################ NADIA

        if self.simulation:
            aruco_params = {"port": 50000, "marker_id": 0}
            self.robot_ip = "127.0.0.1"
            self.sim_init = True

            filename_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            log_dir = Path("logs")
            self.logdir = log_dir
            self.fnametime = filename_time
            log_dir.mkdir(parents=True, exist_ok=True)
            self.groundtruth_log = log_dir / f"{filename_time}_pseudo_aruco.csv"
            with self.groundtruth_log.open("w") as f:
                f.write(
                    "epoch [s],elapsed [s],x [m],y [m],z [m],"
                    "roll [deg],pitch [deg],yaw [deg],broadcast\n"
                )

        self.broadcast = None
        self.pending_groundtruth = None
        self.stop_flag = False

        print("Connecting to robot with IP", self.robot_ip)
        self.aruco_driver = ArUcoUDPDriver(aruco_params, parent=self)

        self.northings_path = [
            0.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 0.0,
        ]
        self.eastings_path = [
            0.0, 0.0, 1.0, 1.0,
            0.0, 0.0, 1.0, 1.0,
            0.0, 0.0, 1.0, 1.0,
            0.0, 0.0, 1.0, 1.0,
        ]
        self.relative_path = True
        self.velocity = 0.1
        self.acceleration = 0.1 / 3.0
        self.turning_radius = 0.15
        self.initialise_pose = True

        self.tau_s = 5.0
        self.L = 0.75
        self.v_max = 0.4
        self.w_max = 0.2 * np.pi
        self.initialise_control = True

        self.est_pose_northings_m = None
        self.est_pose_eastings_m = None
        self.est_pose_yaw_rad = None

        self.measured_pose_timestamp_s = None
        self.measured_pose_northings_m = None
        self.measured_pose_eastings_m = None
        self.measured_pose_yaw_rad = None

        self.cmd_wheelrate_right = None
        self.cmd_wheelrate_left = None
        self.measured_wheelrate_right = None
        self.measured_wheelrate_left = None

        self.lidar_xb = 0.0
        self.lidar_yb = 0.1
        self.lidar = RangeAngleKinematics(self.lidar_xb, self.lidar_yb)
        self.lidar_timestamp_s = None
        self.lidar_data = None
        self.last_lidar_scan_rb = None
        self.last_lidar_scan_std = None
        self.last_lidar_update_stamp = None
        self.corners = []

        self.wheel_distance = 0.08
        self.wheel_radius = 0.075
        self.ddrive = ActuatorConfiguration(self.wheel_distance, self.wheel_radius)
        
        """
        Testing order unless suggested otherwise by seb
        
        - these tune localisation
        1. aux noise - set this then move on, we can get actual noise values in the lab
        2. neff threshold - important but dont do large changes / stay within a reasonable threshold around 50
        3. position std - important aswell, but a noise param so dont spend long on it (we can find a proper value in lab)
        4. jitter - very important, but again be reasonable with values otherwise its just random
        5. num particles (shouldnt change much, but try some stuff out to show what it does)
        
        - not gonna say they dont tune localisation because they kinda do but mainly for landmark stuff which isnt set up
        - high key dont do these right now its not worth it
        1. sigma_range 
        2. sigma_bearing
        3. length_scale
        4. map_std
        """

        self.num_particles = 80 # The number of particles | increase for greater accuracy but more expensive | shouldnt need more than 80
        self.ppslam_position_std = 0.2 # radius around the pose assumed at resampling | increase means less beleif in aruc0 | unit is meters so 0.25 is 25cm
        self.ppslam_jitter = 0.03 # When resampled each particle is moved somewhere within a circle of this radius | increase means more options checked but also too high could lose the accurate localisation
        self.ppslam_aux_noise = [np.deg2rad(1.0), 0.01, np.deg2rad(0.5)] # motion model noise [gamma, velocity, angular velocity] | probably should start with values we already have and in report we could talk about how we were wrong / how they have changed in the new model or something
        self.ppslam_neff_threshold = 0.7 # the percentage of particles with acceptable weights (not 100% on how its computed) required to prevent resampling | 0.5 is 50% | if 40% of particles were " effective " (good weight) then resampling occurs | greater than 0.8 and the whole thing is unlikley to work because its just random | need to resample so local optimas due to noise params and stuff dont ruing everything
        self.ppslam_map_std = 0.2 # faith in particles? faith in map? im really unsure about this one | i have written how bad a particle can be before significant reduction in weighting but that seems wrong | small number so maybe not of much effect | do some testing to figure out what it does perhaps?
        self.ppslam_length_scale = np.deg2rad(10.0) # within this value beams have good correlation | if 10 deg from other beam probably part of the same landmark if not its unlikley they are correlated
        self.ppslam_obs_sigma_range = 0.03 # range noise for each lidar beam
        self.ppslam_obs_sigma_bearing = np.deg2rad(2.0) # bearing noise for each lidar beam
        self.ppslam = None

        self.datalog = DataLogger(log_dir="logs")
        self.wheel_speed_pub = Publisher("/wheel_speeds_cmd", Vector3Stamped, ip=self.robot_ip)
        self.true_wheel_speed_sub = Subscriber(
            "/true_wheel_speeds", Vector3Stamped, self.true_wheel_speeds_callback, ip=self.robot_ip
        )
        self.lidar_sub = Subscriber("/lidar", RBLaserScan, self.lidar_callback, ip=self.robot_ip)
        self.groundtruth_sub = Subscriber(
            "/groundtruth", PoseStamped, self.groundtruth_callback, ip=self.robot_ip
        )
        
        # Lines below added to log parameters. Appends to a csv file created for that day.
        self.param_log = log_dir / f"{filename_time[:9]}_params.csv"
        if not self.param_log.is_file():
            with self.param_log.open("w") as f:
                f.write(
                    "timestamp,aux_noise_g,aux_noise_v,aux_noise_w,neff_threshold,pos_std,jitter,n_particles,sigma_range,sigma_bearing,len_scale,map_std\n"
                )
        with self.param_log.open("a") as f:
            f.write(
                f"{filename_time},{np.rad2deg(self.ppslam_aux_noise[0]):.3f},{self.ppslam_aux_noise[1]:.3f},{np.rad2deg(self.ppslam_aux_noise[2]):.3f},{self.ppslam_neff_threshold:.3f},{self.ppslam_position_std:.3f},{self.ppslam_jitter:.3f},{self.num_particles},{self.ppslam_obs_sigma_range:.3f},{np.rad2deg(self.ppslam_obs_sigma_bearing):.3f},{np.rad2deg(self.ppslam_length_scale):.3f},{self.ppslam_map_std:.3f}\n"
            )

    def init_ppslam(self, northings, eastings, yaw):
        p0 = Vector(3)
        p0[0] = northings
        p0[1] = eastings
        p0[2] = yaw
        self.ppslam = ParticlePathSLAM(
            self.num_particles,
            self.lidar,
            p=p0,
            position_std=self.ppslam_position_std,
            jitter=self.ppslam_jitter,
            auxilliary_noise=self.ppslam_aux_noise,
            neff_resample_threshold=self.ppslam_neff_threshold,
        )
        self.last_lidar_update_stamp = None

    def ppslam_predict(self, u, dt):
        if self.ppslam is None:
            return
        self.ppslam.predict(u, dt)

    def ppslam_update_from_lidar(self):
        if self.ppslam is None:
            return
        if self.last_lidar_scan_rb is None or len(self.last_lidar_scan_rb) == 0:
            return
        if self.last_lidar_update_stamp == self.lidar_timestamp_s:
            return
        self.ppslam.observation_update(
            self.last_lidar_scan_rb,
            self.last_lidar_scan_std,
            map_std=self.ppslam_map_std,
            length_scale=self.ppslam_length_scale,
            resampling_flag=True,
            show_plot=False,
        )
        self.last_lidar_update_stamp = self.lidar_timestamp_s

    def ppslam_pose(self):
        if self.ppslam is None:
            return None
        kde_pose, kde_std = self.ppslam.kde_pose(sigma=0.1) ## is this something that needs tuning?
        #print(kde_std)
        if kde_pose is None:
            return None
        kde_std_msg = Vector3Stamped() #################
        kde_std_msg.vector.x = kde_std[0][0] ##################################
        kde_std_msg.vector.y = kde_std[1][0] ##################################
        self.datalog.log(kde_std_msg, topic_name="/kde_std") #############################
        return kde_pose

    def stopcommand(self):
        print("Wheels stopping")
        r = Rate(10.0)
        self.stop_flag = True
        stop_msg = Vector3Stamped()
        for _ in range(10):
            stop_msg.vector.x = 0.0
            stop_msg.vector.y = 0.0
            self.wheel_speed_pub.publish(stop_msg)
            r.sleep()
        self.lidar_sub.stop()
        self.true_wheel_speed_sub.stop()
        print("Data saved in ", self.datalog.filename)
        if self.spread_log:
            with open(self.logdir/f"{self.fnametime}_spread_log.csv", 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.spread_log[0].keys())
                writer.writeheader()
                writer.writerows(self.spread_log)
            print("Spread log saved to logs/spread_log.csv")

    def true_wheel_speeds_callback(self, msg):
        print("Received sensed wheel speeds: R=", msg.vector.x, ", L=", msg.vector.y)
        self.measured_wheelrate_right = msg.vector.x
        self.measured_wheelrate_left = msg.vector.y
        self.datalog.log(msg, topic_name="/true_wheel_speeds")

    def lidar_callback(self, msg):
        print("Received lidar message", msg.header.seq)
        if self.sim_init:
            self.sim_time_offset = datetime.utcnow().timestamp() - msg.header.stamp
            self.sim_init = False

        msg.header.stamp += self.sim_time_offset
        self.lidar_timestamp_s = msg.header.stamp

        ranges = np.asarray(msg.ranges, dtype=float)
        angles = np.asarray(msg.angles, dtype=float)
        if len(ranges) == 0:
            self.last_lidar_scan_rb = np.empty((0, 2))
            self.last_lidar_scan_std = np.empty((0, 2))
            self.lidar_data = np.empty((0, 2))
            self.datalog.log(msg, topic_name="/lidar")
            return

        scan_rb = np.column_stack((ranges, angles))
        valid = ~np.isnan(scan_rb).any(axis=1)
        valid &= scan_rb[:, 0] >= self.lidar.distance_range[0]
        valid &= scan_rb[:, 0] <= self.lidar.distance_range[1]
        valid &= np.abs(scan_rb[:, 1]) <= 0.5 * self.lidar.scan_fov
        self.last_lidar_scan_rb = scan_rb[valid]

        self.last_lidar_scan_std = np.zeros_like(self.last_lidar_scan_rb)
        if len(self.last_lidar_scan_std) > 0:
            self.last_lidar_scan_std[:, 0] = self.ppslam_obs_sigma_range
            self.last_lidar_scan_std[:, 1] = self.ppslam_obs_sigma_bearing

        if self.est_pose_northings_m is None or self.est_pose_eastings_m is None or self.est_pose_yaw_rad is None:
            self.lidar_data = None
            self.datalog.log(msg, topic_name="/lidar")
            return

        p_eb = Vector(3)
        p_eb[0] = self.est_pose_northings_m
        p_eb[1] = self.est_pose_eastings_m
        p_eb[2] = self.est_pose_yaw_rad

        self.lidar_data = np.zeros((len(self.last_lidar_scan_rb), 2))
        z_lm = Vector(2)
        for i in range(len(self.last_lidar_scan_rb)):
            z_lm[0] = self.last_lidar_scan_rb[i, 0]
            z_lm[1] = self.last_lidar_scan_rb[i, 1]
            t_em = self.lidar.rangeangle_to_loc(p_eb, z_lm)
            self.lidar_data[i, 0] = t_em[0]
            self.lidar_data[i, 1] = t_em[1]

        self.lidar_data = self.lidar_data[~np.isnan(self.lidar_data).any(axis=1)]
        self.datalog.log(msg, topic_name="/lidar")

    def groundtruth_callback(self, msg):
        t = msg.header.stamp
        n = msg.pose.position.x
        e = msg.pose.position.y
        d = msg.pose.position.z
        q = [
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        ]
        r = R.from_quat(q)
        roll, pitch, yaw = r.as_euler("xyz", degrees=True)
        yaw = np.mod(yaw, 360.0)

        if self.pending_groundtruth is not None:
            t_prev, n_prev, e_prev, d_prev, roll_prev, pitch_prev, yaw_prev = self.pending_groundtruth
            is_broadcast_prev = t_prev == self.broadcast
            with self.groundtruth_log.open("a") as f:
                f.write(
                    f"{t_prev},{t_prev - self.start_time},{n_prev},{e_prev},{d_prev},"
                    f"{roll_prev},{pitch_prev},{yaw_prev},{is_broadcast_prev}\n"
                )

        self.pending_groundtruth = (t, n, e, d, roll, pitch, yaw)

    def pose_parse(self, msg, aruco=False):
        time_stamp = msg[0]
        if aruco:
            if self.sim_init:
                self.sim_time_offset = datetime.utcnow().timestamp() - msg[0]
                self.sim_init = False
            print("Received position update from", datetime.utcnow().timestamp() - msg[0], "seconds ago")

        pose_msg = PoseStamped()
        pose_msg.header = Header()
        pose_msg.header.stamp = time_stamp
        pose_msg.pose.position.x = msg[1]
        pose_msg.pose.position.y = msg[2]
        pose_msg.pose.position.z = 0.0

        quat = Quaternion()
        if (self.simulation is False) and aruco:
            quat.from_euler(0.0, 0.0, np.deg2rad(msg[6]))
        else:
            quat.from_euler(0.0, 0.0, msg[6])
        pose_msg.pose.orientation = quat
        return pose_msg

    def generate_trajectory(self):
        if self.relative_path:
            for i in range(len(self.northings_path)):
                self.northings_path[i] += self.est_pose_northings_m
                self.eastings_path[i] += self.est_pose_eastings_m

        C = l2m([self.northings_path, self.eastings_path])
        self.path = TrajectoryGenerate(C[:, 0], C[:, 1])
        self.path.path_to_trajectory(self.velocity, self.acceleration)
        self.path.turning_arcs(self.turning_radius)
        self.path.wp_id = 0

    def run(self, time_to_run=-1):
        self.start_time = datetime.utcnow().timestamp()
        try:
            r = Rate(10.0)
            while True:
                current_time = datetime.utcnow().timestamp()
                if time_to_run > 0 and current_time - self.start_time > time_to_run:
                    print("Time is up, stopping…")
                    break
                self.infinite_loop()
                r.sleep()
        except KeyboardInterrupt:
            print("KeyboardInterrupt received, stopping…")
        except Exception as e:
            print("Exception: ", e)
        finally:
            self.stopcommand()

    def infinite_loop(self):
        q = Vector(2)
        if self.measured_wheelrate_right is not None:
            q[0] = self.measured_wheelrate_right
        if self.measured_wheelrate_left is not None:
            q[1] = self.measured_wheelrate_left
        u = self.ddrive.fwd_kinematics(q)

        aruco_pose = self.aruco_driver.read()
        if aruco_pose is not None:
            if self.initialise_pose:
                print("initialising with aruco")
                self.est_pose_northings_m = aruco_pose[1]
                self.est_pose_eastings_m = aruco_pose[2]
                self.est_pose_yaw_rad = aruco_pose[6]
                self.t_prev = datetime.utcnow().timestamp()
                self.t = 0.0
                time.sleep(0.1)
                self.initialise_pose = False
                self.generate_trajectory()
                self.init_ppslam(
                    self.est_pose_northings_m,
                    self.est_pose_eastings_m,
                    self.est_pose_yaw_rad,
                )

            msg = self.pose_parse(aruco_pose, aruco=True)
            self.broadcast = msg.header.stamp
            self.measured_pose_timestamp_s = msg.header.stamp
            self.measured_pose_northings_m = msg.pose.position.x
            self.measured_pose_eastings_m = msg.pose.position.y
            _, _, self.measured_pose_yaw_rad = msg.pose.orientation.to_euler()
            self.measured_pose_yaw_rad = self.measured_pose_yaw_rad % (2.0 * np.pi)
            self.datalog.log(msg, topic_name="/aruco")

        if self.initialise_pose:
            return

        t_now = datetime.utcnow().timestamp()
        dt = t_now - self.t_prev
        self.t += dt
        self.t_prev = t_now

        self.ppslam_predict(u, dt)
        self.ppslam_update_from_lidar()
        #print("attributes", [a for a in dir(self.ppslam) if not a.startswith('_')])
        if self.ppslam is not None:
            n_eff = self.ppslam.number_effective_particles()
            self.spread_log.append({'time': self.t, 'spread_N': np.std(self.ppslam.x), 'spread_E': np.std(self.ppslam.y), 'spread_gamma': np.std(self.ppslam.gamma), 'n_eff': n_eff, 'resampled': n_eff < self.num_particles * self.ppslam_neff_threshold})
        kde_pose = self.ppslam_pose()

        p_robot = Vector(3)
        if kde_pose is None:
            p_robot[0] = self.est_pose_northings_m
            p_robot[1] = self.est_pose_eastings_m
            p_robot[2] = self.est_pose_yaw_rad % (2.0 * np.pi)
        else:
            p_robot[0] = kde_pose[0]
            p_robot[1] = kde_pose[1]
            p_robot[2] = kde_pose[2] % (2.0 * np.pi)

        self.path.wp_id = min(self.path.wp_id, len(self.path.P_arc) - 1)
        self.path.wp_progress(self.t, p_robot, self.turning_radius)
        p_ref, u_ref = self.path.p_u_sample(self.t)

        self.est_pose_northings_m = float(p_robot[0])
        self.est_pose_eastings_m = float(p_robot[1])
        self.est_pose_yaw_rad = float(p_robot[2])

        msg = self.pose_parse([
            datetime.utcnow().timestamp(),
            self.est_pose_northings_m,
            self.est_pose_eastings_m,
            0.0,
            0.0,
            0.0,
            self.est_pose_yaw_rad,
        ])
        self.datalog.log(msg, topic_name="/est_pose")

        dp = p_ref - p_robot
        dp[2] = (dp[2] + np.pi) % (2.0 * np.pi) - np.pi

        H_be = HomogeneousTransformation(p_robot[0:2], p_robot[2])
        ds = Inverse(H_be.H_R) @ dp

        k_s = 1.0 / self.tau_s
        if self.initialise_control:
            self.k_n = 2.0 * u_ref[0] / (self.L ** 2)
            self.k_g = u_ref[0] / self.L
            self.initialise_control = False

        du = feedback_control(ds, k_s, self.k_n, self.k_g)
        u_cmd = u_ref + du

        self.k_n = 2.0 * u_cmd[0] / (self.L ** 2)
        self.k_g = u_cmd[0] / self.L

        if u_cmd[0] > self.v_max:
            u_cmd[0] = self.v_max
        if u_cmd[0] < -self.v_max:
            u_cmd[0] = -self.v_max
        if u_cmd[1] > self.w_max:
            u_cmd[1] = self.w_max
        if u_cmd[1] < -self.w_max:
            u_cmd[1] = -self.w_max

        q_cmd = self.ddrive.inv_kinematics(u_cmd)
        wheel_speed_msg = Vector3Stamped()
        wheel_speed_msg.vector.x = q_cmd[0, 0]
        wheel_speed_msg.vector.y = q_cmd[1, 0]
        self.cmd_wheelrate_right = wheel_speed_msg.vector.x
        self.cmd_wheelrate_left = wheel_speed_msg.vector.y

        if self.stop_flag is False:
            self.wheel_speed_pub.publish(wheel_speed_msg)
        self.datalog.log(wheel_speed_msg, topic_name="/wheel_speeds_cmd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--time",
        type=float,
        default=-1.0,
        help="Time to run an experiment for. If negative, run forever.",
    )
    parser.add_argument(
        "--simulation",
        action="store_true",
        help="Run in simulation mode. Defaults to False",
    )
    args = parser.parse_args()

    laptop_pilot = LaptopPilot(args.simulation)
    laptop_pilot.run(args.time)

