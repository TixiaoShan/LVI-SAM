#!/usr/bin/env python
"""Record the LVI-SAM keyframe path and the bag's GPS fixes to CSV files.

The latest nav_msgs/Path on /lvi_sam/lidar/mapping/path is the full keyframe
trajectory after all loop-closure corrections; it is rewritten to
<out_dir>/path.csv every time it arrives. GPS fixes are appended to gps.csv.
"""
from __future__ import print_function

import os
import sys

import rospy
from nav_msgs.msg import Path, Odometry
from sensor_msgs.msg import NavSatFix


class Recorder(object):
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.n_path = 0
        self.n_odom = 0
        self.gps = open(os.path.join(out_dir, "gps.csv"), "w")
        self.gps.write("t,lat,lon,alt,status,cov_e,cov_n,cov_u\n")
        rospy.Subscriber("/lvi_sam/lidar/mapping/path", Path, self.on_path, queue_size=2)
        rospy.Subscriber("/lvi_sam/lidar/mapping/odometry", Odometry, self.on_odom, queue_size=50)
        rospy.Subscriber("/gps/fix", NavSatFix, self.on_gps, queue_size=200)

    def on_odom(self, _msg):
        self.n_odom += 1

    def on_gps(self, m):
        c = m.position_covariance
        self.gps.write("%.6f,%.9f,%.9f,%.4f,%d,%.6f,%.6f,%.6f\n" % (
            m.header.stamp.to_sec(), m.latitude, m.longitude, m.altitude,
            m.status.status, c[0], c[4], c[8]))
        self.gps.flush()

    def on_path(self, m):
        self.n_path += 1
        tmp = os.path.join(self.out_dir, "path.csv.tmp")
        with open(tmp, "w") as f:
            f.write("t,x,y,z,qx,qy,qz,qw\n")
            for p in m.poses:
                q = p.pose.orientation
                o = p.pose.position
                f.write("%.6f,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f\n" % (
                    p.header.stamp.to_sec(), o.x, o.y, o.z, q.x, q.y, q.z, q.w))
        os.rename(tmp, os.path.join(self.out_dir, "path.csv"))
        if self.n_path % 200 == 1:
            rospy.loginfo("[recorder] path #%d: %d keyframes", self.n_path, len(m.poses))

    def close(self):
        self.gps.close()
        print("[recorder] path messages: %d, mapping odometry messages: %d" % (self.n_path, self.n_odom))
        with open(os.path.join(self.out_dir, "counts.txt"), "w") as f:
            f.write("path_msgs %d\nodom_msgs %d\n" % (self.n_path, self.n_odom))


def main():
    rospy.init_node("traj_recorder")
    rec = Recorder(sys.argv[1])
    rospy.on_shutdown(rec.close)
    rospy.spin()


if __name__ == "__main__":
    main()
