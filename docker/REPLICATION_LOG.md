---
venue: ICRA
year: 2021
repo: TixiaoShan__LVI-SAM
url: https://github.com/TixiaoShan/LVI-SAM
commit: 0d822f6
paper: "LVI-SAM: Tightly-coupled Lidar-Visual-Inertial Odometry via Smoothing and Mapping"
languages: C++
ros: ROS 1 Melodic
upstream_docker: Dockerfile broken (base image tyoung96/ros-melodic-cudagl11.2 has the expired ROS apt key, apt-get update fails; it also only builds Ceres/GTSAM, not the package)
replication_files: docker/Dockerfile.demo, docker/fetch_dataset.sh, docker/demo/run_demo.sh, docker/demo/demo.launch, docker/demo/traj_recorder.py, docker/demo/evaluate.py
base_image: ros:melodic-perception-bionic
gpu_required: "no"
data: downloaded paper's Handheld dataset (authors' Google Drive, 10.3 GB rosbag); only the first 4.3 GB (710 s of ~1700 s) could be fetched before Drive's download quota blocked the rest
demo: plays the Handheld bag through the 7 unmodified LVI-SAM nodes (headless, no rviz), records the final keyframe path and GPS, and computes the paper's Table II metrics (end-to-end error, RMSE w.r.t. GPS)
run_command: docker build -f docker/Dockerfile.demo -t osrr/tixiaoshan__lvi-sam:demo . && docker/fetch_dataset.sh <data> handheld && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro -v <out>:/out osrr/tixiaoshan__lvi-sam:demo
result: partial
result_detail: "Handheld, first 710 s (42%) of the sequence at 0.5x on 3 CPUs: 884 keyframes, 963 m path, no divergence, RMSE w.r.t. GPS 1.34 m over 3551 fixes (paper, full sequence: 0.83 m w/ loop, 7.87 m w/o); end-to-end error (paper 0.27 m) not measurable without the end of the bag; at 1x on 3 CPUs the estimate diverges (179 IMU-preintegration resets, 40 km path)"
fixes: own Dockerfile on ros:melodic-perception-bionic (upstream base has expired ROS apt key); GTSAM 4.0.3 from borglab PPA as in README; Ceres 1.14 from source with CMake 3.10 syntax (no -S/-B); headless launch without rviz/robot_state_publisher; Drive download via 256 MB range requests with retry (plain download answers Quota exceeded); play rate 0.5 because 3 CPUs are not real time; evaluator added (upstream has no metric script)
image_size: 3.06 GB
build_minutes: 8
work_minutes: 100
date: "2026-12-15"
---

## Summary

LVI-SAM builds unmodified on ROS Melodic (`ros:melodic-perception-bionic`, OpenCV 3.2, PCL 1.8,
Ceres 1.14 from source, GTSAM 4.0.3 from the borglab PPA as in the README) and runs headless in
Docker on CPU only (`--cpus=3`, `make -j3`). The demo plays one of the paper's datasets through the
seven nodes of the upstream `module_sam.launch`, records the final (loop-closure-corrected) keyframe
path and the bag's GPS fixes, and computes the paper's Table II metrics.

The paper's Handheld bag (10.3 GB) is on the authors' Google Drive. A plain download returns
"Quota exceeded"; range requests worked for the first 4.3 GB (16 x 256 MB) and then Drive refused
the rest of the file (and the Jackal bag) for the remainder of the session. The first 710 s of
the ~1700 s Handheld sequence were reindexed and run. At 0.5x play rate the trajectory stays
consistent over 963 m: RMSE w.r.t. GPS is 1.34 m after rigid alignment (paper, whole
sequence: 0.83 m with loop closure, 7.87 m without). The paper's headline end-to-end error (0.27 m)
needs the end of the sequence, which could not be downloaded, so the result is `partial`.
At 1x on 3 CPU cores LVI-SAM is not real time and the estimate diverges after ~90 s.

## Repository

- ROS 1 catkin package `lvi_sam`: `src/lidar_odometry` (LIO-SAM: deskew, features, scan-to-map
  factor graph, IMU preintegration), `src/visual_odometry` (VINS-Mono: KLT tracker with lidar depth,
  sliding-window estimator, DBoW2 loop detection).
- `launch/run.launch` = robot_state_publisher + rviz + `module_sam.launch` (7 nodes + image
  decompression). Configs for the authors' sensor suite in `config/`.
- No tests, no evaluation scripts. Datasets (Handheld, Jackal, Garden) on Google Drive.
- Upstream `docker/Dockerfile` (contributed): CUDA/GL Melodic base, builds Ceres and GTSAM only.

## Steps

1. Read README, CMakeLists, launch files and the paper (`doc/paper.pdf`). Paper Table II:
   Handheld LVI-SAM w/ loop: RMSE w.r.t. GPS 0.83 m, end-to-end translation 0.27 m, rotation 3.82 deg;
   w/o loop: 7.87 m / 7.57 m / 24.82 deg. Jackal w/ loop: 0.67 m / 0.11 m / 1.52 deg.
2. Upstream Dockerfile (built as is, `docker build docker/`): pulls a 3.3 GB base, then
   `apt-get update` fails:
   `EXPKEYSIG F42ED6FBAB17C654 Open Robotics ... The repository 'http://packages.ros.org/ros/ubuntu bionic InRelease' is not signed.`
   Kept untouched; wrote `docker/Dockerfile.demo` instead (base `ros:melodic-perception-bionic`,
   whose apt source is the signed snapshots.ros.org; apt works).
3. First build: `cmake -S ... -B ...` unsupported by CMake 3.10 (`The source directory
   "/opt/thirdparty/ceres-build" does not exist`); switched to `mkdir build && cd build && cmake ..`.
   Second build OK (31 compiler warnings, all 7 executables built), image 3.06 GB.
4. Data: Drive folder lists garden.bag (13.1 GB), handheld.bag (10.3 GB), jackal.bag (25.1 GB).
   A plain `curl` of handheld.bag returned the 2 KB "Google Drive - Quota exceeded" page, but HTTP
   range requests returned data, so `docker/fetch_dataset.sh` downloads 256 MB ranges in parallel
   and concatenates them. 16 ranges (4.3 GB) arrived, then every range (and the size probe, and the
   Jackal file) returned the quota page; retries every 5 min for ~40 min did not help.
   The 4.3 GB prefix was reindexed with `rosbag reindex` (710.8 s, all topics:
   `/points_raw` 7048, `/imu_raw` 355408 (500 Hz), `/camera/image_raw/compressed` 21323, `/gps/fix` 3554).
5. Smoke test: all 7 nodes + `image_transport republish` + recorder start; `terminate called without
   an active exception` appears only at shutdown (threads not joined), no respawns during runs.
6. Run 1 (prefix, 1x, `--cpus=3`): CPU at 313% the whole time; 179 "Large velocity/bias, reset
   IMU-preintegration" warnings starting ~90 s into the bag; the path explodes (40.8 km, z up to
   1000 m), RMSE w.r.t. GPS 3.7 km -> FAIL.
7. Run 2 (first 160 s at 0.5x): no resets, RMSE w.r.t. GPS 0.35 m -> the divergence is a compute
   (real-time) problem on 3 cores, not a build/config problem. Default play rate set to 0.5.
8. Run 3 (whole 710 s prefix at 0.5x, 1422 s wall): result below.

The evaluator (`docker/demo/evaluate.py`): end-to-end error = pose difference between first and last
keyframe of the final path (the datasets start and end at the same place); RMSE w.r.t. GPS = fixes
with status >= 0 converted to local ENU, trajectory interpolated at fix times, rigid Umeyama
alignment (no scale), reported for the 3D fit, its horizontal part, and a 2D fit. PASS requires
>= 95% time coverage of the played bag and, for a full-bag run, end-to-end translation < 1 m with
loop closure (< 20 m without); the end-to-end check is skipped when `DURATION` limits the run.

## Result

Handheld prefix (first 710 s), 0.5x, loop closure on, `--cpus=3`, CPU only:

```
[demo] bag /data/handheld_prefix.bag: 710.8 s, rate 0.5, loop closure true, output /out
[demo] nodes up: /lvi_sam_featureExtraction /lvi_sam_imageProjection /lvi_sam_imuPreintegration /lvi_sam_mapOptmization /lvi_sam_republish /lvi_sam_visual_feature /lvi_sam_visual_loop /lvi_sam_visual_odometry /rosout /traj_recorder
[demo] bag finished after 1422 s wall time; waiting 15 s
[recorder] path messages: 3511, mapping odometry messages: 3511
[demo] keyframes: 884, time 0.1..710.2 s of the bag (coverage 99.9%), path length 963.1 m
[demo] end-to-end translation error: 27.743 m, rotation error: 64.38 deg
[demo] GPS fixes used: 3551; RMSE w.r.t. GPS: 1.342 m (3D fit), horizontal part 1.187 m, 2D fit 1.186 m
[demo] RESULT: PASS
```

(0 IMU-preintegration resets in this run.) The "end-to-end" numbers here are just the distance
between the start and the point reached after 710 s, not the paper's metric.

| Handheld | RMSE w.r.t. GPS | end-to-end transl. |
|---|---|---|
| paper, LVI-SAM w/ loop (full) | 0.83 m | 0.27 m |
| paper, LVI-SAM w/o loop (full) | 7.87 m | 7.57 m |
| here, first 710 s, 0.5x | 1.34 m | n/a |
| here, first 160 s, 0.5x | 0.35 m | n/a |
| here, first 710 s, 1x (3 CPUs) | 3762 m (diverged) | n/a |

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/TixiaoShan__LVI-SAM.git
cd TixiaoShan__LVI-SAM
docker build -f docker/Dockerfile.demo -t osrr/tixiaoshan__lvi-sam:demo .
docker/fetch_dataset.sh <data> handheld          # 10.3 GB; rerun later if Drive says "Quota exceeded"
mkdir -p <out> && chmod 777 <out>
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro -v <out>:/out \
    osrr/tixiaoshan__lvi-sam:demo                 # ~57 min wall at the default 0.5x
# options: -e LOOP=false (Table II "w/o loop"), -e RATE=1 (needs more cores), -e DURATION=160,
#          -e BAG=/data/jackal.bag (after docker/fetch_dataset.sh <data> jackal)
```

Partial bag (what was run here): concatenate the downloaded parts in order into a file, then
`rosbag reindex <file>` inside the image and pass it with `-e BAG=/data/<file> -e DURATION=<s>`.

## Limitations / notes

- Only 42% of the Handheld sequence could be downloaded (Google Drive quota); the paper's
  end-to-end metric and the loop closure at the end of the sequence (start = end) were not
  evaluated, and Jackal was not run. `docker/fetch_dataset.sh` keeps finished parts and can be rerun.
- RMSE w.r.t. GPS over the first 710 s (1.34 m) is between the paper's full-sequence w/ loop (0.83 m)
  and w/o loop (7.87 m) values; the paper's exact GPS alignment procedure is not described, ours is
  a rigid Umeyama fit.
- LVI-SAM is not real time on 3 CPU cores (`--cpus=3`): at 1x the IMU preintegration keeps
  resetting and the estimate diverges; 0.5x works. The authors used a full desktop/laptop CPU.
- `numberOfCores: 4` in `params_lidar.yaml` was left as is (OpenMP threads share the 3-CPU quota).
- The upstream Docker image `tyoung96/lvi_sam:1.0` on Docker Hub was not tried; the upstream
  Dockerfile cannot be rebuilt today because of the expired ROS key in its base image.
- No GPU used or needed (the upstream CUDA base is only for rviz/GL).

## Reviewer note (2026-12-15)
Partial confirmed. The unmodified package ran stably at 0.5x on 3 CPUs over the first 42% of the Handheld sequence, with an RMSE of 1.34 m w.r.t. GPS. Google Drive quota limits stopped the download of the rest. The paper's numbers (end-to-end 0.27 m; GPS RMSE 0.83 m, full sequence) were therefore not reproduced like-for-like. Jackal was not run. At 1x on 3 CPUs the estimate diverges, so this run does not support the real-time claim on this host. A full rerun (about 57 min at 0.5x) is possible once the Drive quota resets.
