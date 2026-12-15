#!/bin/bash
# Headless LVI-SAM demo: plays a dataset bag through the unmodified nodes, records the final
# keyframe trajectory and scores it (end-to-end error, RMSE w.r.t. GPS) as in Table II of the paper.
# Environment: BAG (default /data/handheld.bag), RATE (default 0.5: on 3 CPU cores 1x is not
#              real time and the estimate diverges), DURATION (play only the first N s;
#              default: whole bag), LOOP (true|false, default true),
#              MAX_E2E (pass threshold on the end-to-end translation error in m; default 1.0 with
#              loop closure, 20.0 without, not checked with DURATION), SETTLE (seconds to wait after the bag ends, default 15),
#              OUT_DIR (default: a new temporary directory).
set -uo pipefail
BAG=${BAG:-/data/handheld.bag}
RATE=${RATE:-0.5}
DURATION=${DURATION:-}
LOOP=${LOOP:-true}
SETTLE=${SETTLE:-15}
if [ -n "$DURATION" ]; then MAX_E2E=${MAX_E2E:-1e9}   # partial run: start and end are not the same place
elif [ "$LOOP" = "true" ]; then MAX_E2E=${MAX_E2E:-1.0}; else MAX_E2E=${MAX_E2E:-20.0}; fi
if [ -z "${OUT_DIR:-}" ] || ! mkdir -p "$OUT_DIR" 2>/dev/null || [ ! -w "$OUT_DIR" ]; then
    OUT_DIR=$(mktemp -d)
fi
export OUT_DIR PYTHONUNBUFFERED=1
export ROS_HOME="$OUT_DIR/ros"
mkdir -p "$ROS_HOME"
HERE=$(cd "$(dirname "$0")" && pwd)

# shellcheck disable=SC1091
source /catkin_ws/devel/setup.bash

if [ ! -f "$BAG" ]; then
    echo "[demo] bag not found: $BAG (get it with docker/fetch_dataset.sh <data> handheld and mount <data> on /data)"
    echo "[demo] RESULT: FAIL"
    exit 1
fi

read -r BAG_START BAG_END < <(python2 - "$BAG" <<'PY'
import sys
import rosbag
b = rosbag.Bag(sys.argv[1])
print("%.6f %.6f" % (b.get_start_time(), b.get_end_time()))
PY
)
echo "[demo] bag $BAG: $(python2 -c "print('%.1f' % ($BAG_END - $BAG_START))") s, rate $RATE, loop closure $LOOP, output $OUT_DIR"

if [ -n "$DURATION" ]; then BAG_END=$(python2 -c "print('%.6f' % min($BAG_END, $BAG_START + $DURATION))"); fi

roscore -p 11311 > "$OUT_DIR/roscore.log" 2>&1 &
ROSCORE_PID=$!
for _ in $(seq 30); do rosparam list > /dev/null 2>&1 && break; sleep 1; done

roslaunch --wait "$HERE/demo.launch" loop:="$LOOP" out_dir:="$OUT_DIR" > "$OUT_DIR/lvi_sam.log" 2>&1 &
LAUNCH_PID=$!
for _ in $(seq 60); do
    rostopic list 2>/dev/null | grep -q /lvi_sam/lidar/mapping/path && break
    sleep 1
done
sleep 5
echo "[demo] nodes up: $(rosnode list 2>/dev/null | tr '\n' ' ')"

T0=$(date +%s)
rosbag play -q -r "$RATE" ${DURATION:+-u "$DURATION"} "$BAG" > "$OUT_DIR/rosbag.log" 2>&1
echo "[demo] bag finished after $(( $(date +%s) - T0 )) s wall time; waiting ${SETTLE} s"
sleep "$SETTLE"

kill -INT "$LAUNCH_PID"
wait "$LAUNCH_PID"
kill -INT "$ROSCORE_PID"
wait "$ROSCORE_PID"

echo "[demo] IMU-preintegration resets: $(grep -ac 'reset IMU-preintegration' "$OUT_DIR/lvi_sam.log"), node respawns: $(grep -ac 'respawning' "$OUT_DIR/lvi_sam.log")"
grep -a "\[recorder\] path messages" "$OUT_DIR/lvi_sam.log" | sed 's/.*\[recorder\]/[demo] recorder:/' 
python2 "$HERE/evaluate.py" "$OUT_DIR" "$BAG_START" "$BAG_END" "$MAX_E2E"
