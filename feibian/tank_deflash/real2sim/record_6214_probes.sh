#!/usr/bin/env bash
# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Single-operator local MCAP calibration recorder for Cruzr S2 #6214.
# Bypasses the cloud DAQ platform completely: uses `ros2 bag record -s mcap`
# (auto-detecting local ROS 2 or the running `walker-uqi_robot.data_collection-1`
# container) with a hands-free countdown and automatic stop timer so ONE teleop
# operator can record all 4 probes alone.
#
# Usage (run directly on 6214 vision host 192.168.11.3, OR from laptop with --ssh walker@192.168.11.3):
#   bash record_6214_probes.sh check --ssh walker@192.168.11.3
#   bash record_6214_probes.sh probe1 --ssh walker@192.168.11.3
#   bash record_6214_probes.sh probe2 --ssh walker@192.168.11.3
#   bash record_6214_probes.sh probe3 --ssh walker@192.168.11.3
#   bash record_6214_probes.sh probe4 --ssh walker@192.168.11.3
#   bash record_6214_probes.sh pull --ssh walker@192.168.11.3 --local-dir ~/Downloads/probes_6214
#
# Optional flags:
#   --ssh <user@host>        Run recording remotely on 6214 over SSH from your laptop
#   --delay <sec>            Hands-free countdown before recording starts (default: 10)
#   --duration <sec>         Auto-stop duration in seconds; 0 = manual Ctrl+C (default: per-probe)
#   --out-dir <dir>          Output directory on 6214 (default: /tmp/probes_6214)
#   --container <name>       Docker container with ROS 2 + UQI msgs (default: auto-detect)
#   --local-dir <dir>        Destination folder on laptop for `pull` (default: ~/Downloads/probes_6214)

set -euo pipefail

REQUIRED_TOPICS=(
  "/robot/topic/rdap/mc/whole_body/state"
  "/robot/topic/rdap/mc/whole_body/cmd"
  "/robot/topic/rdap/left_hand_ft"
  "/robot/topic/rdap/right_hand_ft"
  "/robot/topic/rdap/stereo_left_h264"
  "/robot/topic/rdap/wrist_left_color_h264"
  "/robot/topic/rdap/wrist_right_color_h264"
)

OPTIONAL_TOPICS=(
  "/ecat/left_grip/state"
  "/ecat/right_grip/state"
)

CMD="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

SSH_TARGET=""
DELAY_S=10
DURATION_S=""
OUT_DIR="/tmp/probes_6214"
CONTAINER_NAME=""
LOCAL_DIR="${HOME}/Downloads/probes_6214"
FORCE_REC=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh) SSH_TARGET="$2"; shift 2 ;;
    --delay) DELAY_S="$2"; shift 2 ;;
    --duration) DURATION_S="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --container) CONTAINER_NAME="$2"; shift 2 ;;
    --local-dir) LOCAL_DIR="$2"; shift 2 ;;
    --force) FORCE_REC=1; shift ;;
    -h|--help) CMD="help"; shift ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 2 ;;
  esac
done

usage() {
  cat <<'EOF'
Cruzr S2 #6214 单人本地标定录盘工具（免平台、倒计时自动开始/自动停止）

用法:
  bash record_6214_probes.sh check   [--ssh walker@192.168.11.3]
  bash record_6214_probes.sh probe1  [--ssh walker@192.168.11.3] [--delay 10] [--duration 90]
  bash record_6214_probes.sh probe2  [--ssh walker@192.168.11.3] [--delay 10] [--duration 120]
  bash record_6214_probes.sh probe3  [--ssh walker@192.168.11.3] [--delay 10] [--duration 180]
  bash record_6214_probes.sh probe4  [--ssh walker@192.168.11.3] [--delay 10] [--duration 210]
  bash record_6214_probes.sh pull    --ssh walker@192.168.11.3 [--local-dir ~/Downloads/probes_6214]

说明:
  - 不依赖云端数采平台，不会触发 3 秒无消息断流保护。
  - 默认倒计时 10 秒后自动开始录制，到时间自动停止并校验 7 个必录话题消息数。
  - 录制期间随时按 Ctrl+C 也能安全保存并提前结束；--duration 0 表示纯手动 Ctrl+C 停止。
  - 若你在笔记本上执行，只需加上 `--ssh walker@192.168.11.3`，脚本会自动传到机器人宿主机并调用 data_collection 容器录制原生 MCAP。
EOF
}

if [[ "$CMD" == "help" || "$CMD" == "-h" || "$CMD" == "--help" ]]; then
  usage
  exit 0
fi

SSH_OPTS=(-o ConnectTimeout=5)
if [[ -f "${HOME}/.ssh/id_ed25519" ]]; then
  SSH_OPTS+=(-i "${HOME}/.ssh/id_ed25519")
fi

if [[ "$CMD" == "pull" ]]; then
  if [[ -z "$SSH_TARGET" ]]; then
    echo "[ERROR] pull requires --ssh <user@host> (e.g. --ssh walker@192.168.11.3)" >&2
    exit 2
  fi
  mkdir -p "$LOCAL_DIR"
  echo "[PULL] Copying ${SSH_TARGET}:${OUT_DIR}/probe*.mcap -> ${LOCAL_DIR}/"
  scp "${SSH_OPTS[@]}" "${SSH_TARGET}:${OUT_DIR}/probe*.mcap" "${LOCAL_DIR}/"
  ls -lh "${LOCAL_DIR}"/probe*.mcap
  exit 0
fi

# If --ssh is provided, forward this script cleanly to the remote 6214 host.
if [[ -n "$SSH_TARGET" ]]; then
  REMOTE_SCRIPT="/tmp/record_6214_probes.sh"
  scp -q "${SSH_OPTS[@]}" "$0" "${SSH_TARGET}:${REMOTE_SCRIPT}"
  REMOTE_ARGS=("$CMD" "--delay" "$DELAY_S" "--out-dir" "$OUT_DIR")
  [[ -n "$DURATION_S" ]] && REMOTE_ARGS+=("--duration" "$DURATION_S")
  [[ -n "$CONTAINER_NAME" ]] && REMOTE_ARGS+=("--container" "$CONTAINER_NAME")
  [[ "$FORCE_REC" -eq 1 ]] && REMOTE_ARGS+=("--force")
  SSH_TTY_OPT=()
  [[ -t 0 ]] && SSH_TTY_OPT=(-t)
  exec ssh "${SSH_TTY_OPT[@]}" "${SSH_OPTS[@]}" "$SSH_TARGET" "bash ${REMOTE_SCRIPT} ${REMOTE_ARGS[*]}"
fi

# Resolve probe metadata
PROBE_BASENAME=""
DEFAULT_DUR=90
PROBE_DESC=""
case "$CMD" in
  check) ;;
  probe1)
    PROBE_BASENAME="probe1_ft_static"
    DEFAULT_DUR=90
    PROBE_DESC="空手悬空摆 6~8 个不同手腕朝向（每姿势停稳 2~3 秒）"
    ;;
  probe2)
    PROBE_BASENAME="probe2_table_push"
    DEFAULT_DUR=120
    PROBE_DESC="A4 标定板平贴油箱顶面，左手慢加力推油箱起滑并匀速推 15 cm（重复 2 次）"
    ;;
  probe3)
    PROBE_BASENAME="probe3_silicone_pad"
    DEFAULT_DUR=180
    PROBE_DESC="油箱顶死不动：左手硅胶垫垂直按压轻/中/重 3 档各停 2 秒(2 轮)，再恒压横拖 5~8 cm(2 次)"
    ;;
  probe4)
    PROBE_BASENAME="probe4_charuco_and_joints"
    DEFAULT_DUR=210
    PROBE_DESC="标定板平放桌面：左右腕拍 12~15 个点(各停 1 秒)，再空手慢速来回转肩/肘/腕各 2 遍"
    ;;
  head_stereo)
    PROBE_BASENAME="probe4_head_stereo"
    DEFAULT_DUR=45
    PROBE_DESC="左手夹紧平整的 A4 标定板举到头前 50~70 cm，摆 6~8 个不同位置和倾斜角度（每个停稳 2 秒，双目左右同步录）"
    REQUIRED_TOPICS+=("/robot/topic/rdap/stereo_right_sensor_camera")
    ;;
  *)
    echo "[ERROR] Unknown command: $CMD" >&2
    usage
    exit 2
    ;;
esac

if [[ -z "$DURATION_S" ]]; then
  DURATION_S="$DEFAULT_DUR"
fi

# Detect execution environment: local ROS 2 with custom UQI msgs vs Docker container
# Note: Do NOT source /opt/rosa/setup.bash (it shadows geometry_msgs without typesupport)
ROS_ENV_CMD='
  set +u
  for f in /opt/ros/humble/setup.bash /opt/ubt_3rdparty/setup.bash /opt/uqi-robomatrix/uqi-robomatrix-public-interface/setup.bash /opt/walker/manipulation/setup.bash /opt/uqi-collector/setup.bash; do
    [[ -f "$f" ]] && source "$f"
  done
  set -u
'

RUN_MODE="host"
if [[ -n "$CONTAINER_NAME" ]]; then
  RUN_MODE="docker"
else
  # Prefer running inside data_collection container if present (guaranteed to have UQI custom msg types + mcap plugin)
  if command -v docker >/dev/null 2>&1; then
    FOUND_DC="$(docker ps --format '{{.Names}}' | grep -E 'data_collection|collector' | head -n 1 || true)"
    if [[ -n "$FOUND_DC" ]]; then
      CONTAINER_NAME="$FOUND_DC"
      RUN_MODE="docker"
    fi
  fi
fi

run_ros() {
  local inner_cmd="$1"
  if [[ "$RUN_MODE" == "docker" ]]; then
    docker exec -i "$CONTAINER_NAME" bash -lc "${ROS_ENV_CMD} ${inner_cmd}"
  else
    bash -lc "${ROS_ENV_CMD} ${inner_cmd}"
  fi
}

echo "[ENV] Mode=${RUN_MODE}${CONTAINER_NAME:+ (container=${CONTAINER_NAME})} | Out=${OUT_DIR}"

# Verify ros2 & mcap plugin exist
if ! run_ros "command -v ros2 >/dev/null 2>&1"; then
  echo "[ERROR] ros2 not found in ${RUN_MODE}. Pass --container <ros2_container_name>." >&2
  exit 1
fi

# Preflight: check live topics
LIVE_TOPICS="$(run_ros "ros2 topic list" 2>/dev/null || true)"
MISSING=0
RECORD_TOPICS=()
echo "================ Topic 状态检查 ================"
for t in "${REQUIRED_TOPICS[@]}"; do
  if echo "$LIVE_TOPICS" | grep -Fxq "$t"; then
    echo "  [OK]   $t"
    RECORD_TOPICS+=("$t")
  else
    echo "  [MISS] $t  <-- 必录话题缺失！"
    MISSING=$((MISSING + 1))
  fi
done
for t in "${OPTIONAL_TOPICS[@]}"; do
  if echo "$LIVE_TOPICS" | grep -Fxq "$t"; then
    echo "  [OPT]  $t (已自动包含)"
    RECORD_TOPICS+=("$t")
  else
    echo "  [SKIP] $t (可选，当前未发布)"
  fi
done
echo "================================================"

if [[ "$CMD" == "check" ]]; then
  if [[ "$MISSING" -gt 0 ]]; then
    echo "[WARN] 有 ${MISSING} 个必录话题未上线，请先确认遥操和相机节点已启动。"
    exit 1
  fi
  echo "[READY] 全部 7 个必录话题在线，可以开始录 probe1 ~ probe4！"
  exit 0
fi

if [[ "$MISSING" -gt 0 && "$FORCE_REC" -eq 0 ]]; then
  echo "[ERROR] 缺少 ${MISSING} 个必录话题，已阻止录盘以避免白录！请先启动对应节点或加 --force 强制录制。" >&2
  exit 1
fi
if [[ "$FORCE_REC" -eq 1 ]]; then
  RECORD_TOPICS=("${REQUIRED_TOPICS[@]}" "${OPTIONAL_TOPICS[@]}")
fi

# Prepare output directories (inside container /tmp/probes_6214, then copy cleanly to host OUT_DIR)
mkdir -p "$OUT_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
BAG_DIR_INNER="/tmp/probes_6214_raw/${PROBE_BASENAME}_${STAMP}"
FINAL_MCAP="${OUT_DIR}/${PROBE_BASENAME}.mcap"

echo ""
echo ">>> 准备录制: ${PROBE_BASENAME}.mcap"
echo ">>> 动作提示: ${PROBE_DESC}"
if [[ "$DURATION_S" -gt 0 ]]; then
  echo ">>> 录盘时长: ${DURATION_S} 秒自动停止（也可随时按 Ctrl+C 提前保存结束）"
else
  echo ">>> 录盘时长: 手动模式（完成后按 Ctrl+C 停止并保存）"
fi
echo ""

# Hands-free countdown with terminal bell
if [[ "$DELAY_S" -gt 0 ]]; then
  echo "请拿起 VR 手柄准备，${DELAY_S} 秒后自动开始录制..."
  for ((i=DELAY_S; i>=1; i--)); do
    printf "\r  倒计时: %2d 秒 ... " "$i"
    if [[ "$i" -le 3 ]]; then
      printf '\a'
    fi
    sleep 1
  done
  printf "\r  倒计时:  0 秒 -> 开始录制！          \n\a\a"
fi

# Build ros2 bag record command (< /dev/null avoids SIGTTIN keyboard-handler suspension)
TOPIC_STR="${RECORD_TOPICS[*]}"
REC_CMD="mkdir -p /tmp/probes_6214_raw && rm -rf '${BAG_DIR_INNER}' && "
if [[ "$DURATION_S" -gt 0 ]]; then
  REC_CMD+="timeout --foreground -s INT -k 5s ${DURATION_S}s ros2 bag record -s mcap -o '${BAG_DIR_INNER}' ${TOPIC_STR} < /dev/null || true"
else
  REC_CMD+="ros2 bag record -s mcap -o '${BAG_DIR_INNER}' ${TOPIC_STR} < /dev/null || true"
fi

echo "[REC] Recording started at $(date +%H:%M:%S) ..."
if [[ "$RUN_MODE" == "docker" ]]; then
  docker exec -i "$CONTAINER_NAME" bash -lc "${ROS_ENV_CMD} ${REC_CMD}" || true
else
  bash -lc "${ROS_ENV_CMD} ${REC_CMD}" || true
fi
printf '\a\a\a'
echo "[REC] Recording stopped at $(date +%H:%M:%S). Finalizing MCAP..."

# Extract the generated .mcap file to FINAL_MCAP on host
if [[ "$RUN_MODE" == "docker" ]]; then
  MCAP_INNER="$(run_ros "ls -1 '${BAG_DIR_INNER}'/*.mcap 2>/dev/null | head -n 1" | tr -d '\r\n')"
  if [[ -z "$MCAP_INNER" ]]; then
    echo "[ERROR] 未在容器内找到生成的 .mcap 文件 (${BAG_DIR_INNER})。检查是否安装了 ros-humble-rosbag2-storage-mcap。" >&2
    exit 1
  fi
  docker cp "${CONTAINER_NAME}:${MCAP_INNER}" "${FINAL_MCAP}"
  echo ""
  echo "================ 录制质量自检 ================"
  run_ros "ros2 bag info '${BAG_DIR_INNER}'" || true
  echo "=============================================="
else
  MCAP_INNER="$(ls -1 "${BAG_DIR_INNER}"/*.mcap 2>/dev/null | head -n 1 || true)"
  if [[ -z "$MCAP_INNER" ]]; then
    echo "[ERROR] 未找到生成的 .mcap 文件 (${BAG_DIR_INNER})。" >&2
    exit 1
  fi
  cp -f "$MCAP_INNER" "$FINAL_MCAP"
  echo ""
  echo "================ 录制质量自检 ================"
  run_ros "ros2 bag info '${BAG_DIR_INNER}'" || true
  echo "=============================================="
fi

SIZE_MB="$(du -m "$FINAL_MCAP" | awk '{print $1}')"
echo "[DONE] 已保存: ${FINAL_MCAP} (${SIZE_MB} MB)"
echo "       录完 4 段后，在电脑上用 pull 命令拉回并用 run_field_probe_ingest.py 一键解算即可。"
