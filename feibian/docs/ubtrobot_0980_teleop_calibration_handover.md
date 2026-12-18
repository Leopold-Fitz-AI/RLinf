# Ubtrobot-0980 遥操参数与重力补偿重新标定交接文档

> **适用机型**：Cruzr S2（`Ubtrobot-0980`，双臂 14-DOF + 升降/腰部 4-DOF + 头部 2-DOF，共 20 轴）  
> **参考基线**：`6214` 样机 Phase-4 终版（`cruzr-teleop 1.4.0`，分支 `feat/mit-vel-ff-rt-ctrl @ b061e8d`）  
> **控制目标**：MIT/PVT 柔顺阻抗遥操（支持 30–50 N 可控按压不触发过流、自由空间低滞后跟手、静止纹丝不动、侧平举左右对称）  
> **预计耗时**：首次整机部署 + 标定 + 验收约 **30–45 分钟**（若已安装 `1.4.0` 仅需 **15–20 分钟**）

---

## 1. 交接背景与跨机复用边界

在上一台样机 `6214` 上，遥操系统经历了 Phase-1 → Phase-4 共 4 轮源码与实机闭环优化，核心瓶颈已全部解决（`adapter-1` 入站抖动从 `26 ms` 压至 `4.06 ms` 零毛刺；静止期 1.1 Hz 上下粘滑晃动压降 `99%`；大夹爪侧平举力矩截断与骨盆 Roll 导致的左右臂高低差均已根治）。

切换至 **`Ubtrobot-0980`** 时，务必区分**可直接复用**与**必须单机重核/重标**的内容：

| 类别 | 具体项目 | 在 `Ubtrobot-0980` 上的处理方式 |
| --- | --- | --- |
| **直接复用** | Phase-4 源码与二进制（`cruzr-teleop 1.4.0`） | 直接部署，无需改 C++ 代码 |
| **直接复用** | RT 调度优先级层级与锁文件清理机制 | 严格沿用（`robot_app 70 > uqi_cmd 69 > adapter 接收 60 > teleop 控制 55 > IK/gRPC TS`） |
| **直接复用起点** | MIT 阻抗初始参数（`kp/kd/vel_ff_scale/dyn_ff_scale/reset_settle`） | 用 Phase-4 推荐值作为起点，按第 5 节视单机摩擦特性微调 |
| **必须逐机重核** | 单机真实关节软限位 `cruzr_s2_joint_limits.yaml` | 对照 `0980` 底层运控 `joints.yaml` 逐轴核对，严禁照搬旧机超限 |
| **必须逐机重核** | 末端夹爪 URDF 质量与质心 `cruzr_s2_lz2fg.urdf` | 确认是否与 `6214` 同款 `LZ2FG`；若更换夹爪必须重新称重更新 |
| **必须逐机重配** | `adapter-1` 的 `cmd_mc_mode=pvt`、`cmd_effort_limit=50.0` 与入站线程 `SCHED_FIFO 60` | 新机默认出厂配置一般为 `20.0 Nm` 与 `SCHED_OTHER`，必改 |
| **必须逐机重标** | 20 维重力前馈系数 `control.gravity_coeffs` | 臂体线束、末端配件、谐波摩擦存在单机差异，必须执行第 4 节两阶段标定 |

### 全链路架构与实时优先级层级

```mermaid
flowchart LR
    Pico["Pico 头显/手柄 + Swift"] -->|"gRPC ~150Hz"| RSP["RoboticsServiceProcess"]
    RSP -->|"dlopen SDK"| IK["cruzr_pico_teleop<br/>IK 线程 (TS, 事件驱动 ~153Hz)<br/>纯水平 Yaw 骨盆系 + 2mrad 静止死区"]
    IK -->|"微秒锁 (<5us)"| CTRL["250Hz 独立 RT 控制线程<br/>SCHED_FIFO 55, CPU 1-3<br/>MIT Kp/Kd + vel_ff + 重力前馈"]
    CTRL -->|"ROS2 whole_body/cmd"| ADP_IN["adapter-1 入站线程<br/>uqi_cmdin / recv / recvUC<br/>SCHED_FIFO 60"]
    ADP_IN -->|"cmd_mc_mode=pvt<br/>cmd_effort_limit=50Nm"| ADP_OUT["adapter-1 出站 uqi_cmd<br/>500Hz, SCHED_FIFO 69"]
    ADP_OUT -->|"SHM"| MC["底层运控 robot_app<br/>SCHED_FIFO 70"]
```

### 源码与预编译产物位置

- **Git 仓库**：`ssh://git@14.103.45.241:2322/baoyong.lu/cruzr_s2_mc.git`
- **分支与基准提交**：`feat/mit-vel-ff-rt-ctrl` @ `b061e8d`（已 push 至 `origin`）
- **x86_64 预编译 `.deb`（如可访问构建机 `jy`）**：`/root/cruzr_s2_mc_phase2/scripts/deb_output/cruzr-teleop_1.4.0_amd64.deb`
- **从源码重编（`aarch64` 或无预编译包时）**：在目标架构机器拉取上述分支后执行：
  ```bash
  # 前提：已存在 /opt/ros/humble 与 /opt/uqi-robomatrix/uqi-robomatrix-public-interface
  bash scripts/build_third_party.sh
  bash scripts/build_project.sh --clean -j "$(nproc)"
  # 离线回归测试（必过）
  cmake -B build -S . -DUQI_ARM_HOLD_OFFLINE_CHECKS=ON -DPython3_EXECUTABLE=/usr/bin/python3
  cmake --build build --target check_arm_hold_solver check_arm_hold_feedback check_teleop_concurrency -j "$(nproc)"
  ./build/check_arm_hold_solver .
  ./build/check_arm_hold_feedback
  ./build/check_teleop_concurrency .
  # 打包 deb
  bash scripts/build_deb.sh --version 1.4.0
  ```

---

## 2. 上机前安全检查与硬件/环境核对

> **安全红线**：全流程操作期间，确保机器人双臂工作半径（至少 1.2 m）内无人员与障碍物，急停按钮保持触手可及。所有参数修改前均先留备份。

登录 `Ubtrobot-0980` 运控主机（以下示例命令均在 `0980` 运控主机宿主机终端执行，默认容器名为 `walker-uqi_robot.cruzr-1` 与 `walker-uqi_robot.adapter-1`；若容器名有差异请先用 `docker ps` 确认替换）。

### 2.1 检查系统架构、容器与当前版本

```bash
uname -m
sudo docker ps --format "table {{.Names}}\t{{.Status}}" | grep -E "NAMES|cruzr|adapter|hw"
sudo docker exec walker-uqi_robot.cruzr-1 dpkg -l cruzr-teleop 2>/dev/null || true
```

- 如果已安装 `cruzr-teleop 1.4.0`，可跳过第 3.1 节，直接从 **第 2.2 节** 与 **第 3.2 节** 继续。
- 如果 `uname -m` 为 `aarch64`，请先用第 1 节命令在 `aarch64` 环境重新打包 `arm64.deb`，切勿直接安装 `amd64.deb`。

### 2.2 必核项 1：单机真实关节软限位

仓库默认 `/opt/cruzr_teleop/config/robot/cruzr_s2_joint_limits.yaml` 注释注明来源于旧机 `0947`。在 `0980` 上线前，请对照 `0980` 底层运控的关节限位表逐轴核对：

```bash
# 查看遥操侧当前限位
sudo docker exec walker-uqi_robot.cruzr-1 cat /opt/cruzr_teleop/config/robot/cruzr_s2_joint_limits.yaml
# 在运控/硬件容器中查找 0980 实际限位表（不同镜像路径可能略有差异）
sudo docker exec walker-motion.hw-1 find /opt/walker -name "*joint*limit*.yaml" -o -name "joints.yaml" 2>/dev/null
```

如某关节在 `0980` 上的软限位比 `cruzr_s2_joint_limits.yaml` 更窄，必须按 `0980` 实际值收紧，避免 IK 输出触碰底层硬/软限位报错。

### 2.3 必核项 2：URDF 末端夹爪惯量（防重复计入）

`cruzr_s2_lz2fg.urdf`（位于 `/opt/cruzr_teleop/model/cruzr_s2_lz2fg_description/urdf/cruzr_s2_lz2fg.urdf`）历史版本曾同时保留旧执行器 `L/R_grasp_actuator`（`0.97 kg`）和新夹爪质量，导致重力模型严重失真。`1.4.0` 已按 `6214` 实装夹爪修正如下：

- `L/R_grasp_actuator`：`mass="0.00001"`（已清零）
- `L/R_lz2fg_{left,right}_finger_link`：`mass="0.00001"`（已并入基座）
- `L/R_lz2fg_base_link`：`mass="1.8742"`，`origin xyz="-0.0018 0.0108 0.1264"`（对应新款 `LZ2FG / LPG-300-60` + 5 mm 硅胶 + D405 相机支架整体在 `sixforce_link` 坐标系下的总重与质心）

**分支判断**：
- **情况 A（`0980` 与 `6214` 同款夹爪及支架）**：确认上述数值即可，直接进入第 3 节。
- **情况 B（`0980` 换装了不同夹爪/灵巧手或增减了配重）**：
  1. 将单侧“六维力传感器法兰面以下”的所有末端组件整体称重得到质量 $m_{\text{ee}}$（kg），并估算/从 CAD 读取其质心相对 `L/R_sixforce_link` 的坐标 $(x_c, y_c, z_c)$（m）；
  2. 确认 `L/R_grasp_actuator` 和手指 link 质量均为 `0.00001`，仅将 $m_{\text{ee}}$ 与 $(x_c, y_c, z_c)$ 写入 `L_lz2fg_base_link` 与 `R_lz2fg_base_link` 的 `<inertial>` 块；
  3. 再执行第 4 节重力标定（标定系数会吸收剩余臂体与线束误差，但末端主质量必须先写对，否则跨姿态重力比例会漂移）。

---

## 3. 部署 Phase-4 (`1.4.0`) 与 `adapter-1` 底层配置

### 3.1 备份并安装 `cruzr-teleop_1.4.0_amd64.deb`

将 `cruzr-teleop_1.4.0_amd64.deb` 拷贝到 `0980` 运控主机 `/tmp/` 后执行：

```bash
# 1. 拷贝安装包进入容器并备份原始配置
sudo docker cp /tmp/cruzr-teleop_1.4.0_amd64.deb walker-uqi_robot.cruzr-1:/tmp/
sudo docker exec walker-uqi_robot.cruzr-1 bash -c '
  set -eo pipefail
  if [ ! -d /opt/cruzr_teleop.bak_init ]; then
    cp -a /opt/cruzr_teleop /opt/cruzr_teleop.bak_init
    echo "BACKUP_OK: /opt/cruzr_teleop.bak_init"
  fi
  dpkg -i /tmp/cruzr-teleop_1.4.0_amd64.deb
  LD_LIBRARY_PATH=/opt/cruzr_teleop/lib:/opt/uqi-robomatrix/uqi-robomatrix-public-interface/lib:/opt/ros/humble/lib \
    ldd /opt/cruzr_teleop/bin/cruzr_pico_teleop | grep "not found" && exit 1 || echo "LDD_CLEAN"
'

# 2. 重启容器使 1.4.0 生效
sudo docker restart walker-uqi_robot.cruzr-1
sleep 8

# 3. 检查启动日志与单线程 RT (应仅有一条 FF 55 线程)
sudo docker logs --tail 20 walker-uqi_robot.cruzr-1
TELEOP_PID=$(pgrep -f "^/opt/cruzr_teleop/bin/cruzr_pico_teleop" | head -n 1)
ps -Lp "$TELEOP_PID" -o tid,cls,rtprio,psr,comm | awk 'NR==1 || $2=="FF"'
```

预期输出中应包含：
- `控制模式: MIT (柔顺, 适合按压接触) | vel_ff=0.85 dyn_ff=0.00(≤4.0Nm) w0=24.0 extrap=6ms | YAML覆盖: kp=1 kd=1 g=1 | carry_trim=0`
- `RoboticsServiceProcess` 与 `cruzr_pico_teleop` 均在线；`cruzr_pico_teleop` 仅有 **1 条** 线程为 `FF 55`（其余线程为 `TS`）。

### 3.2 配置 `adapter-1`（MIT/PVT 模式、50 Nm 力矩放宽、入站线程提权）

> **为什么必须改这 3 项**：
> 1. `cmd_mc_mode=pvt` 才会透传 MIT 刚度/阻尼/前馈力矩；
> 2. 出厂默认 `cmd_effort_limit=20.0 Nm`（甚至 `35.0 Nm`）会直接截断重夹爪的重力前馈——`6214` 实测右臂仅侧举 33° 肩滚转就需 `37.7 Nm`，平举需 `45~50 Nm`（电机额定 `80 Nm`），必须放宽至 **`50.0 Nm`**；
> 3. `adapter-1` 的 ROS 2 接收线程（`uqi_cmdin` / `recv` / `recvUC`）默认是普通调度 `SCHED_OTHER`，会被其他线程抢占出 `10~26 ms` 的 `CAUSE=IN_UNEVEN` 毛刺，提至 **`SCHED_FIFO 60`** 后毛刺清零至 `4.06 ms`。

```bash
# 1. 备份并精准修改 adapter-1 的 cmd_effort_limit 为 50.0 Nm
sudo docker exec -i walker-uqi_robot.adapter-1 bash <<'SCRIPT'
set -eo pipefail
BASE=/opt/uqi-robomatrix/uqi-robomatrix-sensor-adapter/current/install/share/ubtech_sensor_adapter
LAUNCH="$BASE/launch/bridge/cruzr_cmd_bridge.launch.py"
SAFETY="$BASE/config/defaults/safety.yaml"
[ -f "${LAUNCH}.bak_init" ] || cp -a "$LAUNCH" "${LAUNCH}.bak_init"
[ -f "${SAFETY}.bak_init" ] || cp -a "$SAFETY" "${SAFETY}.bak_init"
python3 - <<'PY'
import re
from pathlib import Path
base = Path("/opt/uqi-robomatrix/uqi-robomatrix-sensor-adapter/current/install/share/ubtech_sensor_adapter")
launch = base / "launch/bridge/cruzr_cmd_bridge.launch.py"
safety = base / "config/defaults/safety.yaml"
s = launch.read_text()
s2, n1 = re.subn(
    r"(DeclareLaunchArgument\(\s*['\"]cmd_effort_limit['\"][^)]*?default_value\s*=\s*['\"])[0-9.]+(['\"])",
    r"\g<1>50.0\2",
    s,
    flags=re.S,
)
assert n1 >= 1, "cmd_effort_limit not found in cruzr_cmd_bridge.launch.py"
launch.write_text(s2)
y = safety.read_text()
y2, n2 = re.subn(r'(cmd_effort_limit:\s*"?)[0-9.]+("?)', r"\g<1>50.0\2", y)
assert n2 >= 1, "cmd_effort_limit not found in safety.yaml"
safety.write_text(y2)
print(f"UPDATED launch={n1}, safety={n2}")
PY
grep -n "cmd_effort_limit" "$LAUNCH" "$SAFETY"
SCRIPT

# 2. 切换/重载命令桥为 pvt 模式（如当前已是 pvt 也会重载使 50.0 生效）
sudo docker exec walker-uqi_robot.adapter-1 uqi mode pvt -y
sleep 4

# 3. 核验 adapter-1 生效参数
sudo docker exec walker-uqi_robot.adapter-1 bash -c '
  LATEST=$(ls -t /tmp/launch_params_* 2>/dev/null | head -n 1)
  echo "PARAMS_FILE=$LATEST"
  grep -E "cmd_mc_mode|cmd_effort_limit|stream_blend|enable_cmd_bridge" "$LATEST"
'

# 4. 提升 adapter-1 入站线程至 SCHED_FIFO 60（每次重启 adapter-1 后需重跑一次！）
sudo bash -c '
  ADAPTER_PID=$(pidof uqi_middleware_cruzr_shm_bridge_node)
  echo "ADAPTER_PID=$ADAPTER_PID"
  for tid in $(ps -Lp "$ADAPTER_PID" -o tid=,comm= | awk "\$2==\"uqi_cmdin\" || \$2==\"recv\" || \$2==\"recvUC\" {print \$1}"); do
    chrt -f -p 60 "$tid"
  done
  ps -Lp "$ADAPTER_PID" -o tid,cls,rtprio,psr,comm | grep -E "TID|uqi_cmd|recv"
'

# 5. 验证 ROS 2 命令通道 Pub/Sub 连通（预期 Publisher=1, Subscription=1）
sudo docker exec walker-uqi_robot.cruzr-1 bash -c \
  'source /opt/ros/humble/setup.bash && ros2 topic info /robot/topic/rdap/mc/whole_body/cmd'
```

> **持久性提示**：`chrt -f -p 60` 为运行时修改，每次重启 `walker-uqi_robot.adapter-1` 或执行 `uqi mode` 后需重新运行第 4 步（建议后续由部署同事将该段加入宿主机的 `uqi_adapter_entrypoint.sh` 或开机自启脚本）。

---

## 4. 重力补偿两阶段标定 SOP（核心流程）

标定原理：实时重力前馈公式为 $\tau_{\text{ff}, i}(q) = k_i \cdot \tau_{\text{urdf}, i}(q)$。通过**阶段 A（6 姿态只读静态拟合）**得到跨姿态基准系数，再通过**阶段 B（B 键复位闭环精修）**把稳态残差压进谐波静摩擦死区以内。

### 4.1 阶段 A：6 姿态静态重力粗标（只读采样，安全无侵入）

**前置条件**：
- 确认双臂完全悬空、**不接触桌面、油箱或任何支架**；
- 先把 `gravity_coeffs` 保持默认或 6214 初值即可（采样脚本只读 `/robot/topic/rdap/mc/whole_body/state` 的真实 `(q, tau_meas)`，不发控制指令）。

在 `0980` 运控主机启动交互式标定工具：

```bash
sudo docker exec -it walker-uqi_robot.cruzr-1 bash -c '
  source /opt/ros/humble/setup.bash
  source /opt/uqi-robomatrix/uqi-robomatrix-public-interface/local_setup.bash
  python3 /opt/cruzr_teleop/bin/calibrate_gravity_coeffs.py \
    --collect \
    --duration 1.0 \
    --reg 0.25 \
    --urdf /opt/cruzr_teleop/model/cruzr_s2_lz2fg_description/urdf/cruzr_s2_lz2fg.urdf \
    --samples /tmp/cruzr_0980_gravity_samples.json
'
```

一名同事佩戴 Pico 手柄依次摆出以下 **6 个静态姿态**，另一名同事在终端按 **Enter** 采 1 秒均值（也可一人操作：摆好姿态后按 **`左 Grip + 菜单键` 暂停定死**，或按 **`X` / `Y` 键锁臂**，再回电脑按 Enter）：

| 序号 | 标定姿态 | 重点激励关节 | 操作要点 |
| --- | --- | --- | --- |
| **Pose 1** | 按 **B 键复位位**（垂肘预备位） | 基准参考位 | 复位停稳后再按 Enter |
| **Pose 2** | 双臂**向前水平伸直** | `shoulder_pitch`, `elbow_roll`, `wrist_pitch` | 尽量伸展至常规作业前伸位，停稳 1–2 秒 |
| **Pose 3** | 双臂**向左右侧平举**（尽可能抬平） | `shoulder_roll`, `shoulder_yaw` | **最容易手抖污染！务必按暂停定死（`max|dq| ≈ 0`）后再采** |
| **Pose 4** | 双臂**屈肘 90° 抬高至胸/额前并翻腕** | `elbow_roll`, `wrist_pitch`, `wrist_roll` | 激发手腕与小臂不同俯仰角 |
| **Pose 5** | 双臂**自然偏下垂、前臂微前伸** | 低位反向受力 | 覆盖低位重力方向，抵消单向静摩擦偏置 |
| **Pose 6** | 双臂**前伸 + 小臂内外旋 45°** | `shoulder_yaw`, `elbow_yaw`, `wrist_roll` | 激发偏航与滚转轴 |

采满 6 组后输入 **`q` + Enter**，脚本会自动输出各关节拟合表与建议的 YAML 数组。

**拟合结果人工审核规则（不可盲目照抄脚本原始输出）**：
1. **检查激励量 `max|g_urdf|`** 与左右臂对称性（`j4` vs `j11`、`j5` vs `j12`、`j7` vs `j14`、`j9` vs `j16`）：
   - **高激励关节**（`max|g_urdf| ≥ 4.0 Nm`，通常为 `shoulder_pitch/roll`、`elbow_roll`、`wrist_pitch`）：左右臂同类型关节拟合值差异正常应在 `±0.10` 以内；若相差过大，说明某一姿态手抖或碰到物体，需重采对应姿态。通常建议对左右臂取对称均值，合理区间 **`1.05 ~ 1.40`**。
   - **低激励关节**（`max|g_urdf| < 4.0 Nm`，通常为 `shoulder_yaw`、`elbow_yaw`、`wrist_roll`）：容易被静摩擦带偏（如飙到 `1.5+`），务必**保守限幅在 `1.00 ~ 1.15`**。
   - **腰部升降/头部**（`j0-3`, `j18-19`）：沿用 `[0.80, 0.80, 0.80, 0.00]` 与 `[0.00, 0.00]`。
2. 将审核后的 20 维数组写入 `/opt/cruzr_teleop/config/project/teleop_s2_lz2fg.yaml` 的 `control.gravity_coeffs`（免重编），并重启 `walker-uqi_robot.cruzr-1`。

### 4.2 阶段 B：B 键复位闭环精修（压实静差）

阶段 A 采的是开环电流估算力矩，实机仍可能因谐波摩擦滞回残留 `15~30 mrad` 静差。按如下步骤做 1–2 轮闭环精修：

1. 重启 `cruzr-1` 后连上 Pico，在双臂悬空状态下**连续执行 2 次 B 键复位**（每次等复位完成提示）。
2. 拉取 `cruzr-1` 日志查看逐关节残差与积分 `trim`：
   ```bash
   sudo docker logs --tail 60 walker-uqi_robot.cruzr-1 | grep -E "到位确认|reset"
   ```
   日志格式示例：
   `[手臂] 到位确认通过 | 误差 ≤ 0.010 rad 持续 0.3s j4:err=-5.2mrad/trim=-1.10Nm j7:err=-8.4mrad/trim=-2.40Nm`
3. **精确修正法则**（源于源码 `teleop_node.cpp` 中 `e = goal - q_fb`、`tau_hold = k * g_goal + trim`）：
   - **`trim` 与 `g_goal` 同号**（说明积分器不得不顺着重力补偿方向额外加力）→ 当前重力**欠补**，需**调大**对应关节 `gravity_coeffs`；
   - **`trim` 与 `g_goal` 异号**（说明积分器不得不反推压回）→ 当前重力**过补**，需**调小**对应关节 `gravity_coeffs`；
   - 定量步长公式：$\Delta k_j \approx \frac{\text{trim}_j}{g_{\text{goal}, j}}$（单次微调建议限制在 `±0.05 ~ ±0.10`）。
   - `reset_pose` 处各主关节 `g_goal` 符号参考（同 `LZ2FG` 构型）：
     - `L_sh_pitch (j4)`: **`+`**（~`+21 Nm`）｜ `R_sh_pitch (j11)`: **`-`**（~`-21 Nm`）
     - `L_sh_roll (j5)`: **`-`**（~`-6 Nm`）｜ `R_sh_roll (j12)`: **`-`**（~`-6 Nm`）
     - `L_el_roll (j7)`: **`-`**（~`-21 Nm`）｜ `R_el_roll (j14)`: **`-`**（~`-21 Nm`）
     - `L_wr_pitch (j9)`: **`-`**（~`-9 Nm`）｜ `R_wr_pitch (j16)`: **`+`**（~`+9 Nm`）
4. 修改 `teleop_s2_lz2fg.yaml` → `sudo docker restart walker-uqi_robot.cruzr-1` → 再测 B 键复位，直到 6 个主肩/肘关节稳态残差收敛至 **`≤ 0.015 rad`** 且 `trim` 幅值明显下降。

> **参考值（`6214` 最终标定结果，仅供量级对照，切勿跳过 `0980` 实标）**：  
> `gravity_coeffs: [0.80, 0.80, 0.80, 0.00, 1.18, 1.28, 1.28, 1.30, 1.15, 1.30, 1.15, 1.18, 1.28, 1.28, 1.30, 1.15, 1.30, 1.15, 0.00, 0.00]`

---

## 5. MIT 遥操参数基线与按症调参手册

配置文件路径（容器内）：`/opt/cruzr_teleop/config/project/teleop_s2_lz2fg.yaml`（所有 `control.*`、`ik_solver.*`、`reset_settle.*` 均支持**免编译热修改，重启 `cruzr-1` 即生效**）。

### 5.1 Phase-4 推荐基线配置（`0980` 起调模板）

```yaml
control_mode: mit

control:
  vel_ff_scale: 0.85         # MIT 速度前馈 [0, 1]：运动时抵消 85% 阻尼拖拽，静止为 0
  tracker_omega: 24.0        # 临界阻尼跟踪器带宽 (rad/s)
  target_extrap_max_s: 0.006 # 250Hz 帧间微外推上限 (s)
  dyn_ff_scale: 0.0          # 默认关闭，杜绝静止期噪声脉冲
  dyn_ff_max_nm: 4.0
  ctrl_rt_priority: 55       # 仅 250Hz 控制线程 SCHED_FIFO 55 (< adapter 60/69 < 运控 70)
  kp: [800.0, 800.0, 800.0, 60.0,
       150.0, 150.0, 130.0, 150.0,  95.0, 130.0,  95.0,
       150.0, 150.0, 130.0, 150.0,  95.0, 130.0,  95.0,
        25.0,  25.0]
  kd: [180.0, 135.0,  90.0, 10.0,
        24.0,  24.0,  18.0,  22.0,  14.0,  18.0,  14.0,
        24.0,  24.0,  18.0,  22.0,  14.0,  18.0,  14.0,
         4.0,   4.0]
  # gravity_coeffs 填入第 4 节在 0980 上标定并精修后的 20 维数组

ik_solver:
  damping: 0.02
  max_iter: 6
  dt: 1.0
  max_dq: 0.8
  max_joint_vel: 3.14
  max_joint_acc: 10.0
  pos_tol: 0.008
  rot_tol: 0.025
  ik_log_enabled: false

reset_settle:
  tol: 0.01
  hold_s: 0.3
  timeout_s: 2.5
  ki: 300.0
  trim_max: 10.0
  carry_trim_to_teleop: false  # 严禁改为 true！防止复位积分偏置带入遥操反推
```

### 5.2 按现场手感/波形反查调参表

| 现场现象 | 物理根因 | 建议调整（仅改 YAML，重启 `cruzr-1`） | 安全上下限 |
| --- | --- | --- | --- |
| **静止时 1.0–1.5 Hz 慢速上下抽动/晃动** | 谐波静动摩擦跌落（Stribeck 粘滑）压不住，或 `dyn_ff` 噪声踢出死区 | 确认 `dyn_ff_scale: 0.0`；将晃动关节（多为肩/肘）`kd` 从 `20` 升至 `24~26` | 肩/肘 `kd ≤ 28`，腕 `kd ≤ 20` |
| **静止时电机发出高频啸叫或细密微颤** | 编码器微分噪声放大，单机阻尼裕度偏紧 | 对应关节 `kd` 回调 `2~4`（如 `24 → 20`） | 肩/肘 `kd ≥ 16` |
| **自由空间挥动发沉、拖手滞后** | 阻尼拖拽过重或 `vel_ff_scale` 过低 | 保持 `vel_ff_scale: 0.85`（最多调至 `0.90`）；确认 `adapter-1` 无 `IN_UNEVEN` | **`vel_ff_scale` 严禁 > `0.92`**（防超调发散） |
| **按压油箱力度偏软（推不动）或偏硬（易撞弹/过流）** | MIT 静态按压刚度仅由 `kp` 决定（静止时 `v=0`，与 `vel_ff` 无关） | 柔顺偏软 `kp=130` / 标准推荐 `kp=150` / 偏硬 `kp=180`（同比例微调肘/腕） | 柔顺按压 `kp ∈ [120, 180]` |
| **B 键复位报 `到位确认超时`** | 重力残差未清干净，或 `ki` 爬坡太慢冲不破静摩擦 | 优先按第 4.2 节精修 `gravity_coeffs`；其次可将 `reset_settle.ki` 调至 `300~350`、`timeout_s: 2.5~3.0` | `trim_max ≤ 10.0`，`carry_trim_to_teleop` 必为 `false` |
| **某关节挥动过慢或起停顿挫** | `tracker_omega` 过低或过高 | 标准 `24.0`；偏肉可试 `26.0`，顿挫回落 `20.0` | `[18.0, 28.0]` |

---

## 6. 量化验收流程与签收门禁

完成部署与标定后，**必须跑完以下 3 项只读量化核验**，全部达标方可交由数采/业务团队使用。

### 6.1 12 秒同步波形测试（静止稳定性 + 侧平举对称性）

**动作流程**：
1. 遥操员先按一次 **B 键复位**；
2. 双手自然垂肘齐平，按 **`左 Grip + 菜单键`** 启用遥操；
3. 电脑端执行下方只读抓波命令（不发任何控制指令），遥操员同步配合：
   - **前 6 秒（`0~6 s`）**：双手悬空保持**完全静止不动**；
   - **后 6 秒（`6~12 s`）**：双手齐平向两侧平稳**侧平举至水平**并保持 2 秒。

```bash
# 1. 在容器内写入只读抓波诊断脚本（与宿主机 /tmp 是否挂载无关）
sudo docker exec -i walker-uqi_robot.cruzr-1 tee /tmp/diag_wave.py > /dev/null <<'EOF'
#!/usr/bin/env python3
import json, time
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_interface.msg import JointsControl, JointsState

DURATION = 12.0
rclpy.init()
node = Node("diag_wave_recorder")
t0 = time.monotonic()
cmds, states = [], []

def cb_cmd(msg):
    t = time.monotonic() - t0
    q, dq, tau, kp, kd = {}, {}, {}, {}, {}
    for c in msg.cmds:
        q[c.id], dq[c.id], tau[c.id] = float(c.q), float(c.dq), float(c.tau)
        kp[c.id], kd[c.id] = float(c.kp), float(c.kd)
    cmds.append((t, q, dq, tau, kp, kd))

def cb_state(msg):
    t = time.monotonic() - t0
    q, dq, tau = {}, {}, {}
    for s in msg.states:
        q[s.id], dq[s.id], tau[s.id] = float(s.q), float(s.dq), float(s.tau)
    states.append((t, q, dq, tau))

node.create_subscription(JointsControl, "/robot/topic/rdap/mc/whole_body/cmd", cb_cmd, 50)
node.create_subscription(JointsState, "/robot/topic/rdap/mc/whole_body/state", cb_state, QoSPresetProfiles.SENSOR_DATA.value)

while time.monotonic() - t0 < DURATION:
    rclpy.spin_once(node, timeout_sec=0.005)

node.destroy_node()
rclpy.shutdown()
Path("/tmp/diag_wave.json").write_text(json.dumps({"cmds": cmds, "states": states}))
print(f"RECORDED {DURATION:.1f}s | cmds={len(cmds)} | states={len(states)}")

NAMES = {
    4: "L_sh_pitch", 5: "L_sh_roll", 6: "L_sh_yaw", 7: "L_el_roll", 8: "L_el_yaw", 9: "L_wr_pitch", 10: "L_wr_roll",
    11: "R_sh_pitch", 12: "R_sh_roll", 13: "R_sh_yaw", 14: "R_el_roll", 15: "R_el_yaw", 16: "R_wr_pitch", 17: "R_wr_roll",
}

def stats_window(t_lo, t_hi, label):
    c_win = [x for x in cmds if t_lo <= x[0] <= t_hi]
    s_win = [x for x in states if t_lo <= x[0] <= t_hi]
    print(f"\n=== {label} [{t_lo:.1f}s..{t_hi:.1f}s] (cmds={len(c_win)}, states={len(s_win)}) ===")
    if not c_win or not s_win:
        print("  NO DATA IN WINDOW")
        return
    print("ID  Name        q_cmd_p2p  q_fb_p2p  dq_cmd_p2p tau_cmd_p2p tau_fb_p2p | q_cmd_min  q_fb_min  tau_cmd_avg tau_fb_avg | osc_Hz")
    for j in range(4, 18):
        qc = [x[1][j] for x in c_win if j in x[1]]
        dc = [x[2][j] for x in c_win if j in x[2]]
        tc = [x[3][j] for x in c_win if j in x[3]]
        qf = [x[1][j] for x in s_win if j in x[1]]
        tf = [x[3][j] for x in s_win if j in x[3]]
        if not qc or not qf:
            continue
        mean_qf = sum(qf) / len(qf)
        zc = sum(1 for a, b in zip(qf[:-1], qf[1:]) if (a - mean_qf) * (b - mean_qf) < 0)
        dur = max(1e-3, s_win[-1][0] - s_win[0][0])
        hz = zc / (2.0 * dur)
        print(f"{j:2d}  {NAMES[j]:<11} {(max(qc)-min(qc))*1000:8.1f}  {(max(qf)-min(qf))*1000:8.1f}  {max(dc)-min(dc):9.3f}  {max(tc)-min(tc):10.2f}  {max(tf)-min(tf):9.2f} | {min(qc):+8.3f}  {min(qf):+8.3f}  {sum(tc)/len(tc):+10.2f}  {sum(tf)/len(tf):+9.2f} | {hz:5.2f}")

stats_window(0.5, 5.5, "PHASE A: HOLD STILL (first 5s)")
stats_window(6.5, 11.5, "PHASE B: SIDE RAISE (last 5s)")
EOF

# 2. 执行 12 秒抓波
sudo docker exec walker-uqi_robot.cruzr-1 bash -c '
  source /opt/ros/humble/setup.bash
  source /opt/uqi-robomatrix/uqi-robomatrix-public-interface/local_setup.bash
  python3 /tmp/diag_wave.py
'
```

### 6.2 调度周期、跟踪误差与锚定日志核验

抓波结束后立即执行自由空间快慢挥动 + 夹爪开合 + 油箱按压，然后拉取日志核验：

```bash
echo "=== CRUZR-1 心跳 / 锚定 / 复位日志 ==="
sudo docker logs --tail 45 walker-uqi_robot.cruzr-1 | grep -E "频率统计|锚定|到位确认|警告|控制模式"

echo "=== ADAPTER-1 调度与跟踪日志 ==="
sudo docker logs --tail 40 walker-uqi_robot.adapter-1 | grep -E "rate_align|CAUSE=|track"
```

### 6.3 量化验收门禁表（Pass / Fail 标准）

| 验收维度 | 检查来源 | `Ubtrobot-0980` 合格门禁 | `6214` Phase-4 实测参考 |
| --- | --- | --- | --- |
| **遥操 250 Hz 周期抖动** | `cruzr-1` 日志 `Ctrl: ... dt_max` | `dt_max < 4.10 ms` | `4.01 ms`（7500 帧最大抖动 `10 µs`） |
| **`adapter-1` 入站调度** | `adapter-1` 日志 `in win_max` / `CAUSE=` | `win_max < 5.0 ms`，`spikes=0`，`CAUSE=OK_SCHED` | `4.06~4.07 ms`，`spikes=0`，`OK_SCHED` |
| **事件驱动 IK 刷新率** | `cruzr-1` 日志 `IK: ... Hz` | 活跃遥操期 `≥ 140 Hz` | `149~153 Hz` |
| **静止期手臂晃动 `q_fb_p2p`** | `diag_wave.py` PHASE A（肩/肘） | `< 10.0 mrad`（肉眼纹丝不动） | `0.0~0.8 mrad` |
| **静止期力矩噪声 `tau_cmd_p2p`** | `diag_wave.py` PHASE A（全臂） | `< 1.0 Nm` | `0.01~0.32 Nm` |
| **自由空间跟踪误差 `\|cmd-fb\|` p95** | `adapter-1` 活跃遥操窗 | `≤ 0.045 rad`（`~2.5°`） | `L: 0.025~0.033 / R: 0.035~0.041 rad` |
| **B 键避障复位最大残差** | `cruzr-1` 日志 `到位确认` | 全臂 `≤ 0.025 rad`（6 肩部关节 `< 0.015 rad`） | `0.020 rad`（6 肩部 `< 0.008 rad`） |
| **侧平举对称性** | `cruzr-1` 锚定日志 + `diag_wave.py` PHASE B | 启用瞬间 `\|Δz\| < 0.08 m`；左右 `sh_roll` 同步可达 `-0.9 rad` | 左右同步 `-0.95 rad` |
| **柔顺按压与夹爪开合** | 实机按压体验 + 夹爪扳机切换 | 可稳定按出 `30~50 N`、无电机过流报警、无猛弹；左右扳机开合正常 | 达标 |

---

## 7. 6214 实踩 Top-6 避坑清单与快速排障

| 编号 | 常见故障现象 | 真实根因 | 现场 10 秒排查/修复方法 |
| --- | --- | --- | --- |
| **坑 1** | 重启 `cruzr-1` 后 Pico 死活连不上 | `RoboticsServiceProcess` 被强杀后遗留单实例锁文件 | `1.4.0` 已在 `run_teleop.sh` 内自动清理；若遇异常手动清理 `/tmp/RoboticsServiceProcess_Single_Name` 与 `/root/.local/share/PICOBusinessSuitData/lockfile` 后重启容器 |
| **坑 2** | 遥操发卡顿、日志疯狂报 `CAUSE=IN_UNEVEN (10~26 ms)` | 重启 `adapter-1` 后入站线程掉回 `SCHED_OTHER` | 立刻重跑第 3.2 节第 4 步 `chrt -f -p 60` 并确认 `ps -Lp` 显示 `FF 60` |
| **坑 3** | 侧平举举不起来，或一举臂肩部明显发沉下垂 | `adapter-1` 的 `cmd_effort_limit` 仍停留在出厂 `20.0` 或 `35.0 Nm` | 检查 `/tmp/launch_params_*` 中 `cmd_effort_limit` 是否确为 `50.0` |
| **坑 4** | 启用后双手齐平侧举，但左手明显比右手矮 15–25 cm | 按 `左 Grip + 菜单键` 启用瞬间，操作者习惯抬高左手导致锚定零点不对称 | 查 `cruzr-1` 日志是否打印 `启用瞬间左右手高度不对称 (\|Δz\| > 0.08m)`；先暂停，双手齐平垂肘再重新启用 |
| **坑 5** | 侧平举超过一定角度，单侧机械臂突然回抽 | 手柄移出 Pico 头显广角相机 FOV 导致单侧追踪丢失回拉 | 临时把 `ik_solver.ik_log_enabled` 改 `true` 核对原始 Pico 腕部坐标，提醒操作员保持手柄在视野斜前方 |
| **坑 6** | 标定后 `shoulder_roll` 依然严重欠补 | Pose 3 侧平举采样时人手在晃动（非完全静止） | 务必在侧平举到位后按 `左 Grip + 菜单键` 暂停定死，再采 1 秒静态样本重新拟合 |

---

## 8. 一键回滚与 `Ubtrobot-0980` 交付签收表

### 8.1 一键回滚命令（如现场需紧急恢复旧状态）

```bash
# 1. 回滚 cruzr-1 至升级前原版
sudo docker exec walker-uqi_robot.cruzr-1 bash -c 'rm -rf /opt/cruzr_teleop && cp -a /opt/cruzr_teleop.bak_init /opt/cruzr_teleop'
sudo docker restart walker-uqi_robot.cruzr-1

# 2. 若需紧急切回刚性 CSP 模式（兜底用，失去柔顺按压能力）
sudo docker exec walker-uqi_robot.cruzr-1 sed -i 's/^control_mode:.*/control_mode: csp/' /opt/cruzr_teleop/config/project/teleop_s2_lz2fg.yaml
sudo docker restart walker-uqi_robot.cruzr-1
sudo docker exec walker-uqi_robot.adapter-1 uqi mode csp -y
```

### 8.2 `Ubtrobot-0980` 标定结果签收记录表（请填好归档）

> 填妥后请随 `teleop_s2_lz2fg.yaml` 与 `/tmp/cruzr_0980_gravity_samples.json` 一并归档，后续 Real2Sim 仿真标定可直接复用此表参数。

- **机器编号**：`Ubtrobot-0980` ｜ **运控主机 IP / 架构**：`________________ / ________`
- **标定日期**：`2026-__-__` ｜ **执行人 / 复核人**：`__________ / __________`
- **末端夹爪配置**：`[ ] 同 6214 新款 LZ2FG (1.8742 kg)` / `[ ] 其他（注明质量与质心）：____________`
- **`cruzr-teleop` 版本**：`1.4.0 (b061e8d)` ｜ **`adapter-1` 模式与限幅**：`pvt` / `50.0 Nm` / `uqi_cmdin FF 60` (`[ ] 已确认`)
- **关节限位核对**：`[ ] 已与 0980 运控 joints.yaml 一致`（如有差异注明：________________________）
- **最终 `gravity_coeffs`（20 维）**：
  ```yaml
  gravity_coeffs: [
    0.80, 0.80, 0.80, 0.00,
    ____, ____, ____, ____, ____, ____, ____,
    ____, ____, ____, ____, ____, ____, ____,
    0.00, 0.00
  ]
  ```
- **最终 `kp` / `kd` / `vel_ff_scale`**（若相对默认模板有调整请写明）：`____________________________`
- **量化验收实测值**：
  - `Ctrl dt_max`: `_____ ms` ｜ `adapter in win_max`: `_____ ms` (`spikes=___`, `CAUSE=________`)
  - 静止 `q_fb_p2p` (L/R_sh_pitch): `____ / ____ mrad` ｜ 静止 `tau_cmd_p2p`: `_____ Nm`
  - 自由空间 `|cmd-fb|` p95 (L/R): `____ / ____ rad` ｜ B 键复位最大残差: `_____ rad`
  - 侧平举左右 `sh_roll` 峰值: `____ / ____ rad` ｜ 油箱按压与夹爪测试: `[ ] 通过`
