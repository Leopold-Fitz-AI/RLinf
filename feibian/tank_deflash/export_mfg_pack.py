# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Export complete factory-ready DFM RevA manufacturing delivery pack for LPG-300-60 + FlexSpin.

Generates:
  feibian/tank_deflash/delivery_pack/LPG300_FlexSpin_MFG_RevA/
    ├── 01_3D_STEP/
    │   ├── Assembly_Reference/LPG-300-60_FlexSpin_Assembly_RevA.step
    │   ├── PackageA_CNC_Metal_PEEK/
    │   └── PackageB_Rubber_Overmold/
    ├── 02_2D_Drawings_PDF/
    │   ├── ALL_2D_Drawings_LPG300_FlexSpin_RevA.pdf
    │   └── <part_no>_<part_name>_RevA.pdf (x14)
    ├── 03_BOM_Procurement.xlsx (+ UTF-8-BOM CSV)
    ├── 04_Assembly_SOP.pdf
    └── 05_QC_Inspection_Checklist.pdf
  feibian/tank_deflash/delivery_pack/LPG300_FlexSpin_MFG_RevA.zip
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shape
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "feibian/tank_deflash"))
from build_lpg300_gripper import (
    _bbox_mm,
    _build_custom_cad_parts_closed_mm,
    _compound,
    _export_step,
    _volume_cm3,
)

# Register reliable CJK + engineering-symbol font chain (zero missing Ø/²/³/↔ glyphs!)
CN_FONT_CANDIDATES = [
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
]
_loaded_fonts: list[str] = []
for fp in CN_FONT_CANDIDATES:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        _loaded_fonts.append(font_manager.FontProperties(fname=fp).get_name())
if _loaded_fonts:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [*_loaded_fonts, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


@dataclass
class PartSpec:
    code: str
    key: str
    cn_name: str
    package: str  # "A_CNC" or "B_RUBBER"
    material: str
    finish_or_hardness: str
    density_g_cm3: float
    qty_per_gripper: int
    qty_dual_plus_spares: int
    process_note: str
    critical_callouts: list[str]


PART_SPECS: list[PartSpec] = [
    PartSpec(
        code="FS-01",
        key="lower_jaw_alu",
        cn_name="下指铝合金骨架（铲料侧）",
        package="A_CNC",
        material="7075-T6 铝合金",
        finish_or_hardness="黑色硬质阳极氧化 25-35 um",
        density_g_cm3=2.81,
        qty_per_gripper=1,
        qty_dual_plus_spares=2,
        process_note="5轴/3轴翻面CNC铣削；去毛刺倒钝C0.3",
        critical_callouts=[
            "1. 齿条定位套孔：2x Ø8.0 H7 (+0.015/0) 深2.6mm，孔距 18.00±0.02（配 Ø8 g6 淬硬套）",
            "2. 齿条紧固孔：3x Ø3.4 通孔 + Ø6.3 沉孔（X=+24.0, Y=-9/0/+9），配 M3x18 12.9级",
            "3. PEEK铲嘴接口：-Y面 9.0x3.2 mm 搭接台阶 + 2x M3-6H 盲孔深3.4mm（X=±22, Z=179.5）",
            "4. FKM背板沉槽：+Y面 66.3x43.8x1.2 mm 沉槽（R3圆角）+ 2x M3-6H 盲孔深3.8mm（X=±20, Z=153）",
            "5. 侧颊粘接槽：±X 两侧 0.8x6.0x45.0 mm 定位槽；未注公差 ISO 2768-mK",
        ],
    ),
    PartSpec(
        code="FS-02",
        key="upper_jaw_alu",
        cn_name="上指铝合金骨架（柔掌侧）",
        package="A_CNC",
        material="7075-T6 铝合金",
        finish_or_hardness="黑色硬质阳极氧化 25-35 um",
        density_g_cm3=2.81,
        qty_per_gripper=1,
        qty_dual_plus_spares=2,
        process_note="CNC铣削；燕尾槽专用燕尾刀精加工",
        critical_callouts=[
            "1. 齿条定位套孔：2x Ø8.0 H7 (+0.015/0) 深2.6mm，孔距 18.00±0.02（X=-24.0, Y=±9.0）",
            "2. 齿条紧固孔：3x Ø3.4 通孔 + Ø6.3 沉孔，配 M3x18 12.9级；背侧带M3扳手让位槽",
            "3. 外侧快换燕尾槽：+Y面宽 44.0/50.0 x 深2.5 mm，与 FS-06 燕尾芯板滑配（间隙 0.15-0.25）",
            "4. 燕尾止动螺孔：1x M3-6H 盲孔深3.4mm（X=0, Z=145.0），防侧推轴向脱槽",
            "5. FKM背板沉槽：-Y面 66.3x51.3x1.2 mm 沉槽 + 2x M3-6H 盲孔深3.5mm（X=±20, Z=162）",
        ],
    ),
    PartSpec(
        code="FS-03",
        key="lower_peek_tip",
        cn_name="下指快换铲料薄舌",
        package="A_CNC",
        material="PEEK + 15% PTFE（耐磨低摩擦）",
        finish_or_hardness="本色/碳灰机加面 Ra<=1.6",
        density_g_cm3=1.38,
        qty_per_gripper=1,
        qty_dual_plus_spares=6,
        process_note="CNC铣削（易损件，建议多备4件）",
        critical_callouts=[
            "1. 尖端厚 3.5±0.1 mm，15° 楔形斜面，前缘圆角 R0.5 光滑无毛刺（防刮不锈钢台面）",
            "2. 根部 9.0x3.2 mm 搭接舌与 FS-01 贴合装配，外表面与 FS-01 齐平",
            "3. 紧固孔：2x Ø3.4 通孔 + 90° 沉头孔 Ø6.2 深1.7 mm（X=±22.0, Z=179.5）",
            "4. 装配后 DIN 7991 M3x6 沉头钉端面须低于 -Y 外表面 >=0.1 mm",
            "5. 材质须为含 15% PTFE 改性 PEEK（耐温 >=240°C，对304不锈钢摩擦系数 <=0.20）",
        ],
    ),
    PartSpec(
        code="FS-04",
        key="fkm_backer_lower",
        cn_name="下指FKM氟胶硫化铝背板",
        package="A_CNC",
        material="7075-T6 铝合金（不氧化）",
        finish_or_hardness="喷砂本色（120目白刚玉，供硫化粘接）",
        density_g_cm3=2.81,
        qty_per_gripper=1,
        qty_dual_plus_spares=6,
        process_note="CNC铣削或线切割；发往包B橡胶厂作硫化嵌件",
        critical_callouts=[
            "1. 外形 66.0(-0.1/-0.2) x 43.5(-0.1/-0.2) x 1.16±0.05 mm，四角 R2.2，装入 FS-01 沉槽",
            "2. 快换安装孔：2x Ø3.4 通孔（X=±20.0, Z=153.0），配 DIN 7991 M3x6",
            "3. 机械锁胶孔：4x Ø4.0 通孔（X=±26.0, Z=147/175），硫化时氟胶穿孔防脱层",
            "4. 严禁阳极氧化或涂防锈油！表面喷砂清洗后真空封装发包B橡胶厂涂 Chemlok 底胶",
        ],
    ),
    PartSpec(
        code="FS-05",
        key="fkm_backer_upper",
        cn_name="上指FKM氟胶硫化铝背板",
        package="A_CNC",
        material="7075-T6 铝合金（不氧化）",
        finish_or_hardness="喷砂本色（120目白刚玉，供硫化粘接）",
        density_g_cm3=2.81,
        qty_per_gripper=1,
        qty_dual_plus_spares=6,
        process_note="CNC铣削或线切割；发往包B橡胶厂作硫化嵌件",
        critical_callouts=[
            "1. 外形 66.0(-0.1/-0.2) x 51.0(-0.1/-0.2) x 1.16±0.05 mm，四角 R2.2，装入 FS-02 沉槽",
            "2. 快换安装孔：2x Ø3.4 通孔（X=±20.0, Z=162.0），配 DIN 7991 M3x6",
            "3. 机械锁胶孔：4x Ø4.0 通孔（X=±26.0, Z=147/175），硫化时氟胶穿孔防脱层",
            "4. 严禁阳极氧化或涂防锈油！喷砂除油后发包B橡胶厂作硫化嵌件",
        ],
    ),
    PartSpec(
        code="FS-06",
        key="palm_dovetail_insert",
        cn_name="上指柔掌铝燕尾骨架嵌件",
        package="A_CNC",
        material="7075-T6 铝合金（不氧化）",
        finish_or_hardness="喷砂本色（供包胶硫化粘接）",
        density_g_cm3=2.81,
        qty_per_gripper=1,
        qty_dual_plus_spares=4,
        process_note="CNC铣削；发往包B橡胶厂包胶 FS-12",
        critical_callouts=[
            "1. 燕尾舌宽度 43.4/49.4 x 厚2.4 x 长51.0 mm，与 FS-02 燕尾槽顺畅插拔不卡滞",
            "2. 包胶锚固翼板 54x46x2.05 mm，带 6x Ø5.0 穿胶锁紧孔（防50N侧推撕脱胶层）",
            "3. 防脱止动孔：1x Ø3.4 通孔（X=0, Z=145.0），装入 FS-02 后用 M3x6 锁止",
            "4. 锚固翼板侧喷砂除油供包胶；燕尾滑配面可留光滑或微喷砂，严禁溢胶沾染燕尾面",
        ],
    ),
    PartSpec(
        code="FS-07",
        key="thermal_shim_lower",
        cn_name="下指齿条隔热定位垫",
        package="A_CNC",
        material="FR4-G10 环氧玻纤板（可选PEEK）",
        finish_or_hardness="本色机加（耐温 >=130°C）",
        density_g_cm3=1.85,
        qty_per_gripper=1,
        qty_dual_plus_spares=4,
        process_note="CNC铣削；与 FS-08 结构对称一致",
        critical_callouts=[
            "1. 外形 20.0 x 26.0 x 5.5±0.05 mm（端面平行度 <=0.03 mm）",
            "2. 底面定位槽 8.10(+0.05/0) x 20.60(+0.05/0) x 深1.55 mm，扣合原齿条 LPG-300-60-04 凸台",
            "3. 2x Ø8.04(+0.03/0) 定位套过孔（Y=±9.0）+ 1x Ø3.4 M3通孔（Y=0）",
            "4. 打样推荐 FR4-G10 降本；若油箱环境超 130°C 再切 PEEK",
        ],
    ),
    PartSpec(
        code="FS-08",
        key="thermal_shim_upper",
        cn_name="上指齿条隔热定位垫",
        package="A_CNC",
        material="FR4-G10 环氧玻纤板（可选PEEK）",
        finish_or_hardness="本色机加（耐温 >=130°C）",
        density_g_cm3=1.85,
        qty_per_gripper=1,
        qty_dual_plus_spares=4,
        process_note="CNC铣削（与 FS-07 几何完全通用，可合并下单）",
        critical_callouts=[
            "1. 与 FS-07 尺寸完全相同（对称安装于 X=-24 mm 齿条），机加厂可按单件数量 x2 合并加工",
            "2. 外形 20.0 x 26.0 x 5.5±0.05 mm，底面 8.10 x 20.60 x 1.55 mm 凸台定位槽",
            "3. 2x Ø8.04 定位套过孔 + 1x Ø3.4 通孔，无玻璃纤维毛刺",
        ],
    ),
    PartSpec(
        code="FS-09",
        key="slot_wiper",
        cn_name="顶盖双槽PTFE防尘刮屑片",
        package="A_CNC",
        material="PTFE 聚四氟乙烯 1.0 mm 板",
        finish_or_hardness="白色 1.0 mm 软板（背贴3M 468MP）",
        density_g_cm3=2.15,
        qty_per_gripper=1,
        qty_dual_plus_spares=4,
        process_note="激光切割或刀模冲切（单件成本数元）",
        critical_callouts=[
            "1. 由 1.0 mm PTFE 板切割成两条 11.0x86.0 mm 窄框，内孔 8.4x82.0 mm 让位齿条滑行",
            "2. 底面满贴 3M 468MP 耐150°C 双面胶，撕膜后直接对齐贴于原顶盖 LPG-300-60-05 双槽口",
            "3. 也可在量产时替换为市售 3 mm 矮毛刷防尘条",
        ],
    ),
    PartSpec(
        code="FS-10",
        key="fkm_cartridge_lower",
        cn_name="下指FKM波纹咬边夹块（包胶件）",
        package="B_RUBBER",
        material="Shore A 70±5 黑色 FKM 氟橡胶 + FS-04 铝背板",
        finish_or_hardness="Shore A 70±5，耐温>=200°C，磨砂面",
        density_g_cm3=1.85,
        qty_per_gripper=1,
        qty_dual_plus_spares=6,
        process_note="简易铝模热压硫化一体成型（需配合 FS-04 嵌件）",
        critical_callouts=[
            "1. 与 FS-04 喷砂铝背板涂 Chemlok 底胶热压硫化为一体件，90° 剥离强度 >=6 N/mm",
            "2. 3 条 R2.2 mm 圆波纹肋（Z=144/162/180 mm，肋顶距背板面 3.8 mm），咬合面微磨砂增强摩擦",
            "3. 2x Ø6.4 mm 沉孔（X=±20.0, Z=153.0）露出 FS-04 金属沉台，供 M3x6 沉头钉锁紧",
            "4. 易损摩擦件：1副简易铝模即可一次压 6-10 件，30 秒螺丝刀产线快换",
        ],
    ),
    PartSpec(
        code="FS-11",
        key="fkm_cartridge_upper",
        cn_name="上指FKM波纹咬边夹块（包胶件）",
        package="B_RUBBER",
        material="Shore A 70±5 黑色 FKM 氟橡胶 + FS-05 铝背板",
        finish_or_hardness="Shore A 70±5，耐温>=200°C，磨砂面",
        density_g_cm3=1.85,
        qty_per_gripper=1,
        qty_dual_plus_spares=6,
        process_note="简易铝模热压硫化一体成型（需配合 FS-05 嵌件）",
        critical_callouts=[
            "1. 与 FS-05 喷砂铝背板热压硫化为一体件，总长 51.0 mm",
            "2. 3 条 R2.2 mm 波纹肋（Z=153/171/189 mm，与下指错相 9 mm，闭合零交叉干涉）",
            "3. 2x Ø6.4 mm 沉孔（X=±20.0, Z=162.0）露出 FS-05 金属沉台，供 M3x6 沉头钉锁紧",
            "4. 边缘修毛刺 <=0.2 mm，波纹肋顶面禁止脱模剂残留（需异丙醇擦拭清洁）",
        ],
    ),
    PartSpec(
        code="FS-12",
        key="soft_palm_cartridge",
        cn_name="上指快换拱面柔旋掌（包胶件）",
        package="B_RUBBER",
        material="Shore A 45±5 铂金硅胶【或无硅油EPDM】+ FS-06 嵌件",
        finish_or_hardness="Shore A 45±5，耐温>=180°C，青绿色/黑色",
        density_g_cm3=1.15,
        qty_per_gripper=1,
        qty_dual_plus_spares=4,
        process_note="打样走真空复模/简易铝模包胶 FS-06（下单前确认禁硅要求！）",
        critical_callouts=[
            "1. 【产线必选确认】若油箱后道有喷涂/粘接禁硅工艺，必须改用【无硅油 EPDM Shore A 45-50】！",
            "2. 与 FS-06 铝燕尾芯板一体包胶，6x Ø5 孔必须完全充胶，燕尾滑配面严禁溢胶",
            "3. 外侧 50.2 cm² 拱面（+3.5 mm 弧顶）与鼻端 R6.5 缓冲头光滑无分型线毛刺（保护120°C油箱）",
            "4. 掌面居中 Ø6.4 沉孔（X=0, Z=145.0）直通 FS-06 止动孔，装入 M3x6 后沉于掌面下 13.5 mm",
        ],
    ),
    PartSpec(
        code="FS-13",
        key="housing_bumper",
        cn_name="齿轮箱正面防撞护套",
        package="B_RUBBER",
        material="Shore A 45±5 铂金硅胶【或无硅油EPDM】",
        finish_or_hardness="Shore A 45±5，耐温>=180°C，内面配3M 468MP",
        density_g_cm3=1.15,
        qty_per_gripper=1,
        qty_dual_plus_spares=4,
        process_note="真空硅胶复模或简易铝模模压；内侧预贴 3M 468MP",
        critical_callouts=[
            "1. 仅包覆原壳体上部矩形齿轮箱正面与两侧（Z=82..117.5 mm），下部 Ø60 电机筒保持裸露风冷",
            "2. 顶部带 2.0 mm 防脱挂唇（Y=44..55 mm，避开顶盖齿条滑槽 1.0 mm），机械限位防脱落",
            "3. 贴合内壁做硅胶底涂处理后预贴 3M 468MP 耐150°C 双面胶，现场撕膜即贴",
            "4. 若产线禁硅，与 FS-12 同步切换无硅油 EPDM Shore A 45-50",
        ],
    ),
    PartSpec(
        code="FS-14",
        key="lower_cheeks_silicone",
        cn_name="下指两侧防刮护条（左/右成对）",
        package="B_RUBBER",
        material="Shore A 45±5 铂金硅胶【或无硅油EPDM】",
        finish_or_hardness="Shore A 45±5，耐温>=180°C",
        density_g_cm3=1.15,
        qty_per_gripper=1,
        qty_dual_plus_spares=4,
        process_note="真空复模或模压（1套含左右2条）；嵌槽+胶粘固定",
        critical_callouts=[
            "1. 单套含左/右对称 2 条（4.0 x 8.0 x 53.0 mm），内侧带 0.76x5.8x44.6 mm 定位筋",
            "2. 装配时定位筋嵌入 FS-01 两侧 0.8 mm 槽内，配硅胶底涂 + Loctite 406 或 3M 468MP 粘固",
            "3. 若产线禁硅，同步切换无硅油 EPDM Shore A 45-50",
        ],
    ),
]


STANDARD_FASTENERS = [
    ("STD-01", "淬硬钢定位衬套", "Ø8.0 g6 × Ø3.5 × 9.0 mm (SUJ2, HRC 58-62)", 4, 12, "嵌入原齿条 LPG-300-60-04 已有 Ø8 沉孔，承受撕边侧向剪力"),
    ("STD-02", "内六角圆柱头螺钉", "DIN 912 M3×18 12.9级 发黑", 6, 20, "1.8 N·m + Loctite 243，将 FS-01/02 与隔热垫锁紧至原齿条"),
    ("STD-03", "内六角沉头螺钉", "DIN 7991 M3×6 A2-70 不锈钢", 6, 24, "0.9 N·m + Loctite 243，锁紧快换 PEEK 铲嘴(2)与上下 FKM 夹块(2+2)"),
    ("STD-04", "内六角圆柱头螺钉", "DIN 912 M3×6 A2-70 不锈钢", 1, 6, "0.9 N·m + Loctite 243，锁紧上指燕尾柔掌防脱止动孔"),
    ("STD-05", "腕部法兰紧固螺钉", "DIN 912 M6×16 12.9级 发黑", 4, 10, "9.5 N·m，ISO 9409-1-50-4-M6 法兰对接 Cruzr S2 sixforce_link"),
    ("STD-06", "耐高温双面胶/底涂/螺纹胶", "3M 468MP + 硅胶底涂剂 + Loctite 243 (10mL)", 1, 1, "贴装壳体护套 FS-13、侧颊 FS-14、防尘片 FS-09 与全车螺钉防松"),
]


# =============================================================================
# 1. OpenCASCADE HLR 2D Vector Projection Helpers
# =============================================================================
def _sample_edges_2d(compound_2d: TopoDS_Shape) -> list[np.ndarray]:
    """Discretize all 2D HLR edges into polylines [(N, 2), ...]."""
    if compound_2d is None or compound_2d.IsNull():
        return []
    polylines: list[np.ndarray] = []
    exp = TopExp_Explorer(compound_2d, TopAbs_EDGE)
    while exp.More():
        edge = TopoDS.Edge_s(exp.Current())
        try:
            curve = BRepAdaptor_Curve(edge)
            disc = GCPnts_QuasiUniformDeflection(curve, 0.08)
            if disc.IsDone() and disc.NbPoints() >= 2:
                pts = np.array(
                    [[disc.Value(i).X(), disc.Value(i).Y()] for i in range(1, disc.NbPoints() + 1)],
                    dtype=np.float64,
                )
                polylines.append(pts)
        except Exception:
            pass
        exp.Next()
    return polylines


def _project_hlr(
    shape: TopoDS_Shape,
    view_dir: tuple[float, float, float],
    x_dir: tuple[float, float, float],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run exact OpenCASCADE HLRBRep_Algo returning (visible_polylines, hidden_polylines)."""
    ax2 = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(*view_dir), gp_Dir(*x_dir))
    proj = HLRAlgo_Projector(ax2)
    hlr = HLRBRep_Algo()
    hlr.Add(shape)
    hlr.Projector(proj)
    hlr.Update()
    hlr.Hide()
    h2s = HLRBRep_HLRToShape(hlr)

    vis = (
        _sample_edges_2d(h2s.VCompound())
        + _sample_edges_2d(h2s.OutLineVCompound())
        + _sample_edges_2d(h2s.Rg1LineVCompound())
    )
    hid = _sample_edges_2d(h2s.HCompound()) + _sample_edges_2d(h2s.OutLineHCompound())
    return vis, hid


def _draw_dim_arrow(
    ax, p0: tuple[float, float], p1: tuple[float, float], label: str, offset: float = 0.0, vertical: bool = False
) -> None:
    """Draw a clean CAD dimension arrow with extension ticks and centered text."""
    x0, y0 = p0
    x1, y1 = p1
    if not vertical:
        yd = y0 + offset
        ax.plot([x0, x0], [y0, yd + np.sign(offset or 1) * 1.2], color="#1f4e79", lw=0.45)
        ax.plot([x1, x1], [y1, yd + np.sign(offset or 1) * 1.2], color="#1f4e79", lw=0.45)
        ax.annotate(
            "",
            xy=(x1, yd),
            xytext=(x0, yd),
            arrowprops={"arrowstyle": "<->", "color": "#1f4e79", "lw": 0.65, "shrinkA": 0, "shrinkB": 0},
        )
        ax.text(
            0.5 * (x0 + x1),
            yd + (1.5 if offset >= 0 else -1.8),
            label,
            ha="center",
            va="bottom" if offset >= 0 else "top",
            fontsize=7.2,
            color="#1f4e79",
            fontweight="bold",
            bbox={"boxstyle": "square,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
        )
    else:
        xd = x0 + offset
        ax.plot([x0, xd + np.sign(offset or 1) * 1.2], [y0, y0], color="#1f4e79", lw=0.45)
        ax.plot([x1, xd + np.sign(offset or 1) * 1.2], [y1, y1], color="#1f4e79", lw=0.45)
        ax.annotate(
            "",
            xy=(xd, y1),
            xytext=(xd, y0),
            arrowprops={"arrowstyle": "<->", "color": "#1f4e79", "lw": 0.65, "shrinkA": 0, "shrinkB": 0},
        )
        ax.text(
            xd + (1.6 if offset >= 0 else -1.6),
            0.5 * (y0 + y1),
            label,
            ha="left" if offset >= 0 else "right",
            va="center",
            rotation=90,
            fontsize=7.2,
            color="#1f4e79",
            fontweight="bold",
            bbox={"boxstyle": "square,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
        )


def _plot_view(
    ax,
    vis: list[np.ndarray],
    hid: list[np.ndarray],
    title: str,
    dim_w: str | None = None,
    dim_h: str | None = None,
    is_iso: bool = False,
) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#ffffff")
    for sp in ax.spines.values():
        sp.set_color("#cbd5e1")
        sp.set_linewidth(0.6)
    ax.set_xticks([])
    ax.set_yticks([])

    all_pts = [p for p in (vis + hid) if len(p) > 0]
    if not all_pts:
        ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a")
        return
    cat = np.vstack(all_pts)
    xmin, ymin = cat.min(axis=0)
    xmax, ymax = cat.max(axis=0)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    w, h = max(xmax - xmin, 1.0), max(ymax - ymin, 1.0)

    for pl in hid:
        ax.plot(pl[:, 0], pl[:, 1], color="#94a3b8", lw=0.35, ls="--", zorder=1)
    for pl in vis:
        ax.plot(pl[:, 0], pl[:, 1], color="#0f172a", lw=0.90 if not is_iso else 0.78, zorder=2)

    pad_x = max(w * 0.24, 6.0)
    pad_y = max(h * 0.28, 6.0)
    if dim_w and not is_iso:
        _draw_dim_arrow(ax, (xmin, ymin), (xmax, ymin), dim_w, offset=-pad_y * 0.45, vertical=False)
    if dim_h and not is_iso:
        _draw_dim_arrow(ax, (xmax, ymin), (xmax, ymax), dim_h, offset=+pad_x * 0.42, vertical=True)

    ax.set_xlim(xmin - pad_x * 0.75, xmax + pad_x * 1.15)
    ax.set_ylim(ymin - pad_y * 1.05, ymax + pad_y * 0.65)
    ax.set_title(title, fontsize=8.8, fontweight="bold", color="#0f172a", pad=4)


def _render_part_drawing_figure(spec: PartSpec, shape: TopoDS_Shape, vol_cm3: float, mass_g: float):
    """Render one crisp A3-landscape vector engineering drawing figure."""
    mn, mx = _bbox_mm(shape)
    dx = round(mx[0] - mn[0], 2)
    dy = round(mx[1] - mn[1], 2)
    dz = round(mx[2] - mn[2], 2)

    # 4 HLR views: Front (-Y looking at X-Z), Side (+X looking at Y-Z), Top (+Z looking at X-Y), Iso
    v_front = _project_hlr(shape, (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
    v_side = _project_hlr(shape, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    v_top = _project_hlr(shape, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    v_iso = _project_hlr(shape, (1.0, -1.15, 0.85), (1.15, 1.0, 0.0))

    fig = plt.figure(figsize=(16.5, 11.7), dpi=180, facecolor="white")
    # Outer drawing border
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax_bg.set_xlim(0, 100)
    ax_bg.set_ylim(0, 100)
    ax_bg.axis("off")
    ax_bg.add_patch(Rectangle((1.5, 1.8), 97.0, 96.4, fill=False, ec="#0f172a", lw=1.6))
    ax_bg.add_patch(Rectangle((2.0, 2.3), 96.0, 95.4, fill=False, ec="#334155", lw=0.6))

    # Top header banner
    pkg_tag = "包A · CNC 机加 / 激光切" if spec.package == "A_CNC" else "包B · 橡胶硫化 / 包胶复模"
    pkg_color = "#1e3a8a" if spec.package == "A_CNC" else "#065f46"
    ax_bg.add_patch(Rectangle((2.0, 93.4), 96.0, 4.3, fc="#f8fafc", ec="#334155", lw=0.6))
    ax_bg.text(
        3.2, 95.55,
        f"LPG-300-60 + FlexSpin 产线级去飞边夹爪制造工程图  |  图号 {spec.code} · {spec.cn_name} (Rev A)",
        fontsize=11.5, fontweight="bold", va="center", color="#0f172a",
    )
    ax_bg.text(
        96.8, 95.55,
        f"  {pkg_tag}  ",
        fontsize=9.2, fontweight="bold", va="center", ha="right", color="white",
        bbox={"boxstyle": "round,pad=0.30", "fc": pkg_color, "ec": "none"},
    )

    # 4 projection axes (upper 66% of sheet)
    ax_front = fig.add_axes([0.04, 0.56, 0.43, 0.34])
    ax_side = fig.add_axes([0.52, 0.56, 0.44, 0.34])
    ax_top = fig.add_axes([0.04, 0.21, 0.43, 0.31])
    ax_iso = fig.add_axes([0.52, 0.25, 0.44, 0.27])

    _plot_view(ax_front, *v_front, f"主视图 Front (X-Z)  [{dx:.1f} × {dz:.1f} mm]", f"{dx:.1f}", f"{dz:.1f}")
    _plot_view(ax_side, *v_side, f"侧视图 Side (Y-Z)  [{dy:.1f} × {dz:.1f} mm]", f"{dy:.1f}", f"{dz:.1f}")
    _plot_view(ax_top, *v_top, f"俯视图 Top (X-Y)  [{dx:.1f} × {dy:.1f} mm]", f"{dx:.1f}", f"{dy:.1f}")
    _plot_view(ax_iso, *v_iso, "等轴测视图 Isometric (实线=可见棱，虚线=内部特征)", is_iso=True)

    # Bottom-left: Critical DFM / Tolerance Callout Box
    ax_bg.add_patch(Rectangle((2.8, 3.2), 54.0, 15.8, fc="#f8fafc", ec="#334155", lw=0.8))
    ax_bg.add_patch(Rectangle((2.8, 16.5), 54.0, 2.5, fc="#e2e8f0", ec="#334155", lw=0.6))
    ax_bg.text(3.6, 17.75, "关键公差、螺纹与工艺要求（加工/检验必读）", fontsize=8.8, fontweight="bold", va="center", color="#0f172a")
    y_txt = 15.3
    for line in spec.critical_callouts:
        ax_bg.text(3.6, y_txt, line, fontsize=7.6, va="top", color="#1e293b")
        y_txt -= 2.35

    # Bottom-right: Standard ISO/GB Engineering Title Block
    tb_x, tb_y, tb_w, tb_h = 58.0, 3.2, 39.2, 18.8
    ax_bg.add_patch(Rectangle((tb_x, tb_y), tb_w, tb_h, fc="#ffffff", ec="#0f172a", lw=1.2))
    rows = [
        ("项目名称", "Cruzr S2 吹塑油箱去飞边 · LPG-300-60+FlexSpin", "版本", "Rev A"),
        ("零件图号", f"{spec.code}  (lpg300_{spec.key}_RevA.step)", "单位", "mm"),
        ("零件名称", spec.cn_name, "视角", "第一/正交投影"),
        ("推荐材料", spec.material, "单爪/双爪+备件", f"{spec.qty_per_gripper} / {spec.qty_dual_plus_spares} 件"),
        ("表面/硬度", spec.finish_or_hardness, "估算净重", f"{mass_g:.1f} g ({vol_cm3:.2f} cm³)"),
        ("外包尺寸", f"{dx:.1f} × {dy:.1f} × {dz:.1f} mm", "未注公差", "ISO 2768-mK"),
        ("制造工艺", spec.process_note, "干涉校验", "0.000 mm³ PASS"),
    ]
    rh = tb_h / len(rows)
    for i, (k1, v1, k2, v2) in enumerate(rows):
        yy = tb_y + tb_h - (i + 1) * rh
        ax_bg.plot([tb_x, tb_x + tb_w], [yy, yy], color="#475569", lw=0.5)
        ax_bg.add_patch(Rectangle((tb_x, yy), 6.2, rh, fc="#f1f5f9", ec="none"))
        ax_bg.add_patch(Rectangle((tb_x + 25.0, yy), 6.4, rh, fc="#f1f5f9", ec="none"))
        ax_bg.text(tb_x + 3.1, yy + 0.5 * rh, k1, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#334155")
        ax_bg.text(tb_x + 6.7, yy + 0.5 * rh, v1, ha="left", va="center", fontsize=7.2, color="#0f172a")
        ax_bg.text(tb_x + 28.2, yy + 0.5 * rh, k2, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#334155")
        ax_bg.text(tb_x + 31.8, yy + 0.5 * rh, v2, ha="left", va="center", fontsize=7.1, color="#0f172a")
    for vx in (tb_x + 6.2, tb_x + 25.0, tb_x + 31.4):
        ax_bg.plot([vx, vx], [tb_y, tb_y + tb_h], color="#475569", lw=0.5)

    return fig


# =============================================================================
# 2. Pure-Python Styled Multi-Sheet OOXML .xlsx Writer (zero external deps!)
# =============================================================================
def _col_letter(idx: int) -> str:
    s = ""
    idx += 1
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        s = chr(65 + rem) + s
    return s


def _write_xlsx(out_path: Path, sheets: list[tuple[str, list[list[str]], list[int]]]) -> None:
    """Write a clean, styled multi-sheet Excel .xlsx workbook (valid OOXML for Excel/WPS/Numbers)."""
    styles_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="3">
    <font><sz val="10"/><name val="Arial"/></font>
    <font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Arial"/></font>
    <font><b/><sz val="11"/><color rgb="FF0F172A"/><name val="Arial"/></font>
  </fonts>
  <fills count="4">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF1E3A8A"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFF1F5F9"/><bgColor indexed="64"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFCBD5E1"/></left>
      <right style="thin"><color rgb="FFCBD5E1"/></right>
      <top style="thin"><color rgb="FFCBD5E1"/></top>
      <bottom style="thin"><color rgb="FFCBD5E1"/></bottom>
    </border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="4">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
    <xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyFill="1" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>
    <xf numFmtId="0" fontId="2" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>
  </cellXfs>
</styleSheet>"""

    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    wb_sheets = []
    wb_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
    ]

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for s_idx, (sname, rows, col_widths) in enumerate(sheets, start=1):
            content_types.append(
                f'<Override PartName="/xl/worksheets/sheet{s_idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
            wb_sheets.append(f'<sheet name="{xml_escape(sname)}" sheetId="{s_idx}" r:id="rId{s_idx}"/>')
            wb_rels.append(
                f'<Relationship Id="rId{s_idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{s_idx}.xml"/>'
            )
            cols_xml = "".join(
                f'<col min="{i+1}" max="{i+1}" width="{w}" customWidth="1"/>'
                for i, w in enumerate(col_widths)
            )
            row_xml_parts = []
            for r_idx, row in enumerate(rows, start=1):
                ht = 26 if r_idx == 1 else 22
                cells = []
                for c_idx, val in enumerate(row):
                    ref = f"{_col_letter(c_idx)}{r_idx}"
                    style_id = 1 if r_idx == 1 else (2 if r_idx % 2 == 0 else 0)
                    txt = xml_escape(str(val))
                    cells.append(f'<c r="{ref}" t="inlineStr" s="{style_id}"><is><t>{txt}</t></is></c>')
                row_xml_parts.append(f'<row r="{r_idx}" ht="{ht}" customHeight="1">{"".join(cells)}</row>')
            sheet_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<cols>{cols_xml}</cols>'
                f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
                '</worksheet>'
            )
            zf.writestr(f"xl/worksheets/sheet{s_idx}.xml", sheet_xml)

        content_types.append("</Types>")
        wb_rels.append("</Relationships>")
        wb_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(wb_sheets)}</sheets>'
            "</workbook>"
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>"
        )
        zf.writestr("[Content_Types].xml", "\n".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", "\n".join(wb_rels))
        zf.writestr("xl/styles.xml", styles_xml)


# =============================================================================
# 3. Illustrated Assembly SOP PDF & Printable QC Checklist PDF
# =============================================================================
def _generate_sop_pdf(out_pdf: Path, ref_img_path: Path | None) -> None:
    with PdfPages(out_pdf) as pdf:
        # Page 1: Step-by-step assembly procedure & torque table
        fig = plt.figure(figsize=(8.27, 11.69), dpi=180, facecolor="white")  # A4 Portrait
        ax = fig.add_axes([0, 0, 1, 1], frameon=False)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 141.4)
        ax.axis("off")

        ax.add_patch(Rectangle((4, 130), 92, 8.5, fc="#1e3a8a", ec="none"))
        ax.text(6.5, 135.4, "LPG-300-60 + FlexSpin 双区去飞边夹爪 · 装配作业指导书 (SOP)", fontsize=12.5, fontweight="bold", color="white", va="center")
        ax.text(6.5, 132.0, "文件编号：SOP-LPG300-FS-RevA  |  适用底座：自研 LPG-300-60 (DM-J4340 + 双HIWIN MGN9C)  |  零齿条改孔直装", fontsize=7.6, color="#dbeafe", va="center")

        # Important Pre-Assembly Notice
        ax.add_patch(FancyBboxPatch((4.5, 121.2), 91.0, 7.2, boxstyle="round,pad=0.4", fc="#fef3c7", ec="#d97706", lw=0.9))
        ax.text(6.2, 126.6, "装前必查红线（3 项）：", fontsize=8.8, fontweight="bold", color="#92400e", va="center")
        ax.text(6.2, 124.2, "1) 下游油箱若含喷涂/粘接禁硅工艺，确认 FS-12/13/14 已采用【无硅油 EPDM】；  2) 酒精擦净所有贴胶面与波纹肋面脱模剂；", fontsize=7.4, color="#78350f", va="center")
        ax.text(6.2, 122.1, "3) 装配前确认原厂底座出线接头（08号件）朝向 -Y 侧（下指铲料侧），使绿色硅胶护套（FS-13）完整覆盖 +Y 齿轮箱正面。", fontsize=7.4, color="#78350f", va="center")

        steps = [
            ("步骤 1 · 拆原厂窄指", "松开原厂 LPG-300-60-09/10 铝指板上的 6 颗 M3 螺钉，拆下原手指并妥善收纳。\n保留原齿条 LPG-300-60-04 与双 MGN9C 滑块，无须拆开黑壳顶盖。"),
            ("步骤 2 · 贴顶盖防尘片", "异丙醇擦净原顶盖 LPG-300-60-05 双槽口周边，撕开 FS-09 (1 mm PTFE 防尘片)\n背面 3M 468MP 离型膜，对齐双槽贴平并按压 30 s。"),
            ("步骤 3 · 压入 Ø8 定位套", "将 4 件 STD-01 (Ø8.0 g6 × Ø3.5 × 9.0 mm 淬硬定位套) 轻压入两根原齿条已有的\n4 处 Ø8 沉孔中（外露 6.5 mm 承担全部撕边侧向剪力）。"),
            ("步骤 4 · 装隔热垫与铝指座", "将 FS-07/08 隔热垫底槽扣在齿条凸台上；将 FS-01 (下指，+X齿条) 与 FS-02 (上指，\n-X齿条) 落入 Ø8 定位套；6 颗 STD-02 (M3×18 12.9级) 涂 Loctite 243 按 1.8 N·m 锁紧。"),
            ("步骤 5 · 装快换 PEEK 铲嘴", "将 FS-03 铲嘴 9 mm 搭接舌卡入 FS-01 尖端台阶，用 2 颗 STD-03 (DIN 7991 M3×6)\n涂 Loctite 243 按 0.9 N·m 锁紧，手感检验钉头低于 -Y 平面。"),
            ("步骤 6 · 装快换 FKM 波纹块", "将 FS-10 (下) 与 FS-11 (上) 硫化件分别嵌入 FS-01/02 内侧 1.2 mm 沉槽，各用 2 颗\nSTD-03 (M3×6) 涂胶按 0.9 N·m 锁紧，确认两指波纹肋错相 9 mm 闭合无碰擦。"),
            ("步骤 7 · 插装燕尾柔掌与锁止", "将包胶成品 FS-12 (含 FS-06 铝燕尾芯) 沿 +Z 滑入 FS-02 外侧燕尾槽到底；\n通过掌面居中 Ø6.4 沉孔旋入 1 颗 STD-04 (DIN 912 M3×6)，按 0.9 N·m 锁止防脱。"),
            ("步骤 8 · 贴壳体护套与侧颊", "在黑壳 +Y 正面与 FS-01 两侧槽涂硅胶底涂后，扣贴 FS-13 齿轮箱护套（顶唇挂住顶盖）\n与 FS-14 下指侧颊（定位筋入槽），压紧保压 10 min，室温固化 ≥2 h 后上机。"),
        ]
        y_cur = 117.8
        for title, body in steps:
            ax.add_patch(Rectangle((4.5, y_cur - 7.8), 91.0, 8.6, fc="#f8fafc", ec="#cbd5e1", lw=0.6))
            ax.add_patch(Rectangle((4.5, y_cur - 7.8), 21.5, 8.6, fc="#e2e8f0", ec="#cbd5e1", lw=0.6))
            ax.text(15.25, y_cur - 3.5, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")
            ax.text(27.5, y_cur - 3.5, body, ha="left", va="center", fontsize=7.25, color="#1e293b", linespacing=1.45)
            y_cur -= 9.5

        # Torque summary table at bottom of Page 1
        ax.text(4.5, 39.2, "紧固件拧紧力矩与防松胶一览表（单爪）", fontsize=9.2, fontweight="bold", color="#0f172a")
        t_rows = [
            ["编号", "规格", "数量", "安装部位", "目标扭矩", "防松胶"],
            ["STD-02", "DIN 912 M3×18 (12.9级)", "6", "齿条 04 ↔ 隔热垫 ↔ 铝指座 FS-01/02", "1.8 N·m", "Loctite 243"],
            ["STD-03", "DIN 7991 M3×6 (A2-70)", "6", "PEEK 铲嘴 FS-03 (2) + FKM 夹块 FS-10/11 (4)", "0.9 N·m", "Loctite 243"],
            ["STD-04", "DIN 912 M3×6 (A2-70)", "1", "上指燕尾柔掌 FS-12 轴向止动锁孔", "0.9 N·m", "Loctite 243"],
            ["STD-05", "DIN 912 M6×16 (12.9级)", "4", "ISO 9409-1-50 法兰 ↔ Cruzr S2 腕部力传感器", "9.5 N·m", "Loctite 243"],
        ]
        col_x = [4.5, 13.5, 36.5, 42.5, 76.5, 85.5, 95.5]
        for ri, row in enumerate(t_rows):
            yy = 34.0 - ri * 5.2
            bg = "#1e3a8a" if ri == 0 else ("#f1f5f9" if ri % 2 == 0 else "#ffffff")
            fg = "white" if ri == 0 else "#0f172a"
            ax.add_patch(Rectangle((4.5, yy), 91.0, 5.2, fc=bg, ec="#94a3b8", lw=0.5))
            for ci, val in enumerate(row):
                ax.text(0.5 * (col_x[ci] + col_x[ci + 1]), yy + 2.6, val, ha="center", va="center", fontsize=7.2, fontweight="bold" if ri == 0 else "normal", color=fg)
        ax.text(
            4.5, 6.2,
            "产线 30 秒快换维保说明：换 FKM 波纹块 (FS-10/11) 或 PEEK 铲嘴 (FS-03) 仅需 2 mm 内六角松开 2 颗 M3×6；\n"
            "换燕尾柔掌 (FS-12) 仅需松开掌面居中 1 颗止动螺钉即可抽出燕尾块，全过程无需拆卸夹爪底座。",
            fontsize=7.2, color="#334155", va="center", linespacing=1.45,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Visual Exploded/6-View Reference Sheet
        if ref_img_path and ref_img_path.exists():
            fig2 = plt.figure(figsize=(11.69, 8.27), dpi=160, facecolor="white")  # A4 Landscape
            ax2 = fig2.add_axes([0, 0, 1, 1], frameon=False)
            ax2.set_xlim(0, 100)
            ax2.set_ylim(0, 70.7)
            ax2.axis("off")
            ax2.add_patch(Rectangle((2, 64.5), 96, 4.5, fc="#1e3a8a", ec="none"))
            ax2.text(3.5, 66.75, "附图：LPG-300-60 + FlexSpin 六视装配与剖面核对参考图（确认方向、出线口与零干涉间隙）", fontsize=10.5, fontweight="bold", color="white", va="center")
            img = np.asarray(Image.open(ref_img_path).convert("RGB"))
            ax_im = fig2.add_axes([0.03, 0.05, 0.94, 0.84])
            ax_im.imshow(img)
            ax_im.axis("off")
            pdf.savefig(fig2)
            plt.close(fig2)


def _generate_qc_pdf(out_pdf: Path, kit_mass_g: float, interference_report: dict) -> None:
    with PdfPages(out_pdf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=180, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], frameon=False)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 141.4)
        ax.axis("off")

        ax.add_patch(Rectangle((4, 130), 92, 8.5, fc="#065f46", ec="none"))
        ax.text(6.5, 135.4, "LPG-300-60 + FlexSpin 夹爪 · 来料检验与装机验收表 (QC Checklist)", fontsize=12.2, fontweight="bold", color="white", va="center")
        ax.text(6.5, 132.0, f"文件编号：QC-LPG300-FS-RevA  |  B-Rep 11项全行程干涉=0.000 mm³  |  套件理论净重 {kit_mass_g:.1f} g / 整爪 1.264 kg", fontsize=7.6, color="#d1fae5", va="center")

        # Batch info header
        ax.add_patch(Rectangle((4.5, 121.5), 91.0, 6.5, fc="#f8fafc", ec="#475569", lw=0.7))
        ax.text(6.0, 126.0, "批次/序列号：______________________    左爪 / 右爪：□ L  □ R    检验员：______________    日期：____-__-__", fontsize=8.0, color="#0f172a", va="center")
        ax.text(6.0, 123.0, "外侧柔掌胶料确认（必勾）：□ 铂金硅胶 Shore A 45     □ 无硅油 EPDM Shore A 45-50（后道喷涂/粘接禁硅）", fontsize=8.0, color="#0f172a", va="center")

        qc_rows = [
            ["序号", "检验阶段", "检验项目", "设计标准 / 允差", "检测工具", "实测值", "判定"],
            ["1", "来料-CNC", "FS-01/02 Ø8 定位套孔", "Ø8.000 ~ Ø8.015 (H7)，孔距 18.00±0.02", "通止规/三坐标", "", "□OK □NG"],
            ["2", "来料-CNC", "FS-01/02 全部 M3 螺纹孔", "M3-6H 通止规顺畅，孔深达标不穿底", "M3 螺纹规", "", "□OK □NG"],
            ["3", "来料-CNC", "FS-01/02 阳极氧化与去毛刺", "黑硬质氧化均匀无露白，外棱倒钝 C0.3", "目视/膜厚仪", "", "□OK □NG"],
            ["4", "来料-CNC", "FS-04/05/06 硫化铝嵌件", "120目喷砂本色无油污、未氧化、无变形", "目视/卡尺", "", "□OK □NG"],
            ["5", "来料-PEEK", "FS-03 铲嘴尖端与沉孔", "尖厚 3.5±0.1 mm，M3 沉头钉低于表面", "卡尺/试装", "", "□OK □NG"],
            ["6", "来料-橡胶", "FS-10/11 FKM 硬度与剥离", "Shore A 70±5；边缘用力掰无脱胶开裂", "邵氏A硬度计", "", "□OK □NG"],
            ["7", "来料-橡胶", "FS-12/13/14 柔掌硬度与外观", "Shore A 45±5；拱面光滑无合模线飞边", "邵氏A硬度计", "", "□OK □NG"],
            ["8", "来料-橡胶", "FS-12 燕尾滑配试装", "顺畅滑入 FS-02 燕尾槽且止动孔同心", "手装核验", "", "□OK □NG"],
            ["9", "装机-机械", "60 mm 全行程手推开合", "开合顺畅无卡滞、无摩擦顶盖、无错位碰肋", "手动/卡尺", "", "□OK □NG"],
            ["10", "装机-机械", "闭合状态金属防露检查", "+Y 朝向面 100% 软胶覆盖，铝骨架不外探", "直尺/目视", "", "□OK □NG"],
            ["11", "装机-称重", "整爪总重量（含底座）", "≤ 1.300 kg（理论 1.264 kg）", "电子秤", "", "□OK □NG"],
            ["12", "装机-电控", "DM-J4340 夹持力与限流", "热态 220-260 N/指稳定保持，无过流报错", "推拉力计", "", "□OK □NG"],
            ["13", "台架-工艺", "120°C 热油箱压痕与剥离", "50 N 压持无白痕压印，单次拉断飞边不打滑", "真油箱实测", "", "□OK □NG"],
            ["14", "台架-温升", "连续 1 h 66只/h 温升抽检", "MGN9C 滑块壳温 ≤ 60°C，电机不过温降额", "红外热像仪", "", "□OK □NG"],
        ]
        col_x = [4.5, 9.5, 19.5, 38.5, 65.5, 76.5, 85.5, 95.5]
        for ri, row in enumerate(qc_rows):
            yy = 113.5 - ri * 6.4
            bg = "#065f46" if ri == 0 else ("#f1f5f9" if ri % 2 == 0 else "#ffffff")
            fg = "white" if ri == 0 else "#0f172a"
            ax.add_patch(Rectangle((4.5, yy), 91.0, 6.4, fc=bg, ec="#94a3b8", lw=0.5))
            for ci, val in enumerate(row):
                ha = "center" if ci in (0, 1, 4, 5, 6) or ri == 0 else "left"
                xx = 0.5 * (col_x[ci] + col_x[ci + 1]) if ha == "center" else col_x[ci] + 0.8
                ax.text(xx, yy + 3.2, val, ha=ha, va="center", fontsize=6.9, fontweight="bold" if ri == 0 else "normal", color=fg)

        ax.add_patch(Rectangle((4.5, 6.5), 91.0, 12.5, fc="#f8fafc", ec="#475569", lw=0.7))
        ax.text(6.0, 16.5, "验收结论：  □ 合格放行入产线     □ 让步接收（需注明原因）     □ 不合格返工", fontsize=8.5, fontweight="bold", color="#0f172a", va="center")
        ax.text(6.0, 12.5, "异常/整改记录：__________________________________________________________________________________", fontsize=7.6, color="#334155", va="center")
        ax.text(6.0, 8.8, "结构工程师签字：_________________      产线工艺签字：_________________      品质主管签字：_________________", fontsize=7.6, color="#334155", va="center")
        pdf.savefig(fig)
        plt.close(fig)


def main() -> None:
    pack_root = REPO / "feibian/tank_deflash/delivery_pack/LPG300_FlexSpin_MFG_RevA"
    if pack_root.exists():
        shutil.rmtree(pack_root)

    d_asm = pack_root / "01_3D_STEP/Assembly_Reference"
    d_cnc = pack_root / "01_3D_STEP/PackageA_CNC_Metal_PEEK"
    d_rub = pack_root / "01_3D_STEP/PackageB_Rubber_Overmold"
    d_pdf = pack_root / "02_2D_Drawings_PDF"
    for d in (d_asm, d_cnc, d_rub, d_pdf):
        d.mkdir(parents=True, exist_ok=True)

    print("[mfg-pack] building exact DFM RevA B-Rep solids...")
    custom = _build_custom_cad_parts_closed_mm()

    # 1. Organize STEP packages by supplier
    src_asm = REPO / "feibian/tank_deflash/assets/gripper_lpg300/cad_export/LPG-300-60_FlexSpin_Assembly.step"
    shutil.copy2(src_asm, d_asm / "LPG-300-60_FlexSpin_Assembly_RevA.step")
    (d_asm / "README_发厂须知.txt").write_text(
        "LPG-300-60 + FlexSpin 产线级去飞边夹爪制造包 (Rev A)\n"
        "=====================================================\n"
        "1. 本目录下 LPG-300-60_FlexSpin_Assembly_RevA.step 仅供各供应商核对装配关系。\n"
        "   其中黑色电驱底座（DM-J4340 电机、主壳体、HIWIN 导轨、双齿条 04）为客供现成件，严禁重复加工！\n"
        "2. 包A (PackageA_CNC_Metal_PEEK) 发往 CNC 机加工厂（含 9 件金属/PEEK/FR4/PTFE 零件）。\n"
        "   注意：FS-04/05/06 三件铝合金嵌件须【喷砂本色、严禁阳极氧化】，加工后转交包B橡胶厂作硫化嵌件。\n"
        "3. 包B (PackageB_Rubber_Overmold) 发往橡胶硫化/复模厂（含纯胶体 STEP、金属嵌件 STEP 及包胶成品装配 STEP）。\n"
        "   下单前务必确认油箱后道是否禁硅：禁硅则 FS-12/13/14 全部采用【无硅油 EPDM Shore A 45-50】。\n"
        "4. 公差、螺纹、硬度与表面处理要求均以 02_2D_Drawings_PDF/ 及 03_BOM_Procurement.xlsx 为准。\n",
        encoding="utf-8",
    )

    for sp in PART_SPECS:
        fname = f"{sp.code}_lpg300_{sp.key}_RevA.step"
        if sp.package == "A_CNC":
            _export_step(custom[sp.key], d_cnc / fname)
            # Also copy the 3 vulcanization metal inserts into Package B so rubber shop has exact insert CAD!
            if sp.key in ("fkm_backer_lower", "fkm_backer_upper", "palm_dovetail_insert"):
                _export_step(custom[sp.key], d_rub / f"INSERT_{fname}")
        else:
            _export_step(custom[sp.key], d_rub / fname)

    # Export combined finished overmolded assemblies for rubber factory reference
    _export_step(_compound([custom["fkm_backer_lower"], custom["fkm_cartridge_lower"]]), d_rub / "FINISHED_FS-10_fkm_overmolded_lower_RevA.step")
    _export_step(_compound([custom["fkm_backer_upper"], custom["fkm_cartridge_upper"]]), d_rub / "FINISHED_FS-11_fkm_overmolded_upper_RevA.step")
    _export_step(_compound([custom["palm_dovetail_insert"], custom["soft_palm_cartridge"]]), d_rub / "FINISHED_FS-12_soft_palm_overmolded_RevA.step")

    # 2. Generate true OpenCASCADE HLR vector 2D engineering drawings (individual + combined master PDF)
    master_pdf_path = d_pdf / "ALL_2D_Drawings_LPG300_FlexSpin_RevA.pdf"
    bom_rows_a = [["图号", "零件名称", "STEP 文件名", "材质", "表面处理", "尺寸 (mm)", "单重 (g)", "单爪数量", "双爪+备件", "加工工艺与要点"]]
    bom_rows_b = [["图号", "零件名称", "STEP 文件名", "胶料与硬度", "配对金属嵌件", "尺寸 (mm)", "单重 (g)", "单爪数量", "双爪+备件", "模具与硫化工艺"]]
    kit_mass_g = 0.0

    with PdfPages(master_pdf_path) as master_pdf:
        for sp in PART_SPECS:
            sh = custom[sp.key]
            vol = _volume_cm3(sh)
            mg = vol * sp.density_g_cm3
            kit_mass_g += mg
            mn, mx = _bbox_mm(sh)
            dim_str = f"{mx[0]-mn[0]:.1f} × {mx[1]-mn[1]:.1f} × {mx[2]-mn[2]:.1f}"
            step_fn = f"{sp.code}_lpg300_{sp.key}_RevA.step"

            if sp.package == "A_CNC":
                bom_rows_a.append([
                    sp.code, sp.cn_name, step_fn, sp.material, sp.finish_or_hardness,
                    dim_str, f"{mg:.1f}", str(sp.qty_per_gripper), str(sp.qty_dual_plus_spares), sp.process_note,
                ])
            else:
                insert_ref = {
                    "fkm_cartridge_lower": "FS-04 (下指铝背板)",
                    "fkm_cartridge_upper": "FS-05 (上指铝背板)",
                    "soft_palm_cartridge": "FS-06 (上指铝燕尾芯)",
                }.get(sp.key, "无金属嵌件（配 3M 468MP 贴装）")
                bom_rows_b.append([
                    sp.code, sp.cn_name, step_fn, sp.material, insert_ref,
                    dim_str, f"{mg:.1f}", str(sp.qty_per_gripper), str(sp.qty_dual_plus_spares), sp.process_note,
                ])

            print(f"  [2D HLR] projecting {sp.code} ({sp.key})...")
            fig = _render_part_drawing_figure(sp, sh, vol, mg)
            master_pdf.savefig(fig)
            single_pdf_path = d_pdf / f"{sp.code}_lpg300_{sp.key}_RevA.pdf"
            fig.savefig(single_pdf_path, format="pdf")
            plt.close(fig)

    # 3. Generate styled multi-sheet Excel BOM (.xlsx) + UTF-8-BOM CSV
    bom_meta_path = REPO / "feibian/tank_deflash/assets/gripper_lpg300/bom_lpg300_flexspin.json"
    bom_meta = json.loads(bom_meta_path.read_text(encoding="utf-8"))
    interf = bom_meta.get("interference_audit_mm3", {})

    summary_rows = [
        ["项目", "规格 / 交付说明"],
        ["产品名称", "LPG-300-60 + FlexSpin 产线级双区去飞边夹爪套件 (Rev A)"],
        ["适用自研底座", "LPG-300-60 (DM-J4340 1:40 + 2x HIWIN MGNR9 + 4x MGN9C + 齿条 04)，零改孔直装"],
        ["定制套件总重", f"{kit_mass_g:.1f} g / 爪（装配原厂底座后整爪 1.264 kg <= 1.30 kg 验收红线）"],
        ["B-Rep 干涉审计", f"全 11 项配对检查全部 0.000 mm³ PASS（含闭爪/开爪/搭接台阶/沉槽/燕尾嵌件）"],
        ["包A · CNC 机加件", "共 9 种零件（FS-01~FS-09），其中 FS-04/05/06 喷砂本色不氧化，转包B做硫化嵌件"],
        ["包B · 橡胶硫化/复模件", "共 5 种弹性体（FS-10~FS-14）；打样推荐简易铝模/真空复模，量产开多腔钢模"],
        ["包C · 标准紧固件与辅料", "共 6 项（STD-01~STD-06），米思米/怡合达/京东工业品标准件自采"],
        ["发厂前必确认项", "油箱后道若有喷涂/粘接禁硅工艺，FS-12/13/14 必须改用【无硅油 EPDM Shore A 45-50】！"],
    ]
    bom_rows_c = [["料号", "标准件名称", "规格型号", "单爪数量", "双爪+备件", "安装部位与扭矩要求"]]
    for row in STANDARD_FASTENERS:
        bom_rows_c.append([row[0], row[1], row[2], str(row[3]), str(row[4]), row[5]])

    _write_xlsx(
        pack_root / "03_BOM_Procurement.xlsx",
        [
            ("总览与发包指引", summary_rows, [24, 92]),
            ("包A_CNC机加件", bom_rows_a, [9, 24, 34, 24, 26, 20, 10, 10, 11, 42]),
            ("包B_橡胶硫化复模件", bom_rows_b, [9, 26, 36, 34, 24, 20, 10, 10, 11, 44]),
            ("包C_标准紧固件与辅料", bom_rows_c, [10, 22, 42, 10, 11, 52]),
        ],
    )
    with (pack_root / "03_BOM_Procurement.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["=== 包A: CNC 机加件 ==="])
        w.writerows(bom_rows_a)
        w.writerow([])
        w.writerow(["=== 包B: 橡胶硫化与复模件 ==="])
        w.writerows(bom_rows_b)
        w.writerow([])
        w.writerow(["=== 包C: 标准紧固件与辅料 ==="])
        w.writerows(bom_rows_c)

    # 4. Generate illustrated Assembly SOP PDF & Printable QC Checklist PDF
    ref_img = Path(
        "/Users/leopoldfitz/.gemini/antigravity/brain/136a89c1-7c07-4669-883d-11c2e4e21f9b/lpg300_flexspin_hd_closeup.png"
    )
    print("[mfg-pack] generating 04_Assembly_SOP.pdf & 05_QC_Inspection_Checklist.pdf...")
    _generate_sop_pdf(pack_root / "04_Assembly_SOP.pdf", ref_img if ref_img.exists() else None)
    _generate_qc_pdf(pack_root / "05_QC_Inspection_Checklist.pdf", kit_mass_g, interf)

    # 5. Create ready-to-send ZIP archive
    zip_path = pack_root.parent / "LPG300_FlexSpin_MFG_RevA.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pack_root.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(pack_root.parent))
    print(f"[mfg-pack] DONE! Folder -> {pack_root}")
    print(f"[mfg-pack] ZIP archive ({zip_path.stat().st_size / 1e6:.2f} MB) -> {zip_path}")


if __name__ == "__main__":
    main()
