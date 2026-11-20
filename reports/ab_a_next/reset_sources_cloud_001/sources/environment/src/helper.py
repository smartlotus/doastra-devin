import numpy as np
import mujoco
import torchvision.transforms as transforms

def body_yaw_from_xmat(xmat_flat):
    """MuJoCo 的 xmat 是 row-major 的 9 元素，取出 yaw（绕 z 轴）"""
    M = np.array(xmat_flat).reshape(3, 3)
    # yaw = atan2(R10, R00)  (即 atan2(sin, cos))
    return float(np.arctan2(M[1, 0], M[0, 0]))

def angle_wrap_pi(a):
    """把角度差 wrap 到 [-pi, pi]"""
    return (a + np.pi) % (2*np.pi) - np.pi

def check_xy_pose_match(model, data, site_a_name, site_b_name, pos_tol=0.01, yaw_tol_deg=5.0):
    # 1. 获取 Site 的全局 ID
    site_a_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_a_name)
    site_b_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_b_name)

    # 2. 获取 Site 的全局位置 (xpos)
    # site.xpos 已经包含了 body 的位置和 site 自身的偏移
    pa = data.site_xpos[site_a_id][:2]
    pb = data.site_xpos[site_b_id][:2]
    xy_dist = np.linalg.norm(pa - pb)

    # 3. 获取 Site 所在 Body 的旋转矩阵
    # 注意：site 本身也有旋转，但通常我们对比 body 的朝向
    body_a_id = model.site_bodyid[site_a_id]
    body_b_id = model.site_bodyid[site_b_id]
    
    mat_a = data.xmat[body_a_id].reshape(3, 3)
    mat_b = data.xmat[body_b_id].reshape(3, 3)

    # 4. 计算 Yaw 角度 (从旋转矩阵提取)
    # 假设物体绕 Z 轴旋转，使用 atan2(R[1,0], R[0,0])
    yaw_a = np.arctan2(mat_a[1, 0], mat_a[0, 0])
    yaw_b = np.arctan2(mat_b[1, 0], mat_b[0, 0])
    
    # 角度差值处理 (Wrap to [-pi, pi])
    yaw_err = (yaw_a - yaw_b + np.pi) % (2 * np.pi) - np.pi
    yaw_err_deg = np.abs(np.degrees(yaw_err))

    is_match = (xy_dist <= pos_tol) and (yaw_err_deg <= yaw_tol_deg)
    return is_match, xy_dist, min(180-yaw_err_deg,yaw_err_deg)


# ---------------------------------------------------------------------------
# stage2 (dual metric): 目标区域覆盖率 —— T_block 与 T_sign 足迹的面积交叠比 ∈ [0,1]。
# 定义、推导与各向异性讨论见 docs/research/research-log.md 条目 #4.6 数学附录。
#
# 几何事实（human_env.xml，局部系）：两个 body 的 2D 足迹完全相同：
#   横杆 rect-A: center=(0,+0.035), half=(0.05,0.015)
#   竖杆 rect-B: center=(0,−0.015), half=(0.015,0.035)
# 单个 T 面积 = 0.10*0.03 + 0.03*0.07 = 0.0051 m²，且两矩形仅在 y=0.02 边相切
# （零面积重叠）⇒ 两 T 的交叠面积 = 四组"凸矩形×凸矩形"交面积的纯加和。
#
# 实现（v2，shapely 不可用环境下的零依赖精确法）：
#   对每对(i,j)做 Sutherland–Hodgman 多边形裁剪求交面积；旋转用 body xmat 的
#   世界系顶点直接表达，天然支持任意朝向。数值精确（无栅格离散误差）。
GRID_N = 240  # 保留常量仅为向后兼容（v1 栅格法已弃用）

def _rect_corners(cx, cy, hx, hy):
    return np.array([[cx-hx, cy-hy], [cx+hx, cy-hy], [cx+hx, cy+hy], [cx-hx, cy+hy]])

def _clip_convex(subject, clip):
    """Sutherland-Hodgman: 用凸 CCW 多边形 clip 逐边裁剪 subject，返回交面积。
    交点参数 t = cur_side / (cur_side - prev_side)，基于叉积符号距离。"""
    output = [tuple(map(float, q)) for q in subject]
    n = len(clip)
    for i in range(n):
        ax, ay = map(float, clip[i]); bx, by = map(float, clip[(i + 1) % n])
        ex, ey = bx - ax, by - ay
        inp = output; output = []
        if not inp:
            break
        prev = inp[-1]
        prev_side = ex * (prev[1] - ay) - ey * (prev[0] - ax)
        for cur in inp:
            cur_side = ex * (cur[1] - ay) - ey * (cur[0] - ax)
            if (cur_side >= 0) != (prev_side >= 0):
                t = cur_side / (cur_side - prev_side)
                output.append((cur[0] + t * (prev[0] - cur[0]),
                               cur[1] + t * (prev[1] - cur[1])))
            if cur_side >= 0:
                output.append(tuple(cur))
            prev, prev_side = cur, cur_side
    if len(output) < 3:
        return 0.0
    xs = np.array([q[0] for q in output]); ys = np.array([q[1] for q in output])
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(np.roll(xs, -1), ys)) / 2.0)

def t_footprint_mask(lx, ly):
    """保留兼容：local-frame 点阵列 -> 是否在 T 足迹内（v1 栅格接口）"""
    top = (np.abs(lx) <= 0.05) & (ly >= 0.02 - 1e-9) & (ly <= 0.05 + 1e-9)
    stem = (np.abs(lx) <= 0.015) & (ly >= -0.05 - 1e-9) & (ly <= 0.02 + 1e-9)
    return top | stem

T_AREA = 0.0051

# ---------------------------------------------------------------------------
# stage2 双指标之二：覆盖率定性阶梯（决策 D7 细化，数学推导见 research-log #4.6-B）
# 分档边界 = 现行位置容差 T=15mm 的几何分数处的精确覆盖率（cov = 1 − d/51 精确律；
# d>15mm 后改用分段精确值 7/17、4/17，均为有理数）：
#   优  d≤ 3.75mm (T/4) : cov ≥ 1 − 3.75/51 = 92.65%
#   良  d≤ 7.50mm (T/2) : cov ≥ 1 − 7.50/51 = 85.29%
#   中上 d≤11.25mm(3T/4): cov ≥ 1 −11.25/51 = 77.94%
#   中  d≤15mm    (T)   : cov ≥ 12/17       = 70.59%   ← 覆盖成功线（决策 D7）
#   可  d≤30mm    (2T)  : cov ≥ 7/17        = 41.18%
#   弱  d≤60mm    (4T)  : cov ≥ 4/17        = 23.53%
#   失  其余
# 注（research-log #4.8 勘误）：d 为轴向（x 或 y 单轴）等效偏移，cov=1−d/51 不适用于
# 斜向平移或旋转；任意位姿直接以 coverage 值归档。旋转-coverage 映射修正表（物理角度）：
#   5°=91.90 / 10°=84.61 / 20°=71.89 / 21.12°=70.59(中/可界) / 57.74°=41.18(可/弱界) /
#   90°=35.29(=6/17) / 180°=58.82(=10/17)。实现本体无改动。
COVERAGE_SUCCESS_TAU = 12 / 17
TIER_LABELS = ["优", "良", "中上", "中", "可", "弱", "失"]
_TIER_EDGES = [(1 - 3.75/51, "优"), (1 - 7.5/51, "良"), (1 - 11.25/51, "中上"),
               (12/17, "中"), (7/17, "可"), (4/17, "弱")]

def coverage_tier(cov):
    """连续覆盖率 → 定性阶梯标签（无效输入返回 '—'）"""
    if cov != cov:  # NaN
        return "—"
    for min_cov, label in _TIER_EDGES:
        if cov >= min_cov:
            return label
    return "失"

def t_region_coverage(model, data, block_body="T_block", sign_body="T_sign", **_ignored):
    """覆盖率 = 面积(T_block ∩ T_sign) / 面积(T)，在末帧的 XY 平面投影，∈[0,1]。"""
    try:
        sb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sign_body)
        bb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block_body)
        if sb < 0 or bb < 0:
            return float("nan")

        rects = [(0.0, 0.035, 0.05, 0.015), (0.0, -0.015, 0.015, 0.035)]
        shape_verts = {}
        for bid in (sb, bb):
            R = data.xmat[bid].reshape(3, 3)[:2, :2]
            p = data.xpos[bid][:2]
            polys = []
            for cx, cy, hx, hy in rects:
                loc = _rect_corners(cx, cy, hx, hy)          # (4,2)
                world = (R @ loc.T).T + p                     # rotate + translate
                polys.append(world)
            shape_verts[bid] = polys                          # [rectA(4,2), rectB(4,2)]

        inter = 0.0
        for vb in shape_verts[bb]:
            for vs in shape_verts[sb]:
                inter += _clip_convex(vb.tolist(), vs.tolist())
        cov = inter / T_AREA
        return float(min(1.0, max(0.0, cov)))
    except Exception:
        return float("nan")

