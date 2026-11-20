# C006只读环境上下文（输入准备，未运行诊断）

观察时间：2026-10-16 14:53 +08。依据规划端明确只读资料请求；只读FAILED_ENTRY_INPUT_PINS中绑定的env_gym_ee.py/helper.py，原始字节SHA逐项匹配。未导入这两个模块、未构造backend/physics/renderer、未修改外部文件、未执行控制/forward/训练/新root。C005继续关闭。

## 观测及reset的直接依赖（源码事实）

- get_observation先对同一个renderer依次update_scene(top_view)/render().copy()与side_view/render().copy()；五个joint标量是data.qpos[act_ids]转Python float。结果写入self._obs并返回。该函数没有mj_forward或mj_step调用。
- __init__从XML构造model/data/renderer；width/height默认224，act_ids由ACTUATOR名称查得并作为qpos索引使用。模型/renderer的C层具体缓存未在这两个Python文件展开，不推断其状态完整性。
- reset调用Gymnasium reset处理种子，再将current_step置0，mj_resetDataKeyframe(key_id)，随机T_block平面位置与yaw quaternion；写model.body_pos[sign_body][:2]为sign_home_xy/target_xy，然后mj_forward并get_observation。
- step写mocap XY，按0.1秒/model.opt.timestep执行mj_step；data.ctrl[act_ids]每次设为data.qpos[act_ids]。之后先get_observation，再调用helper.check_xy_pose_match并递增current_step。此处仅提供源码上下文，C006未获准执行动作。
- helper.check_xy_pose_match读取site_xpos/site_bodyid/xmat，计算距离/yaw和联合谓词；调用者指定15mm/5deg。其返回的dyaw还含min(180-yaw_err_deg,yaw_err_deg)，原代码逐字摘录保留，不在本任务改变或另推任务语义。该helper不被get_observation直接调用。

## 已保存与未知边界

C005失败完整cut的native包保存MjData原生bytes/integration、model.body_pos/body_quat、current_step/absolute_horizon、target_xy、环境RNG及两帧输入/校验和；它没有序列化整个MjModel或renderer对象。固定实现位置：plans/20261016_multiroot_correction/source_snapshot_v3/research/privileged_native_cut/native.py 与research/control_induced_transfer/native_entry.py（均为项目内已冻结源码）。

未保存失败当时actual RGB/joint通道差异；renderer内部scene/context/缓存、其他MjModel数组、act_ids/sign_home_xy等构造或wrapper字段在失败点的值/是否变化未观测。未保存并不证明需要保存或已改变；不能据此认定根因、归咎codec、放宽输入hash或替换bank pixels。最小诊断必须先保留expected/actual与相关状态证据，再判因。

SHA按原始文件字节计算；下方行号按Python文本读取的通用换行语义标注（helper.py原字节含特殊CR换行），只在本项目文档中规范显示换行，不改上游文件。

## 原文件身份

| File | SHA-256 |
|---|---|
| C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\env_gym_ee.py | 142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284 |
| C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\helper.py | 01bf678a259f85c222bb70e60753f5858eee628bc9d4013008c31d255e0a8d59 |

### env_gym_ee.py: __init__ (lines 36–107)

Original file: `C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\env_gym_ee.py`; SHA-256 `142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284`.

```text
36:     def __init__(self, xml_path, max_steps=1000, render_mode="rgb_array",
37:                  width=224, height=224, target_xy=None):
38:         super().__init__()
39:         self.render_mode = render_mode
40:         self.max_steps = max_steps
41:         self.pos_random_range = 0.05
42:         self.width = width
43:         self.height = height
44: 
45:         self.model = mujoco.MjModel.from_xml_path(str(xml_path))
46:         self.data = mujoco.MjData(self.model)
47: 
48:         try:
49:             self.renderer = mujoco.Renderer(self.model, height=height, width=width)
50:         except Exception as exc:  # noqa: BLE001 - translate to an actionable error
51:             raise RuntimeError(
52:                 "Failed to create the MuJoCo GLFW/WGL renderer. "
53:                 "This is the usual hybrid-GPU / virtual-display crash point. "
54:                 "Please close remote-graphics tools (UU远程/GameViewer, spacedesk, "
55:                 "Parsec, Sunshine/Moonlight, virtual displays), make sure a real "
56:                 "monitor session is active, and verify the per-app GPU preference "
57:                 "for this python.exe is set to 'High performance'."
58:             ) from exc
59: 
60:         self.act_names = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
61:         self.act_ids = [
62:             mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
63:             for n in self.act_names
64:         ]
65:         self.mocap_id = self.model.body("target_mocap").mocapid[0]
66: 
67:         t_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "T_block")
68:         self.t_qpos_adr = self.model.jnt_qposadr[self.model.body_jntadr[t_body_id]]
69: 
70:         # T_sign has no joint: its pose is a model field, so reset() can move it and
71:         # mj_forward then makes the render AND the T_sign_anchor predicate follow from
72:         # that one write. None = leave it exactly where the XML welded it (default
73:         # protocol, byte-identical to before this argument existed).
74:         self.sign_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "T_sign")
75:         self.sign_home_xy = self.model.body_pos[self.sign_body][:2].astype(np.float64).copy()
76:         self.target_xy = None
77:         if target_xy is not None:
78:             xy = np.asarray(target_xy, dtype=np.float64).reshape(-1)
79:             if xy.size != 2:
80:                 raise ValueError(f"target_xy needs 2 values, got {xy.tolist()}")
81:             if np.linalg.norm(xy - self.sign_home_xy) > 0.15:
82:                 raise ValueError(
83:                     f"target_xy {xy.tolist()} is >150 mm from the authored pose "
84:                     f"{self.sign_home_xy.tolist()}; refusing to invent an out-of-workspace goal"
85:                 )
86:             self.target_xy = xy
87: 
88:         self.action_space = spaces.Box(
89:             low=np.array([-1.0, -1.0], dtype=np.float32),
90:             high=np.array([1.0, 1.0], dtype=np.float32),
91:             dtype=np.float32,
92:         )
93:         self.observation_space = spaces.Dict(
94:             {
95:                 "cam_top": spaces.Box(low=0, high=255, shape=(height, width, 3), dtype=np.uint8),
96:                 "cam_side": spaces.Box(low=0, high=255, shape=(height, width, 3), dtype=np.uint8),
97:                 **{
98:                     name: spaces.Box(low=STATE_LOW, high=STATE_HIGH, shape=(), dtype=np.float32)
99:                     for name in self.act_names
100:                 },
101:             }
102:         )
103: 
104:         self.current_step = 0
105:         self.key_id = 0
106:         self._obs = None
107:         self._closed = False
```

### env_gym_ee.py: _set_mocap_2d (lines 110–114)

Original file: `C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\env_gym_ee.py`; SHA-256 `142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284`.

```text
110:     def _set_mocap_2d(self, action):
111:         """action: [target_x, target_y] in mocap frame (absolute position)."""
112:         dx, dy = action
113:         org_pos = self.data.mocap_pos[self.mocap_id]
114:         self.data.mocap_pos[self.mocap_id] = [dx, dy, org_pos[2]]
```

### env_gym_ee.py: get_observation (lines 116–129)

Original file: `C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\env_gym_ee.py`; SHA-256 `142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284`.

```text
116:     def get_observation(self):
117:         self.renderer.update_scene(self.data, camera="top_view")
118:         img_top = self.renderer.render().copy()
119: 
120:         self.renderer.update_scene(self.data, camera="side_view")
121:         img_side = self.renderer.render().copy()
122: 
123:         state = {
124:             name: float(self.data.qpos[jid])
125:             for name, jid in zip(self.act_names, self.act_ids)
126:         }
127: 
128:         self._obs = {"cam_top": img_top, "cam_side": img_side, **state}
129:         return self._obs
```

### env_gym_ee.py: reset (lines 132–159)

Original file: `C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\env_gym_ee.py`; SHA-256 `142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284`.

```text
132:     def reset(self, seed=None, options=None):
133:         super().reset(seed=seed)
134: 
135:         self.current_step = 0
136:         mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)
137: 
138:         # Randomize T_block planar position (same distribution as upstream).
139:         self.data.qpos[self.t_qpos_adr:self.t_qpos_adr + 2] = [
140:             self.np_random.uniform(0.25 - self.pos_random_range, 0.25 + self.pos_random_range),
141:             self.np_random.uniform(-self.pos_random_range, self.pos_random_range),
142:         ]
143:         self.data.qpos[self.t_qpos_adr + 2] = 0.01
144: 
145:         # Randomize T_block yaw (quaternion around z).
146:         rad = self.np_random.uniform(-0.5, 0.5)
147:         self.data.qpos[self.t_qpos_adr + 3:self.t_qpos_adr + 7] = [
148:             np.cos(rad), 0.0, 0.0, np.sin(rad)
149:         ]
150: 
151:         # Place the target sign. Writing the home xy back is a no-op, so the default
152:         # protocol is untouched, and a shared env object recovers after a probe run.
153:         # No np_random draw here: block randomization must stay seed-reproducible.
154:         self.model.body_pos[self.sign_body][:2] = (
155:             self.sign_home_xy if self.target_xy is None else self.target_xy
156:         )
157: 
158:         mujoco.mj_forward(self.model, self.data)
159:         return self.get_observation(), {}
```

### env_gym_ee.py: step (lines 161–190)

Original file: `C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\env_gym_ee.py`; SHA-256 `142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284`.

```text
161:     def step(self, action):
162:         """action: [target_x, target_y]; returns gymnasium 5-tuple."""
163:         action = np.asarray(action, dtype=np.float32).reshape(-1)
164:         if action.shape[0] != 2:
165:             raise ValueError(f"Expected 2D action [x, y], got shape {action.shape}")
166: 
167:         self._set_mocap_2d(action)
168: 
169:         control_dt = 1.0 / 10.0  # 10 Hz, matching metadata render_fps
170:         sim_steps = int(control_dt / self.model.opt.timestep)
171:         for _ in range(sim_steps):
172:             self.data.ctrl[self.act_ids] = self.data.qpos[self.act_ids]
173:             mujoco.mj_step(self.model, self.data)
174: 
175:         obs = self.get_observation()
176: 
177:         ok, dxy, dyaw = check_xy_pose_match(
178:             self.model, self.data, "T_sign_anchor", "T_block_anchor",
179:             pos_tol=0.015, yaw_tol_deg=5.0,
180:         )
181: 
182:         reward = -0.01
183:         if ok:
184:             reward += 20.0
185: 
186:         self.current_step += 1
187:         terminated = bool(ok)
188:         truncated = self.current_step >= self.max_steps
189:         info = {"dxy": float(dxy), "dyaw": float(dyaw), "success": terminated}
190:         return obs, reward, terminated, truncated, info
```

### env_gym_ee.py: close (lines 200–211)

Original file: `C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\env_gym_ee.py`; SHA-256 `142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284`.

```text
200:     def close(self):
201:         """Release the MuJoCo GL context while the GLFW module is still alive."""
202:         if self._closed:
203:             return
204:         self._closed = True
205:         if getattr(self, "renderer", None) is not None:
206:             try:
207:                 self.renderer.close()
208:             except Exception:  # noqa: BLE001 - best effort at shutdown
209:                 pass
210:             self.renderer = None
211:         return super().close()
```

### helper.py: check_xy_pose_match (lines 15–44)

Original file: `C:\Users\28389\Desktop\lerobot\so101-workspace\work\pushT-so100\src\helper.py`; SHA-256 `01bf678a259f85c222bb70e60753f5858eee628bc9d4013008c31d255e0a8d59`.

```text
15: def check_xy_pose_match(model, data, site_a_name, site_b_name, pos_tol=0.01, yaw_tol_deg=5.0):
16:     # 1. 获取 Site 的全局 ID
17:     site_a_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_a_name)
18:     site_b_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_b_name)
19: 
20:     # 2. 获取 Site 的全局位置 (xpos)
21:     # site.xpos 已经包含了 body 的位置和 site 自身的偏移
22:     pa = data.site_xpos[site_a_id][:2]
23:     pb = data.site_xpos[site_b_id][:2]
24:     xy_dist = np.linalg.norm(pa - pb)
25: 
26:     # 3. 获取 Site 所在 Body 的旋转矩阵
27:     # 注意：site 本身也有旋转，但通常我们对比 body 的朝向
28:     body_a_id = model.site_bodyid[site_a_id]
29:     body_b_id = model.site_bodyid[site_b_id]
30:     
31:     mat_a = data.xmat[body_a_id].reshape(3, 3)
32:     mat_b = data.xmat[body_b_id].reshape(3, 3)
33: 
34:     # 4. 计算 Yaw 角度 (从旋转矩阵提取)
35:     # 假设物体绕 Z 轴旋转，使用 atan2(R[1,0], R[0,0])
36:     yaw_a = np.arctan2(mat_a[1, 0], mat_a[0, 0])
37:     yaw_b = np.arctan2(mat_b[1, 0], mat_b[0, 0])
38:     
39:     # 角度差值处理 (Wrap to [-pi, pi])
40:     yaw_err = (yaw_a - yaw_b + np.pi) % (2 * np.pi) - np.pi
41:     yaw_err_deg = np.abs(np.degrees(yaw_err))
42: 
43:     is_match = (xy_dist <= pos_tol) and (yaw_err_deg <= yaw_tol_deg)
44:     return is_match, xy_dist, min(180-yaw_err_deg,yaw_err_deg)
```
