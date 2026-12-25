# Day 1 v2 说明书：4 路拼接物理考卷 + 真实 4 路良品混合注入接口

---

## 一、人话讲明白（v2 相比 v1 改了什么、为什么改）

在原版 v1 的失败复盘里，我们揪出了最要命的隐患：**用“单图模式 + 探照灯强对比度 + 统一细黑环”做合成集，模型靠背捷径考出 `1.0000` 虚高分，上线撞上真实 4 路机台图会立刻误杀爆炸并漏掉弱空洞。**

所以 v2 在 Day 1 动了三次大手术：
1. **全部 48 片晶圆真走 C++ `v2.5` 4 路拼接全链路**：每片图先拆成 4 路重叠 80 px 的通道，注入真实的往复奇偶行锯齿、通道横向/纵向偏移、探头增益衰减、水距明暗斜坡和通道异质粗细散斑，再真正走一遍 `wafer_preprocess_cli.exe` 4 路拼接，并按 `diag.json` 的 `global_poses` 把标注多边形精确映射回拼接画布。
2. **彻底切断捷径特征**：真缺陷不再人人戴黑环（仅 50% 随机出现弱暗环，且 50% 铜框/良性铜点也带微暗边）；约 **38% 真缺陷是仅比局部背景亮 `+24~+45 gray` 的弱对比度微缺陷**，且不再抹平空洞周围的微凸点；每片正样本还强制放入 **跨 4 路拼缝缺陷**。
3. **预留热插拔真实 4 路良品混合注入（`hybrid_4ch_dir`）**：以后只要拿到 20～50 片真实机台的 4 路良品原图（无需一张真缺陷图），把目录填进配置，系统自动在真实晶圆底板上跨重叠通道一致注入缺陷再走 C++ 4 路拼接，直接消灭 80% 合成转真实域偏移。

---

## 二、一键执行命令（Windows PowerShell）

```powershell
# 1. 生成 v2 Day 1 基线（48 片全走 4 路 C++ 拼接，写出 out/baseline/ 并锁指纹）
E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe waferYolo_day1_data\waferYolo_gen_synth.py

# 2. 运行 Day 1 v2 自动化验收（含 4 路桥接 + hybrid_4ch_dir 热插拔接口实测）
E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe waferYolo_day1_data\waferYolo_verify_day1.py

# 3. 未来接入真实机台 4 路良品目录做混合注入（写进实验轨，不动基线）
E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe waferYolo_day1_data\waferYolo_gen_synth.py `
  --mode hybrid_4ch_dir --hybrid-root D:\real_good_wafers_4ch --exp exp_hybrid_real
```

---

## 三、实验与调参（关键物理参数说明）

| 参数 (`waferYolo_day1_config.yaml`) | 默认值 | 调大后的现象 | 调小后的现象 |
| :--- | :--- | :--- | :--- |
| `weak_defect_ratio` | `0.38` | 弱对比度微缺陷比例升高，考卷更贴近最严苛机台场景，但过极端会拉低收敛速度 | 画面变“简单”，容易重新落入实验室虚高分陷阱 |
| `dark_rim_prob_defect` / `distractor` | `0.50` / `0.50` | 保持两者接近 50% 可彻底切断“黑环=缺陷”捷径 | 若真缺陷 100% 带黑环而干扰 0% 带黑环，模型会偷懒只看黑环 |
| `four_channel_physics.gain_range` | `[0.82, 1.18]` | 通道衰减更大，重点压测 Stage 3 Huber-Deming 亮度均衡稳定性 | 通道过于均匀，失去 4 路异质探头压测价值 |

---

## 四、常见排错与领导亲验清单

### 常见排错
1. **报错 `[配准残差熔断]`**：通常是因为手工把 `mech_dx_range` / `mech_dy_range` 调超出了 `wafer_preprocess.yaml` 的 `searchMarginX=20` / `searchMarginY=15`。
2. **报错 `hybrid_4ch_dir 目录下未找到含 ch0.png..ch3.png 的子目录`**：请确认每片真实良品晶圆按 `<根目录>/<晶圆号>/ch0.png..ch3.png` 存放。

### 领导亲验（30 秒手检）
1. 查看 `waferYolo_day1_data/out/baseline/manifest.json`：核对 `schema = waferYolo_day1_manifest_v2`、`l1_pixel_sha256` 与 `l2_alert_sha256` 双指纹齐全、`weak_defects > 0`、`cross_seam_defects > 0`。
2. 打开任意一张生成图，放大观察 `y≈340/640/940` 附近拼缝与弱空洞质感，确认图像保留了真实 4 路拼接后的微弱颗粒与低对比度特征。
3. 执行 `waferYolo_verify_day1.py`，确认 `[PASS]` 且 `hybrid_4ch_dir=OK`。
