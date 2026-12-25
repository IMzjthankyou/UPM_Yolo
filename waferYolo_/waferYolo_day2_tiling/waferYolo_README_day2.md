# Day 2 说明书：640×640 重叠滑窗切块与晶圆整片分组

---

## 一、人话讲明白（为什么要切块、为什么要重叠、为什么要按晶圆整片分集）

1. **为什么把 1280×1280 切成 640×640？**
   - 直接把 1280×1280 大图强行缩成 640×640 喂给 YOLO，直径 16 像素的小白凸点（`white_bump`）和微空洞（`void`）会被缩成 8 像素，直接淹没在背景散斑里造成漏检。
   - 用 640×640 滑窗原分辨率切块，缺陷像素一丁点都不缩水，同时显存占用小（6 GB 显卡跑得飞快）。
2. **为什么要留 128 像素重叠带（`overlap_px = 128`）？**
   - 如果一刀死切不重叠，刚好骑在切缝上的空洞或分层会被腰斩成两半，导致漏检或面积算错。留出 ≥128 px 重叠后，每个缺陷（哪怕是大片分层）都至少会在其中一块里完整出现。
3. **为什么要按整片晶圆 8:2 分 `train/val`，绝不能切完块再随机打乱？**
   - 同一片晶圆切出来的相邻块有 128 像素是完全一模一样的重叠区！如果先切块再随机分集，就会发生“训练和考试考了同一张图的重叠角”，验证集分数虚高（数据泄漏），上线立刻拉胯。
4. **为什么透传 `preprocess_yaml_sha256`？**
   - 把 Day 1 的预处理配置指纹一路写进 `waferYolo_dataset.yaml` 与 `manifest.json`，形成端到端不可抵赖的数据血缘链。

---

## 二、一键执行命令（Windows PowerShell）

```powershell
# 1. 运行 Day 2 基线滑窗切块（默认读 Day 1 基线，输出至 out/baseline/ 并冻结指纹）
.\.venv\Scripts\python.exe waferYolo_day2_tiling\waferYolo_tile_dataset.py

# 2. 运行 Day 2 自动化验收（核验 640x640、晶圆零交集、3类全覆盖、空标签保留、叠画图、YAML指纹）
.\.venv\Scripts\python.exe waferYolo_day2_tiling\waferYolo_verify_day2.py
```

---

## 三、实验与调参（关键参数与双轨隔离）

| 参数 (`waferYolo_day2_config.yaml`) | 默认值 | 调大后的现象 | 调小后的现象 |
| :--- | :--- | :--- | :--- |
| `tile_size` | `640` | 单块视野更大、分层上下文更全，但显存占用增加且小缺陷占比下降 | 小空洞相对更大，但大片分层容易被截断、切块数量暴增 |
| `overlap_px` | `128` | 跨缝缺陷保护更稳，但切块数与训练耗时增加 | 切块更少更快，但大于重叠宽度的分层容易在边界受损 |
| `min_visible_area_ratio` | `0.30` | 边界半截残缺标签被过滤得更干净，Precision 更稳 | 留住更多边角碎缺陷，但容易引入仅露一角的难学样本导致误报 |

```powershell
# 双轨实验示例：测试 overlap=192 写进独立实验轨 out/exp_ov192/，绝不碰 out/baseline/
.\.venv\Scripts\python.exe waferYolo_day2_tiling\waferYolo_tile_dataset.py --exp exp_ov192 --overlap 192
```

---

## 四、常见排错与领导亲验清单

### 常见排错
1. **报错 `[严重泄漏] train 与 val 存在相同晶圆`**：检查是否手动混拷了文件；脚本默认使用 `_stratified_wafer_split` 按 `wafer_id` 整片切分。
2. **报错 `坐标越界不在 [0, 1]`**：通常是手工编辑 `.txt` 标签写错坐标或未归一化；请用 `waferYolo_tile_dataset.py` 自动裁剪生成。
3. **报错 `preprocess_yaml_sha256 透传不一致`**：说明上游 Day 1 生成后有人改动了 `wafer_preprocess.yaml`，需确认是否应重跑实验轨。

### 领导亲验（30 秒手检）
1. 打开 `waferYolo_day2_tiling/out/baseline/overlays/` 里的任意 2 张叠画图，肉眼确认彩色半透明轮廓线严丝合缝贴在亮白缺陷的 50% 过渡带上，铜框假分层处干干净净无画框。
2. 打开 `waferYolo_day2_tiling/out/baseline/waferYolo_dataset.yaml`，确认 `names` 为 `{0: void, 1: delam, 2: white_bump}` 且 `waferYolo_meta.preprocess_yaml_sha256` 与 Day 1 完全一致。
3. 执行 `.\.venv\Scripts\python.exe waferYolo_day2_tiling\waferYolo_verify_day2.py`，确认输出 `[PASS] Day 2 验收全部通过`。
