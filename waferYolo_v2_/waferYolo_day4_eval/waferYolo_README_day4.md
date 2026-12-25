# Day 4 v2 说明书：6 档防漏检扫参、弱缺陷/跨缝拆分与三区置信路由

---

## 一、人话讲明白（v2 为什么引入“三区置信路由”）

在传统方案里，只设一个阈值 `conf=0.15` 做“非黑即白”拦截，线上会遇到两难死结：
- 阈值设低（`0.15`）：确实防漏检，但真实机台偶尔的铜框反光与散斑漂移全会跳告警，复判员每天看上千张误报图产生**告警疲劳**，反而把真缺陷顺手放跑。
- 阈值设高（`0.50`）：误报少，但弱对比度小空洞（`+25 gray`）置信度经常只有 `0.25~0.40`，直接一刀切就漏检逃逸了。

所以 v2 在 Day 4 新增了**三区置信路由（`waferYolo_triage_policy.json`）**：
1. **`PASS`（`< t_low`，默认 `< 0.15`）**：高置信无缺陷，**自动放行**。
2. **`REVIEW`（`[t_low, t_high)`，默认 `[0.15, 0.50)`）**：模糊灰区（弱空洞或疑似误报），**送人工复判并自动入队 Active Learning 训练集**，只让复判员把精力花在这极少数拿不准的图上。
3. **`REJECT`（`>= t_high`，默认 `>= 0.50`）**：高置信确凿缺陷，**自动拦截**。

同时 Day 4 v2 新增了**单片误杀数（`FP/Wafer`）**、**弱缺陷召回（`weak_recall`）**与**跨 4 路拼缝召回（`cross_seam_recall`）**三项产线核心指标。

---

## 二、一键执行命令（Windows PowerShell）

```powershell
E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe waferYolo_day4_eval\waferYolo_eval_sweep.py
E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe waferYolo_day4_eval\waferYolo_verify_day4.py
```

---

## 三、实验与调参

| 参数 (`waferYolo_day4_config.yaml`) | 默认值 | 调大后的现象 | 调小后的现象 |
| :--- | :--- | :--- | :--- |
| `triage_policy.t_low` | `0.15` | 自动放行变多、人工复判量减少，但弱空洞落入 `PASS` 逃逸风险上升 | 几乎零逃逸，但进入 `REVIEW` 的灰区图增多 |
| `triage_policy.t_high` | `0.50` | 自动拦截更精准（零错杀），但更多中置信度缺陷被送往 `REVIEW` | 自动拦截率提高，但硬负误报可能直接触发自动拦截 |

---

## 四、常见排错与领导亲验清单
- **领导亲验**：打开 `waferYolo_day4_eval/out/baseline/waferYolo_triage_policy.json` 查看 `PASS / REVIEW / REJECT` 占比与 `pass_escape_tiles`；打开 `waferYolo_compare_models.csv` 核对双模型的 `weak_recall`、`seam_recall` 与 `fp_per_wafer`。
