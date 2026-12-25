# Day 4 说明书：防漏检 6 档调参、FN/FP 错题本与双模型横评

---

## 一、人话讲明白（为什么要扫阈值、什么是错题本）

1. **为什么不能只看默认阈值 `conf=0.25`？**
   - 晶圆超声检测的核心红线是 **“宁可误杀，绝不放过”**。一片带分层（`delam`）或空洞（`void`）的晶圆如果漏检流到下游封测，损失可能是一整批次；而偶尔把铜框误报出来，复判员 1 秒钟就能点掉。
   - 把 `conf` 从 `0.05` 一路扫到 `0.50`（共 6 档），就能看清每往高调一档，**召回率（抓全能力）降了多少、硬负误杀（误报铜框/散斑）少了几次**，从而挑出最稳妥的推荐阈值。
2. **什么是 FN / FP 错题本？**
   - **FN（False Negative，漏检）**：真实有缺陷（画黄框），但模型没框出来——这是头号敌人，优先解决。
   - **FP（False Positive，误杀）**：背景/铜框本来没缺陷，模型胡乱画了红框——尤其要盯紧纯硬负空图上的误杀数 `hard_neg_fp_boxes`。
   - 把所有错题画框存图，工程师一眼就能定位“到底是小空洞太弱、还是铜框边缘反光太强”，再有针对性地补数据或调参数。

---

## 二、一键执行命令（Windows PowerShell）

```powershell
# 1. 运行 Day 4 双模型 6 档扫参、错题本归档与横评（写入 out/baseline/ 并冻结指纹）
.\.venv\Scripts\python.exe waferYolo_day4_eval\waferYolo_eval_sweep.py

# 2. 运行 Day 4 自动化验收（核验 6 档变化、FN/FP 目录、推荐阈值 JSON、横评表）
.\.venv\Scripts\python.exe waferYolo_day4_eval\waferYolo_verify_day4.py
```

---

## 三、实验与调参（关键参数调大/调小现象）

| 参数 (`waferYolo_day4_config.yaml`) | 默认值 | 调大后的现象 | 调小后的现象 |
| :--- | :--- | :--- | :--- |
| `conf`（置信度阈值） | 扫 `0.05~0.50` | 误杀（FP）快速减少、Precision 升高，但弱空洞/小凸点开始漏检（FN 增加） | 召回率冲高、几乎不漏检，但低分噪点/铜框误杀（FP）增加 |
| `iou_match`（真值匹配交并比） | `0.45` | 要求预测框与真值框贴得更严，偏一点就算错（评估更苛刻） | 只要沾边就算命中（容易掩盖定位漂移） |

```powershell
# 双轨实验示例：评测 Day 3 某个实验轨模型，写进 out/exp_e60/，不污染基线
.\.venv\Scripts\python.exe waferYolo_day4_eval\waferYolo_eval_sweep.py --upstream waferYolo_day3_train\out\exp_e60 --exp exp_e60
```

---

## 四、常见排错与领导亲验清单

### 常见排错
1. **报错 `Day 4 清单为空（拒绝空清单放行）`**：检查传入 `--manifest` 是否指向了损坏或空的 JSON 文件。
2. **某模型在 `0.05` 档误杀较多**：属正常现象（`0.05` 极度保守）；查看 `waferYolo_recommended_thresholds.json` 选用既达标高召回又压低硬负误杀的推荐档位即可。

### 领导亲验（30 秒手检）
1. 打开 `waferYolo_day4_eval/out/baseline/waferYolo_compare_models.csv`，一眼横向比较 `yolo11n_seg` 与 `yolo26n_seg` 的召回率、误杀数与推理耗时（ms/tile、FPS）。
2. 打开 `waferYolo_day4_eval/out/baseline/waferYolo_threshold_sweep.csv`，确认 6 档阈值齐全且预测数随阈值升高逐步收紧。
3. 抽看 `error_book/yolo11n_seg/{FN,FP}` 与 `error_book/yolo26n_seg/{FN,FP}` 里的带框错题图（或零漏检边界关注图），并执行 `waferYolo_verify_day4.py` 确认 `[PASS]`。
