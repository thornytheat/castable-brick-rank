# 耐火浇注料与窑衬砖材配方排序接口与数据契约规范

## 1. 候选配方输入契约（`RecipeCandidate`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `recipe_id` | `string` | 配方牌号唯一标识；空串、`__PAD__`、`PAD` 等哨兵值将被隔离 |
| `furnace_id` | `string` | 窑炉/钢包编号（如 `LF-02`、`EAF-05`） |
| `zone_id` | `string` | 炉衬分区（`slag_line` / `impact_pad` / `hearth_bottom` / `tuyere_ring` / `tap_hole` 等） |
| `shard_id` | `string` | 上报分片标识，用于跨分区规约与晚到撤回 |
| `campaign_ts` | `int` | 炉役试验 Unix 时间戳（秒），必须满足 `campaign_ts <= window_cutoff_ts` |
| `seq_no` | `int` | 分片内观测序号，用于规范排序稳定消歧 |
| `alumina_magnesia_ratio` | `float` | 铝镁比（Al2O3/MgO），须有限 |
| `thermal_shock_cycles` | `float` | 1100°C 热震抗剥落循环次数，须有限 |
| `slag_basicity_index` | `float` | 炉渣碱度匹配系数（CaO/SiO2），须有限 |
| `cold_crushing_strength` | `float` | 常温耐压强度（MPa），须有限 |
| `spall_resistance_label` | `float` | 历史抗剥落表现标签（建议 `[0, 1]`） |
| `status` | `string` | 牌号状态；仅 `active` 参与计算，`discontinued`/`retired` 等零贡献 |
| `is_padding` | `bool` | 批填充标志；为 `true` 时零贡献隔离 |
| `sample_weight` | `float` | 样本正权重（默认 `1.0`），非正值将被过滤 |

## 2. 数值规约与精度契约

- **固定定点缩放因子**：`SCALE_FACTOR = 100_000_000_000`（`10^11`），所有分片积分权重、得分总和、损失总和与四维梯度总和以精确整数存储。
- **零方差保护**：若分区内某维中心方差 `<= 1e-18`，该维标准化值固定为 `0.0`，`zero_variance_mask` 对应位置为 `true`。
- **空分区保护**：分区无有效样本时返回 `is_empty=true` 及全零统计向量，不抛出除零异常。
- **跨调度一致性**：同一候选集合经 `single_item`、`micro_batch`、`full_batch`、`shuffled`、`multi_zone_shard`、`padded_masked` 六种路径运行后，必须满足：
  - `fixed_score_sum` 整数差值为 `0`
  - `fixed_grad_sums` 四维整数差值全为 `0`
  - `next_weights` 最大漂移为 `0.0`
  - 候选配方排序序列完全一致

## 3. SQLite WAL 检查点表结构

### 3.1 `refrac_epochs`
- `epoch_id INTEGER PRIMARY KEY`：单调递增轮次编号（初始创世轮次为 `0`）
- `parent_epoch INTEGER`：上一有效轮次或回滚目标轮次
- `campaign_step INTEGER NOT NULL`：用于学习率衰减调度的步数
- `weights_json TEXT NOT NULL`：四维排序权重 JSON 数组
- `fixed_weight_sum INTEGER NOT NULL`：累计 `10^11` 定点权重和
- `fixed_score_sum INTEGER NOT NULL`：累计 `10^11` 定点得分和
- `fixed_grad_sums_json TEXT NOT NULL`：累计四维 `10^11` 定点梯度和 JSON 数组
- `status TEXT NOT NULL`：`active` 或 `rolled_back`
- `note TEXT NOT NULL`：操作说明
- `created_at TEXT NOT NULL`：UTC ISO-8601 时间戳

### 3.2 `lining_commits`
- `batch_key TEXT PRIMARY KEY`：幂等提交主键
- `epoch_id INTEGER NOT NULL`：归属轮次
- `zone_id TEXT NOT NULL` / `shard_id TEXT NOT NULL`：主分区与主分片
- `payload_digest TEXT NOT NULL`：规范化载荷 SHA-256 摘要
- `item_count INTEGER NOT NULL`：有效入账样本数
- `ledger_json TEXT NOT NULL`：完整 `10^11` 定点分片账本快照（含该批次聚合 `fixed_weight_sum` / `fixed_score_sum` / `fixed_grad_sums`，供撤回后确定性重建）
- `retracted INTEGER NOT NULL DEFAULT 0`：是否已撤回（`0/1`）。撤回是**单调永久墓碑**：任何时刻都不会被回滚清零；同一 `batch_key` 再次提交一律拒绝（`RetractedBatchError`，HTTP `409`，`error_code="retracted_batch_key"`），修正后的数据必须使用全新 `batch_key`
- `created_at TEXT NOT NULL`：提交时间

### 3.3 `spall_holds`
- `hold_id INTEGER PRIMARY KEY AUTOINCREMENT`
- `epoch_id INTEGER NOT NULL` / `expected_epoch INTEGER NOT NULL`
- `shard_id TEXT NOT NULL` / `zone_id TEXT NOT NULL`
- `reason TEXT NOT NULL`：隔离或过期拒绝原因
- `grad_norm REAL NOT NULL` / `attenuation_factor REAL NOT NULL`
- `created_at TEXT NOT NULL`

### 3.4 撤回与回滚后的规范重建（recovery replay）

- 每次 `retract` 或将 `rollback` 截断到目标轮次后，账本在同一个 `BEGIN IMMEDIATE` 事务内把所有仍有效（`retracted=0`；回滚时另加 `epoch_id <= target_epoch` 边界）的提交按 `epoch_id` 顺序取出，用与提交时相同的 `RankOptimizerConfig` 与 `FormulaRankStepper`，逐条灌入 `ledger_json` 中保存的精确 `10^11` 聚合并执行一次梯度步进。
- 重建出的 `weights` 与 `campaign_step` 与“只用有效批次按原顺序重跑”严格一致（浮点量化在十进制域确定性复现，差值为 `0.0`），且与原始 `micro_batch_size` 无关：微批切分只改变分片分组，不改变每个提交一次步进的聚合输入。
- 重建只流式扫描提交账本（时间 O(有效批次数)，额外内存 O(1) 条聚合），不重新对齐/折叠候选记录，因此在 `bench --items 240 --batches 8` 压测规模下，恢复操作的尾延迟与峰值内存显著低于（上限不超过）一次同等规模的有效批次干净重跑。
- `retract` 回执额外携带 `rebuilt_weights` 与 `rebuilt_campaign_step`；新插入的 active 轮次行保存同样的值，`pipeline.retract_batch` 会据此重置编排层 stepper 与围栏。
- 并发的撤回与回滚由进程内操作锁与 SQLite `BEGIN IMMEDIATE` 写锁双重串行化；无论交织顺序如何，收敛后的 active 状态只包含未被墓碑化的有效批次：废批不可能重回精排，同一目标版本内已确认的有效批全部按重放恢复。

## 4. HTTP API 契约

| 方法与路径 | 请求体关键字段 | 响应状态与语义 |
| --- | --- | --- |
| `GET /healthz` | 无 | `200` 返回服务状态、`active_epoch`、`fence_epoch` |
| `GET /routes` | 无 | `200` 返回全部已注册路由列表 |
| `POST /api/v1/refrac/commit` | `batch_key`, `window_cutoff_ts`, `records`, 可选 `micro_batch_size`, `expected_epoch` | `200` 返回提交回执、过滤统计、围栏汇总与 Top 配方；`400` 参数错误；`404` 未知批次（撤回接口）；`409` 乐观锁冲突、幂等摘要冲突，或 `batch_key` 已撤回（响应含 `error_code="retracted_batch_key"`，必须改用新批号） |
| `GET /api/v1/refrac/epochs` | 查询参数 `?limit=25` | `200` 返回轮次历史与 `spall_holds` 记录 |
| `POST /api/v1/refrac/retract` | `batch_key`, 可选 `reason` | `200` 返回撤回回执（含 `rebuilt_weights`、`rebuilt_campaign_step` 与精确残差）和重建后的最新有效轮次；重复撤回返回 `already_retracted=true`；`404` 未知批次 |
| `POST /api/v1/refrac/rollback` | `target_epoch`, 可选 `reason` | `200` 返回回滚回执与全新围栏轮次；围栏状态由目标边界内未撤回提交规范重放得到，已撤回废批不会随目标轮次快照复活；`404` 目标轮次不存在 |

## 5. CLI 命令契约

- `python3 -m castable_brick_rank.cli demo [--sample <path>]`：输出端到端对齐与一致性 JSON。
- `python3 -m castable_brick_rank.cli bench [--items N] [--batches B]`：输出吞吐量（`throughput_items_per_sec`）、`p95_ms` 与 `peak_memory_kb`。
- `python3 -m castable_brick_rank.cli fault-replay [--items N]`：输出六路一致性、去重、过期拦截、零残差撤回、回滚隔离与线性内存验证 JSON。
- `python3 -m castable_brick_rank.cli serve [--host 0.0.0.0] [--port 8080] [--db <sqlite_path>]`：启动常驻 HTTP 服务。

## 6. 二期契约扩展预留

1. **批量查询与分页过滤**：在 `GET /api/v1/refrac/epochs` 上支持按 `status` 与时间范围过滤游标。
2. **自定义特征权重先验**：在 `POST /api/v1/refrac/commit` 支持按炉役传入行业先验约束区间。
