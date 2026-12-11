# 耐火配方排序对齐服务运行与故障处置手册

## 1. 日常巡检命令

在部署或变更炉衬配方排序参数前，执行以下命令完成本地一致性与内存基线核验：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m castable_brick_rank.cli demo
PYTHONPATH=src python3 -m castable_brick_rank.cli fault-replay --items 32
PYTHONPATH=src python3 -m castable_brick_rank.cli bench --items 240 --batches 8
```

预期判据：
- `demo` 输出中 `parity_all_exact == true` 且 `max_fixed_grad_diff == 0`。
- `fault-replay` 输出中 `fault_replay.all_passed == true` 且 `memory_probe.linear_bound_ok == true`。
- `bench` 输出中 `throughput_items_per_sec > 0` 且 `peak_memory_kb` 处于线性区间。

## 2. 常见告警与处置步骤

### 2.1 `spall_holds` 出现异常剥落分片隔离
- 现象：`GET /api/v1/refrac/epochs` 返回的 `spall_holds` 包含 `spall_outlier_quarantined` 记录。
- 处置：核查对应 `shard_id` 与 `zone_id` 的窑衬热震传感器读数或化验室试样录入；确认原始数据修正后，使用新 `batch_key` 重新提交。

### 2.2 `409 Conflict`（乐观轮次冲突、幂等摘要不匹配或批号已撤回）
- 现象：调用 `POST /api/v1/refrac/commit` 返回 HTTP `409`。
- 处置：
  - 若为 `optimistic epoch conflict`：先调用 `GET /healthz` 读取最新 `active_epoch`，重新基于当前权重折叠分片后再提交。
  - 若为 `idempotency conflict`：说明同一 `batch_key` 携带了不同候选载荷，必须为变更后的批次分配全新 `batch_key`。
  - 若响应含 `"error_code": "retracted_batch_key"`：该批号的批次已被撤回并构成永久墓碑，即使载荷与原批次完全相同也不会再返回旧回执；请核查并修正数据后使用**全新 `batch_key`** 重传，切勿复用原批号。

### 2.3 晚到错误分片撤回与轮次回滚
- 单批次局部纠偏：调用 `POST /api/v1/refrac/retract` 传入目标 `batch_key`，账本将该批次标记为永久撤回，并基于其余有效批次的 `10^11` 账本按原顺序重放梯度步进，新轮次的 `weights` 与 `campaign_step` 与“只用有效批次重跑”严格一致（与提交时的 `micro_batch_size` 无关）；响应 `retraction.rebuilt_weights` / `retraction.rebuilt_campaign_step` 与 `active_epoch` 可直接核对。重复撤回同一批号返回 `already_retracted=true` 且不改变状态。
- 多批次整体恢复：调用 `POST /api/v1/refrac/rollback` 传入稳定 `target_epoch`，系统标记后续轮次为 `rolled_back`、截断后续提交并分配全新围栏轮次；围栏轮次的权重/步数由目标边界内未撤回的有效批重放得到——即使目标轮次本身包含已撤回的失真批，废批也不会复活，同一版本内已确认的有效批则全部恢复。
- 并发安全：撤回与回滚可并发调用（HTTP 多线程或多进程共用同一 SQLite 文件）；事务均在 `BEGIN IMMEDIATE` 内完成读-改-重建-写，进程内另有操作锁串行化同一连接。压测规模（`bench --items 240 --batches 8`）下撤回重建约 1 ms、峰值内存约 15 KB，远低于一次同等规模干净重跑（约 44 ms、约 190 KB）。
- 验证恢复一致性：运行 `PYTHONPATH=src python3 -m castable_brick_rank.cli fault-replay --items 32`，输出中 `fault_replay.retraction_rebuild_matches_clean_rerun == true`、`fault_replay.retracted_key_recommit_rejected == true` 且 `all_passed == true`；回归用例见 `tests/test_retraction_recovery.py`。
