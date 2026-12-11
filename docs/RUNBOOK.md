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

### 2.2 `409 Conflict`（乐观轮次冲突或幂等摘要不匹配）
- 现象：调用 `POST /api/v1/refrac/commit` 返回 HTTP `409`。
- 处置：
  - 若为 `optimistic epoch conflict`：先调用 `GET /healthz` 读取最新 `active_epoch`，重新基于当前权重折叠分片后再提交。
  - 若为 `idempotency conflict`：说明同一 `batch_key` 携带了不同候选载荷，必须为变更后的批次分配全新 `batch_key`。

### 2.3 晚到错误分片撤回与轮次回滚
- 单批次局部纠偏：调用 `POST /api/v1/refrac/retract` 传入目标 `batch_key`，账本将以精确 `10^11` 整数减去该批次贡献并推进轮次。
- 多批次整体恢复：调用 `POST /api/v1/refrac/rollback` 传入稳定 `target_epoch`，系统自动分配全新围栏轮次并阻断所有旧轮次工作线程继续写入。
