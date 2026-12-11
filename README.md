> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# castable-brick-rank

耐火浇注料与窑衬砖材候选配方检索微批梯度累积与数值对齐引擎（纯 Python 3.11 标准库实现，零第三方依赖）。

面向钢包渣线、冲击区、电炉炉底、风口环与出钢口等耐火内衬选材检索场景，对高铝-镁铝比、热震循环次数、炉渣碱度匹配度与常温耐压强度四维材料特征实施因果窗口截断、停产/填充零贡献隔离、偏移锚点中心化标准化、10^11 定点整数跨分区规约与抗剥落异常分片隔离，确保单条、微批、全批、乱序、多分区与含填充执行路径的排序得分与权重更新保持严格数值一致。

## 本地运行与探测

无需安装任何第三方依赖，在项目根目录直接执行本机 Python 3.11 测试与 CLI 探测：

```bash
# 运行标准库全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 兼容 pytest 运行
pytest -q

# 运行钢包浇注料样本端到端诊断（输出结构化 JSON）
PYTHONPATH=src python3 -m castable_brick_rank.cli demo

# 运行微批吞吐、P95 延迟与峰值内存基准
PYTHONPATH=src python3 -m castable_brick_rank.cli bench --items 240 --batches 8

# 运行六路执行调度一致性与故障回放探测
PYTHONPATH=src python3 -m castable_brick_rank.cli fault-replay --items 24

# 本地启动标准库 HTTP JSON 服务（默认 8080 端口）
PYTHONPATH=src python3 -m castable_brick_rank.cli serve --host 127.0.0.1 --port 8080
```

## 系统架构与子包职责

源码位于 `src/castable_brick_rank/`，由七个物理独立、严格单向无环（DAG）的领域子包与统一编排层组成：

- `lining_req_batch`：耐火浇注料与窑衬砖候选配方切片、炉役因果时间窗口截断、停产牌号/填充哨兵零贡献掩码隔离以及炉衬分区规范排序。
- `alumina_feat_align`：四维耐火材料指标（铝镁比、热震循环、渣碱度、常温耐压强度）的偏移锚点中心化标准化、零方差与空分区安全防护，以及极端热震分值的对数域安全归一化权重。
- `furnace_shard_fold`：基于 `10^11` 固定缩放因子的精确整数规范规约器，实现跨炉衬分片的无序/微批/填充 bit-exact 合并与无漂移晚到分片撤回。
- `spall_drift_fence`：抗剥落异常分片的稳健中位数-偏差检测、平滑衰减与隔离仲裁，提供极端对数几率安全归一化与过期轮次拦截。
- `formula_rank_step`：微批配方排序梯度定点累积、L2 范数上限裁剪、炉役衰减学习率调度与轮次围栏隔离。
- `refrac_ckpt_log`：基于 SQLite WAL 模式的检查点账本（`refrac_epochs`、`lining_commits`、`spall_holds`），通过 `BEGIN IMMEDIATE` 乐观并发锁、幂等批次去重、撤回墓碑与基于有效批次账本重放的权重/步数规范重建、精确整数撤回与带新围栏轮次的回滚隔离下游过期累积器；已撤回批号永久拒绝重传。
- `recipe_reconciler`：六种调度路径（单条、微批、全批、乱序、多分片、填充掩码）严格一致性探针、故障注入回放以及基于 `tracemalloc` 的线性内存基线探测。

## HTTP JSON 接口

服务通过 `http.server.ThreadingHTTPServer` 暴露轻量级 JSON API：

- `GET /healthz`：服务存活与当前有效轮次状态检查。
- `GET /routes`：返回全部已注册接口清单。
- `POST /api/v1/refrac/commit`：提交耐火配方候选批次，完成因果过滤、特征对齐、异常分片拦截、微批排序更新与 WAL 持久化。
- `GET /api/v1/refrac/epochs`：查询检查点轮次历史及抗剥落异常分片隔离记录。
- `POST /api/v1/refrac/retract`：按 `batch_key` 执行晚到或失真分片的精确 `10^11` 整数撤回，标记永久墓碑并按有效批次重放重建精排权重与炉役步数，推进轮次。
- `POST /api/v1/refrac/rollback`：回滚至目标检查点轮次并分配全新单调围栏轮次，按目标边界内未撤回批次重放恢复，阻断陈旧工作节点写入且不复活已撤回废批。
- 已撤回的 `batch_key` 再次 `POST /api/v1/refrac/commit` 将明确返回 `409`（`error_code="retracted_batch_key"`），须使用新批号重传。

详细数据结构与接口契约见 `docs/SPEC.md`，架构权衡见 `docs/DESIGN.md`，运维排障流程见 `docs/RUNBOOK.md`。

## 后续阶段演进预留

当前版本聚焦于四维耐火配方微批对齐与单机 WAL 账本一致性，以下扩展方向预留给第二阶段：

1. **多目标约束排序**：在现有抗剥落相关性目标基础上，扩展单吨耐火材料成本与烘炉升温能耗的帕累托多目标约束打分器。
2. **分炉型非线性交叉特征**：在 `alumina_feat_align` 标准化输出后接入转炉/电炉/钢包分炉型二阶交互项与可配置特征投影表。
3. **检查点压缩与冷归档**：为 `refrac_ckpt_log` 增加长周期炉役历史检查点快照合并与只读归档导出能力。

## 容器化部署（可选）

如需在容器环境中运行 HTTP 服务（默认映射宿主机 `18439` 端口至容器 `8080` 端口）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18439/healthz
docker compose down
```
