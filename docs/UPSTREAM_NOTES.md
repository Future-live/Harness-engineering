# LangGraph 官方实现核对记录

本 Demo 在实现前从 [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph)
拉取了 `main` 分支源码归档，并通过 GitHub 官方 API 记录了精确版本：

- 提交：`49ae27c2ae983cfb92091b0dea9f7bc37a716479`
- 提交时间：`2026-07-15T07:55:09Z`
- 本地源码归档 SHA-256：`319fc8db32270fb0604070f2795ea7e69c59c3fcfcf13086cb8c90857b874ded`
- 该提交中的 Python 包版本：`langgraph==1.2.9`

核对过的关键上游实现：

1. `libs/langgraph/langgraph/graph/state.py`
   - `StateGraph` 的独立 `state_schema`、`context_schema`、`input_schema` 和
     `output_schema`。
   - `add_node` 的节点级 `RetryPolicy` 与异步 `timeout`。
   - `compile(checkpointer=...)` 对 `thread_id`、回放和暂停恢复的语义。
   - v2 输出只有 Pydantic/dataclass schema 会通过 `_output_mapper` 被运行时构造；
     `TypedDict` 主要描述通道和 JSON Schema，不能替代业务不变量校验。
2. `libs/langgraph/langgraph/types.py`
   - `Send` 的 map-reduce 扇出语义。
   - `interrupt` / `Command(resume=...)`：恢复时节点从开头重跑，因此中断前不得执行
     非幂等副作用。
   - `GraphOutput` v2 将业务值与 interrupts 分开返回。
   - 数字 `timeout` 被规范化为 `TimeoutPolicy(run_timeout=...)`。
3. `libs/langgraph/langgraph/errors.py` 与 `libs/langgraph/tests/test_retry.py`
   - `NodeTimeoutError` 有意不继承内置 `TimeoutError`，默认可进入 retry。
   - 官方测试验证 timeout retry 会取消旧尝试并丢弃陈旧 executor writes。
4. `libs/langgraph/langgraph/types.py`
   - `StateSnapshot` 暴露 `next`、`tasks` 和 checkpoint 时间，但不表示当前存在活跃 worker
     或持有业务 lease；因此无 lease 的离线状态只能准确称为 `INCOMPLETE`。
5. `libs/checkpoint/README.md`
   - checkpoint、pending writes、thread 和严格反序列化的安全要求。
6. `libs/checkpoint-sqlite/langgraph/checkpoint/sqlite/aio.py`
   - `AsyncSqliteSaver` 必须以异步上下文关闭连接；SQLite 只适合本地、测试和轻量部署。
7. `libs/checkpoint-postgres/langgraph/checkpoint/postgres/aio.py`
   - PostgreSQL saver 首次使用必须运行幂等 `setup()` 迁移。
8. 官方测试：`test_retry.py`、`test_interruption.py`、`test_pregel_async.py`、
   `test_subgraph_persistence_async.py`。
9. `libs/langgraph/langgraph/graph/state.py` 与 `libs/langgraph/langgraph/types.py`
   - conditional edge 可以返回多个目标；`Send` 为每个动态任务携带独立输入，适合只重调度需要
     修订的 item。
   - 图的回环仍按 Pregel superstep 执行；下游 adjudication 在同一轮动态 worker 写入聚合后运行，
     因此共享 reducer 必须满足确定性、可结合和可重放要求。
10. `libs/langgraph/tests/test_pregel.py::test_pending_writes_resume`
   - 同一 superstep 中已成功任务的 pending write 会被恢复应用，失败任务再次执行时成功任务不会
     重跑。本项目据此增加“修订 worker 中断后从同一 iteration 恢复”的集成测试，并仍以稳定
     item ID/iteration 作为业务 ledger 身份，而不依赖 LangGraph 内部 task ID。

这些约束直接形成了本项目的设计：异步图、同步 durability、稳定 run/thread ID、
并发结果 reducer、严格 msgpack、模型异常与节点超时重试、独立人工复核节点、冻结策略摘要、
冻结 provider 身份与循环预算、定向 `Send` 修订回环、逐轮 Pydantic ledger、完成态交叉校验、
准确的 `INCOMPLETE` 状态、图外原子结果写入及 checkpoint 产物恢复。
