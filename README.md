# LangGraph Harness Demo：文本内容审核与分类

这是一个边界清晰、可运行、可恢复、可审计的 Harness + bounded Loop 工程。它不是“把 LLM
调用包在一个脚本里”的示例，而是把概率性模型输出放进确定性的执行外壳：LangGraph 负责编排
和持久化，策略层决定自动通过/拒绝条件，确定性 evaluator 只对可机械修正的缺陷发起有限修订，
语义不确定、无进展或预算耗尽的结果进入人工复核。

最终判定只有三种：`PASS`、`FAIL`、`REVIEW`。

定位说明：当前实现是可上线演进的单智能体 Harness/Loop 核心与单进程 CLI，不是多智能体系统，
也不是已经完成所有平台能力的多租户生产系统。LangGraph 工作流、循环终止、状态恢复和安全边界
是实装并经过测试的；分布式运行控制、服务接入和模型效果验收仍需由部署平台补齐，详见
“生产化边界”。

## 已实现的工程能力

- 独立的输入、状态、运行时上下文和 Pydantic 输出 schema；完成态会校验汇总、结果和审计不变量。
- 使用 `Send` 对批次文本并发分析；以 item ID 为 reducer key，结果可去重、可重放。
- 模型必须返回 Pydantic 结构化结果；提示词将待审文本明确标记为不可信数据。
- LangGraph 节点级指数退避、抖动、可配置重试次数和异步硬超时；网络异常、HTTP
  408/409/429/5xx、provider retry header 与 `NodeTimeoutError` 使用统一重试语义。
- 模型建议后还有确定性 policy gate：低置信 PASS/FAIL 不会被直接接受。
- FAIL 证据必须能在原文中精确定位；模型臆造的 evidence 只能进入 REVIEW。
- 确定性 evaluator 输出 `ACCEPT`、`REVISE` 或 `HUMAN_REVIEW`，不会让模型自己决定是否继续。
- 修订只接受封闭枚举缺陷码，映射为代码内固定指令；checkpoint 自由文本不能变成系统指令。
- 循环预算随运行冻结并计算摘要；默认最多修订 1 轮、硬上限 3 轮，完全相同的输出会提前终止。
- 每个 item 的每轮输出、provider、评估动作、缺陷码、时间和终止原因组成可验证 ledger。
- 批次内只重新调度需要修订的 item；已经接受或等待人工的 item 不会被重复调用。
- provider 快照冻结 adapter、model、endpoint 摘要、结构化输出方式和 prompt 版本；换模型恢复会被拒绝。
- `interrupt` + `Command(resume=...)` 人工闭环，SQLite 持久化后可跨进程恢复。
- `durability="sync"`，运行 ID 同时是稳定的 LangGraph `thread_id`。
- 新运行拒绝复用已有运行 ID；失败任务可以显式 `retry`，完成任务不能误重跑。
- 每次读取 checkpoint 都重新验证 schema、run ID、输入、策略、provider 和循环配置摘要。
- checkpoint 启用严格 msgpack；应用日志使用字段白名单和密钥脱敏，且不接管第三方 root logger。
- 可选使用官方 `EncryptedSerializer` 对 checkpoint payload 做 AES-EAX 认证加密。
- 最终结果、待审单和失败报告原子覆盖同一个权限 `0600` 的运行产物，避免残留过期状态。
- SQLite 开发后端和 PostgreSQL 生产候选后端使用同一接口。
- 单元、策略、I/O、重试、fan-out、持久化中断和跨进程恢复测试。

## 流程

```mermaid
flowchart LR
    A["校验批次与冻结策略快照"] --> B["Send 并发模型分析"]
    B --> C["确定性 policy gate"]
    C --> D["确定性 loop evaluator"]
    D -->|"ACCEPT"| E["PASS / FAIL"]
    D -->|"REVISE 且有预算"| F["仅重跑缺陷 item"]
    F --> C
    D -->|"语义不确定 / 无进展 / 预算耗尽"| G["持久化 interrupt"]
    G --> H["人工复核"]
    H -->|"Command resume"| I["结果 + loop ledger + audit"]
    E --> I
```

运行边界如下：

| 层 | 位置 | 职责 |
|---|---|---|
| 领域契约 | `models.py`、`policy.py`、`loop.py` | 输入、模型分析、确定性判定、循环动作和终止条件 |
| 模型适配 | `providers/` | OpenAI 兼容模型与离线 mock；图只依赖 Protocol |
| 编排 | `workflow.py` | fan-out、重试、超时、checkpoint、interrupt/resume |
| 运行与存储 | `service.py`、`persistence.py`、`io.py` | 生命周期、幂等检查、后端选择、原子产物 |
| 入口 | `cli.py` | `run`、`status`、`resume`、`retry` |

## 环境要求与安装

项目要求 Python 3.11–3.13。官方当前 LangGraph 源码要求至少 Python 3.10；本项目选择
3.11 作为异步运行基线。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 真实模型 + 开发测试
python -m pip install -e ".[openai,dev]"
cp .env.example .env
```

仅运行离线 smoke test 时可只安装 `.[dev]`。离线 `mock` 是确定性关键词适配器，不是 LLM，
不能用于评价真实审核效果。

## 配置真实模型

编辑 `.env`：

```dotenv
HARNESS_PROVIDER=openai
HARNESS_MODEL_NAME=gpt-4.1-mini
HARNESS_MODEL_API_KEY=replace-me
HARNESS_MODEL_BASE_URL=
HARNESS_STRUCTURED_OUTPUT_METHOD=json_schema
```

`HARNESS_MODEL_BASE_URL` 可指向兼容 OpenAI Chat Completions 的企业网关。若网关不支持
原生 JSON Schema，可将 `HARNESS_STRUCTURED_OUTPUT_METHOD` 改为 `function_calling`；网关必须
正确支持对应结构化输出能力。模型 SDK 自带重试被关闭，统一由 LangGraph 节点记录重试语义。

循环预算由 `HARNESS_MAX_REVISION_ROUNDS` 设置，取值 `0..3`，默认 `1`。`0` 表示禁止模型
修订，但仍保留 evaluator、ledger 和人工分流。预算与审核策略一样在新运行开始时冻结；修改环境
变量不会改变已经存在的 checkpoint。

新运行还会冻结非秘密 provider 快照：adapter、模型名、endpoint 的 SHA-256 摘要、结构化输出
方式和 prompt 版本。`retry` 使用不同模型或网关会 fail-closed，避免同一 run 静默漂移；API key
本身不进入 checkpoint，因此凭据轮换不改变业务执行身份。若业务需要显式 fallback model，应把
路由和准入条件建模为新的受审计状态，而不是绕过该检查。

审核标准在 [config/policy.json](config/policy.json)。每个运行会把完整策略快照、
`policy_version` 和 `policy_digest` 写入 checkpoint；查询、重试和人工恢复不依赖当前策略
文件，因此历史运行不会悄悄改用新策略。`category_rules` 必须与 `prohibited_categories` 精确
对应，避免模型提示词与确定性 policy gate 对“禁止类别”的理解分叉。
wheel 会把这同一份文件映射为只读默认资源；生产运行仍建议通过 `HARNESS_POLICY_PATH` 或
`run --policy` 指向受版本控制的外部策略文件。

## 输入数据

推荐 JSONL，每行一条：

```json
{"id":"item-001","text":"需要审核的文本","metadata":{"source":"crm"}}
```

也支持 JSON 数组，或 `{"items": [...]}`。约束：

- `id` 在批次内唯一，只能包含字母、数字、`.`、`_`、`:`、`-`，最长 128 字符；
- 空文本和 NUL 字符会被拒绝；
- 默认每批最多 100 条、每条最多 10,000 字符、输入文件最多 5 MiB；
- `metadata` 必须是有界深度的 JSON 数据；它不会发送给模型，也不会出现在最终结果。

可在 [.env.example](.env.example) 中调整上限。样例见
[examples/input.jsonl](examples/input.jsonl)。

## 启动与人工复核

先用离线适配器验证完整流程：

```bash
source .venv/bin/activate
harness-demo run \
  --provider mock \
  --input examples/input.jsonl \
  --run-id demo-001
```

样例中的第三条会进入人工复核。命令返回退出码 `2`，这表示“等待人工输入”，不是程序故障；
待审内容写入 `outputs/demo-001.outcome.json`。查看持久化状态：

```bash
harness-demo status --run-id demo-001
```

若进程在节点执行中退出，`status` 返回 `INCOMPLETE`、`pending_nodes` 和
`checkpoint_created_at`。没有分布式 worker lease 时，系统不会把“存在待执行节点”误报成
`RUNNING`；恢复使用 `retry`。

若进程在 LangGraph 已完成同步 checkpoint、但结果文件原子发布前退出，可从 checkpoint
重新生成产物：

```bash
harness-demo status --run-id demo-001 --materialize
```

提交人工意见：

```bash
harness-demo resume \
  --run-id demo-001 \
  --review-file examples/review.json
```

人工文件必须且只能覆盖待复核 ID。判定仍可为 `PASS`、`FAIL` 或 `REVIEW`，并要求填写
reviewer 和 comment。完成后同一个 `outputs/demo-001.outcome.json` 会被原子替换为最终结果。

使用真实模型时去掉 `--provider mock`：

```bash
harness-demo run --input examples/input.jsonl --run-id prod-eval-001
```

如果模型节点在 LangGraph 自动重试耗尽后失败，运行产物会记录 `FAILED`。上游恢复后显式继续
失败或被进程中断的未完成 checkpoint，不会重新创建运行：

```bash
harness-demo retry --run-id prod-eval-001
```

## Loop 的严格边界

`REVISE` 不是“模型觉得不满意就再试一次”。当前只有三类可机械验证的问题允许进入循环：

- FAIL 的 evidence 无法在原文精确定位；
- decision 与禁止/安全类别互相冲突；
- 高置信 FAIL 没有任何禁止类别。

低置信、模型明确选择 REVIEW、上下文不足等语义问题直接进入人工复核。修订后与上一轮完全相同
会以 `NO_PROGRESS` 终止；达到冻结预算仍不满足 gate 会以 `budget_exhausted=true` 终止。网络错误
使用 LangGraph 节点 retry，它与业务修订循环是两个不同机制：前者不产生新的业务 iteration，
后者会留下完整的 iteration ledger。

## 输出格式

完成产物的新增核心字段如下。`loop_trace` 对每个 item 保存完整的首轮与修订轮次：

```json
{
  "schema_version": "2.0",
  "harness_version": "0.2.0",
  "provider_config": {
    "name": "openai-compatible:configured-model",
    "adapter": "langchain-openai",
    "model": "configured-model",
    "endpoint_digest": "...sha256...",
    "structured_output_method": "json_schema",
    "prompt_version": "text-moderation-v2"
  },
  "provider_config_digest": "...sha256...",
  "loop_config": {"max_revision_rounds": 1},
  "loop_config_digest": "...sha256...",
  "loop_summary": {
    "total_model_calls": 2,
    "revised_items": 1,
    "max_iteration": 1,
    "budget_exhausted_items": 0,
    "no_progress_items": 0
  },
  "loop_trace": [
    {
      "item_id": "item-001",
      "iterations": [
        {
          "iteration": 0,
          "provider": "openai-compatible:configured-model",
          "analysis": {"decision": "FAIL", "evidence": ["unverified text"]},
          "evaluation": {
            "action": "REVISE",
            "codes": ["UNVERIFIED_EVIDENCE"],
            "budget_exhausted": false
          }
        },
        {
          "iteration": 1,
          "provider": "openai-compatible:configured-model",
          "analysis": {"decision": "FAIL", "evidence": ["原文证据"]},
          "evaluation": {"action": "ACCEPT", "codes": [], "budget_exhausted": false}
        }
      ]
    }
  ]
}
```

这是核心字段摘录，不是可反序列化的完整完成态。真实输出还包含 `input_digest`、冻结策略、
`results`、`summary` 和 `audit_trail`；它们必须与逐轮 ledger 交叉一致，否则完成态校验会拒绝
物化。`schema_version=2.0` 改变了 checkpoint 结构；本 Demo 选择 fail-closed，不会把 1.0
checkpoint 静默升级为 2.0。正式发布前应提供独立、可回滚的迁移工具，或完成旧运行后再升级。

最终产物默认不重复保存整段输入文本，但 `reason` 和 `evidence` 仍可能包含敏感片段。待审产物
必须包含原文供审核员判断，因此 checkpoint 存储和输出目录都应按敏感数据管理、设置保留期并
限制访问。

## 验证

```bash
pytest
ruff check .
```

测试不访问外网、不调用真实模型。覆盖的关键路径包括：

- policy gate 的 PASS/FAIL/REVIEW 边界；
- 批次 fan-out 聚合和稳定输出顺序；
- 可修正缺陷按 item 定向重跑并形成 `REVISE -> ACCEPT` ledger；
- 相同修订以 `NO_PROGRESS` 提前终止，持续缺陷按冻结预算终止；
- 修订 worker 被取消后从同一 checkpoint iteration 恢复，不重复首轮模型调用；
- provider 快照被篡改或换模型重试会被拒绝，同配置恢复可以继续；
- LangGraph 原生 transient retry；
- LangGraph `NodeTimeoutError` 取消旧尝试、丢弃陈旧写入并重试；
- SQLite 连接关闭后重新打开，仍能读取 interrupt 并用 `Command` 恢复；
- 当前 policy 文件缺失时，仍能用 checkpoint 中的冻结策略恢复历史运行；
- checkpoint 输入/策略/provider/循环配置与冻结摘要不一致、结果或 loop 汇总伪造会被拒绝；
- worker 被取消后报告 `INCOMPLETE` 而非伪造 `RUNNING`；
- HTTP retry 分类、日志脱敏、策略配置分叉、运行 ID 冲突、输入大小和原子文件权限。

## PostgreSQL 与生产化边界

SQLite 开启 WAL、FULL synchronous 和 busy timeout，适合这个单进程 Demo、开发和测试。
多进程/多副本必须换 PostgreSQL：

```bash
python -m pip install -e ".[openai,postgres]"
export HARNESS_DATABASE_URL='postgresql://user:password@db:5432/harness'
harness-demo run --input examples/input.jsonl --run-id batch-20260718-001
```

checkpoint 含原始待审文本。若底层数据库没有透明加密，应安装并配置应用层加密：

```bash
python -m pip install -e ".[encryption]"
export HARNESS_CHECKPOINT_AES_KEY='exactly-32-utf8-byte-secret-key!'
```

密钥必须恰好为 16、24 或 32 个 UTF-8 字节，并来自 Secret Manager/KMS。更换密钥前需要迁移
现有 checkpoint；直接替换会使历史运行无法恢复。SHA-256 摘要用于关联冻结快照和发现非一致
修改，不是秘密 MAC；若威胁模型包含数据库写入者，必须启用 AES-EAX 认证加密或依赖受控数据库
的等价完整性保护。

适配器会执行官方要求的幂等 checkpoint migration。当前仍保留的简化边界如下：

| 边界 | 当前实现 | 正式多副本系统需要 |
|---|---|---|
| 运行入口 | 单进程 CLI | API/队列、鉴权、租户隔离和请求限流 |
| 并发所有权 | 运行 ID 防止重复创建 | 分布式 lease/队列可见性超时；禁止两个 worker 同时 `retry` 同一 run |
| PostgreSQL | 每个 CLI 操作建立短连接 | 应用生命周期连接池、独立 migration job、容量与备份策略 |
| 结果发布 | checkpoint 后原子覆盖单一 outcome JSON；可 `status --materialize` 恢复 | 事务性 outbox 或幂等下游 sink |
| 可观测性 | 结构化安全日志和 checkpoint 审计 | 指标、告警、trace、SLO 与 LangSmith/OpenTelemetry |
| 数据治理 | 文件权限、严格反序列化、可选 AES | KMS、密钥轮换迁移、保留/删除、审计访问和数据驻留 |
| 模型质量 | 结构化输出、确定性 gate、冻结 provider/prompt 身份 | 金标集、分类别 precision/recall、漂移和对抗样本回归 |
| Loop 治理 | 固定缺陷码、硬预算、无进展终止、逐轮 ledger | 按任务校准修订收益/成本、人工推翻率和预算告警 |
| 状态演进 | 冻结版本/摘要，每次恢复做 provenance 校验，完成输出做运行时不变量校验 | 发布前定义兼容窗口、checkpoint 升级/回滚工具与演练 |

其中最关键的限制是分布式运行所有权：LangGraph checkpointer 负责耐久状态，不替代业务队列的
租约或跨 worker 互斥。在接入分布式 lease 之前，不应让多个进程同时恢复同一 `run_id`。

模型效果上线前还必须用独立金标集测量每类别 precision/recall、`REVIEW` 比例、人工推翻率和
不同语言/攻击样本的稳定性。代码可运行不等于审核标准已通过业务验收。

## 替换成其他企业任务

图只通过 `AnalysisProvider` Protocol 依赖模型，checkpoint state 只保存 JSON 数据。替换任务时：

1. 新建领域输入、结构化模型输出和人工意见 schema；
2. 实现新的 provider adapter 与确定性 policy/evaluator；
3. 复用 service/persistence/I/O 生命周期，替换 `workflow.py` 的任务节点；
4. 为新任务增加金标测试和人工中断恢复测试。

不要把数据库连接、模型客户端或不可序列化对象放进 graph state；它们应放在 LangGraph
`context_schema` 中。任何外部写入都应放到 interrupt 之后，或设计幂等键和事务性 outbox。

## LangGraph 官方源码核对

本项目实现前已拉取官方仓库并核对精确提交、版本和关键源文件。记录见
[docs/UPSTREAM_NOTES.md](docs/UPSTREAM_NOTES.md)。设计遵循官方当前的
[durable execution](https://docs.langchain.com/oss/python/langgraph/durable-execution)、
[interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) 与
[persistence](https://docs.langchain.com/oss/python/langgraph/persistence) 语义。
