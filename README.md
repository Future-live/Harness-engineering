# LangGraph Harness Demo：四模型标注 + 一模型裁决

这是一个可运行、可恢复、可审计的企业文本多标签 Harness。每条数据先由四个相互独立的标注
模型并行产生候选标签，再由第五个裁决模型综合四份结果。裁决输出仍须经过确定性 taxonomy、
投票、置信度和原文证据校验；分歧、低置信或语义不确定会进入人工复核。

当前版本：Harness `0.3.0`，checkpoint/output schema `3.0`。

## 核心流程

```mermaid
flowchart LR
    A["冻结输入、标签策略、五模型配置"] --> B["LangGraph Send: 4 × item"]
    B --> C1["Labeler 1"]
    B --> C2["Labeler 2"]
    B --> C3["Labeler 3"]
    B --> C4["Labeler 4"]
    C1 --> D["Judge 综合裁决"]
    C2 --> D
    C3 --> D
    C4 --> D
    D --> E["确定性 Ensemble Gate"]
    E -->|"ACCEPT"| F["最终标签"]
    E -->|"REVISE"| G["只修订 Judge"]
    G --> D
    E -->|"HUMAN_REVIEW"| H["持久化 interrupt"]
    H --> I["人工标签"]
    F --> J["结果 + 五模型 provenance + audit"]
    I --> J
```

四个标注器互相隔离：它们只看到原始数据和冻结 taxonomy，不读取其他标注器结果。只有 Judge
能读取四份候选。后续结构修订只重跑 Judge，不重复消费四次标注调用。

## 已实现能力

- `StateGraph` 独立 input/state/context/output schema。
- `Send` 执行 `4 × batch_size` 动态并发标注。
- 每条数据严格要求四个不同 `agent_id` 的标注记录。
- 第五个 Judge 综合四份结构化候选。
- 动态 taxonomy，不在 Python Enum 中写死企业标签。
- 确定性 gate 校验标签合法性、最小投票数、置信度、标签数量和原文 evidence。
- Judge 输出 `LABELED` 或 `REVIEW`；不能自行绕过确定性 gate。
- 结构缺陷触发有界 Judge revision；语义分歧直接人工复核。
- `NO_PROGRESS` 提前终止和 revision budget 终止。
- LangGraph 节点级 timeout、指数退避、抖动和暂时性错误 retry。
- `interrupt` + `Command(resume=...)` 人工闭环。
- SQLite/PostgreSQL checkpoint；`durability="sync"`。
- 可选官方 `EncryptedSerializer` AES-EAX checkpoint 加密。
- 冻结输入、policy、四个 Labeler、Judge、prompt version 和 loop budget 摘要。
- retry 时禁止静默更换五模型 ensemble。
- 完成态交叉验证 results、四模型记录、Judge loop、summary 和 audit。
- 私有权限、`fsync` 和原子替换输出文件。
- 字段白名单 JSON 日志和 secret 脱敏。

## 项目结构

```text
config/policy.json                 动态标签体系和裁决阈值
examples/input.jsonl               批量输入样例
examples/review.json               人工标签样例
src/harness_demo/models.py         领域、ensemble、loop、输出契约
src/harness_demo/policy.py         确定性投票和标签校验
src/harness_demo/loop.py           Judge 修订和终止控制
src/harness_demo/providers/        四标注器与 Judge 适配器
src/harness_demo/workflow.py       LangGraph 五模型编排
src/harness_demo/service.py        run/status/retry/resume 生命周期
src/harness_demo/persistence.py    SQLite/PostgreSQL/encryption
src/harness_demo/io.py             有界输入和原子产物
src/harness_demo/cli.py            CLI 入口
tests/                              领域与 durable integration 测试
```

## 安装

要求 Python 3.11–3.13。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 真实模型和开发验证
python -m pip install -e ".[openai,dev]"
cp .env.example .env
```

只运行离线 mock 和测试时：

```bash
python -m pip install -e ".[dev]"
```

## 配置五个模型

`.env` 中四个标注模型使用 JSON 数组，必须恰好四项；第五项是 Judge：

```dotenv
HARNESS_PROVIDER=openai
HARNESS_LABELER_MODEL_NAMES=["model-a","model-b","model-c","model-d"]
HARNESS_JUDGE_MODEL_NAME=model-judge
HARNESS_MODEL_API_KEY=replace-me
HARNESS_MODEL_BASE_URL=
HARNESS_STRUCTURED_OUTPUT_METHOD=json_schema
```

四项可以指向四个不同模型，也可以在本地验证时使用同一模型的四个独立调用。生产环境应由模型
网关把各名称映射到经过批准的 deployment。API key 不写入 checkpoint；模型名、endpoint 摘要、
结构化输出方式和 prompt version 会被冻结。

## 配置标签体系

[config/policy.json](config/policy.json) 定义：

- `labels`：标签名、说明和离线 mock 关键词；
- `fallback_label`：无明确主题时的兜底标签；
- `min_labeler_support`：Judge 自动选择标签所需的独立标注器票数；
- `judge_confidence_threshold`：自动标签最低置信度；
- `require_grounded_evidence`：是否要求原文证据；
- `max_labels_per_item`：单条数据最大标签数。

标签名必须为小写 `a-z/0-9/_/:/-`，且全局唯一。新运行会冻结完整策略；历史 checkpoint 不读取
当前磁盘策略文件。

## 输入

JSONL 每行一条：

```json
{"id":"item-001","text":"本季度财务预算需要结合品牌推广计划重新调整。","metadata":{"source":"crm"}}
```

也支持 JSON 数组和 `{"items": [...]}`。默认限制：

- 每批最多 100 条；
- 单条最多 10,000 字符；
- 文件最多 5 MiB；
- ID 在批次内唯一；
- metadata 必须是深度有界的 JSON，且不会发送给模型。

## 离线运行

```bash
source .venv/bin/activate
harness-demo run \
  --provider mock \
  --input examples/input.jsonl \
  --run-id labeling-demo-001
```

样例会得到：

- `item-001`：`operations`；
- `item-002`：`finance + marketing`；
- `item-003`：因明确缺少上下文进入人工复核。

待审状态返回退出码 `2`，产物位于：

```text
outputs/labeling-demo-001.outcome.json
```

查看状态：

```bash
harness-demo status --run-id labeling-demo-001
```

提交人工标签：

```bash
harness-demo resume \
  --run-id labeling-demo-001 \
  --review-file examples/review.json
```

模型或 worker 恢复后继续未完成任务：

```bash
harness-demo retry --run-id labeling-demo-001 --provider mock
```

若 checkpoint 已完成但产物发布前进程退出：

```bash
harness-demo status --run-id labeling-demo-001 --materialize
```

## 输出语义

完成输出包含：

```json
{
  "schema_version": "3.0",
  "harness_version": "0.3.0",
  "summary": {
    "total": 1,
    "auto_labeled": 1,
    "human_labeled": 0,
    "disagreement_items": 0
  },
  "loop_summary": {
    "total_labeler_calls": 4,
    "total_judge_calls": 1,
    "revised_items": 0,
    "max_iteration": 0,
    "budget_exhausted_items": 0,
    "no_progress_items": 0
  },
  "results": [
    {
      "item_id": "item-001",
      "labels": ["technology"],
      "decision_source": "judge",
      "label_support": {"technology": 4},
      "labeler_analyses": ["四份完整结构化记录"]
    }
  ]
}
```

真实输出还包括冻结 policy、五模型配置摘要、Judge iterations、原文证据、人工 provenance 和完整
audit。最终文件不重复保存整段原文，但 evidence/reason 仍可能含敏感片段；checkpoint 和人工待审
请求会保存原文，应配置访问控制和保留期。

## Judge Loop 的边界

以下机械缺陷允许修订 Judge：

- `UNKNOWN_LABEL`：使用了 taxonomy 外标签；
- `UNSUPPORTED_LABEL`：标签未达到独立标注器支持数；
- `UNVERIFIED_EVIDENCE`：证据不在原文；
- `TOO_MANY_LABELS`：超过单条标签上限。

没有任何标签达到支持阈值、Judge 主动 REVIEW、低置信和上下文不足属于语义问题，直接人工复核。
四个 Labeler 不进入业务修订循环，避免为了追求一致而污染独立投票。

## 验证

```bash
ruff check src tests
pytest
```

当前测试覆盖：

- 四个 Labeler 每条恰好调用一次，Judge 调用一次；
- 4×N fan-out 聚合和稳定 agent identity；
- taxonomy、投票、置信度和 evidence gate；
- Judge `REVISE -> ACCEPT`；
- `NO_PROGRESS` 和 budget exhaustion；
- Judge 中断恢复时不重跑四个 Labeler；
- 技术 retry 与 Judge 业务 revision 分离；
- 人工 interrupt 跨进程恢复；
- ensemble/policy/input/loop checkpoint 防不一致修改；
- ensemble 被替换时拒绝 retry；
- 可选 checkpoint 加密、原子输出和安全日志。

## PostgreSQL 与生产边界

```bash
python -m pip install -e ".[openai,postgres,encryption]"
export HARNESS_DATABASE_URL='postgresql://user:password@db:5432/harness'
export HARNESS_CHECKPOINT_AES_KEY='exactly-32-utf8-byte-secret-key!'
```

PostgreSQL saver 负责 durable state，但不提供业务队列 lease。多副本生产系统仍需：

- API/队列、鉴权、租户隔离和限流；
- 分布式 lease/fencing，禁止两个 worker 同时恢复同一 run；
- 事务性 outbox 或幂等下游标签写入；
- 模型网关、调用幂等键、熔断、token/成本预算；
- 人工审核 UI、任务 claim、部分提交、SLA 和 RBAC；
- 指标、trace、告警、SLO 和质量 dashboard；
- KMS、密钥轮换、保留/删除和数据驻留；
- 独立金标集、单模型与 ensemble 增益评估、分标签 precision/recall。

schema `3.0` 与旧文本审核 schema `2.0` 不兼容。本项目 fail-closed，不会把审核 checkpoint 静默
恢复为标签任务；正式升级需完成旧运行或编写独立迁移工具。

## LangGraph 官方源码核对

本项目基于固定的官方 LangGraph 源码快照实现。提交、版本和关键语义见
[docs/UPSTREAM_NOTES.md](docs/UPSTREAM_NOTES.md)。
