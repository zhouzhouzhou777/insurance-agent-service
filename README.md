# 保险智能顾问与条款检索服务

面向保险商城的 Python Agent 后端实践。用户可以按险种和预算筛选产品，追问某款产品的保障范围，或了解理赔所需材料。项目在课程示例基础上扩展了理赔指引、Redis 缓存与限流、上下文折叠、链路追踪和检索评测。

**快速入口**　[主图](app/agents/orchestrator.py) · [条款检索](app/rag/retriever.py) · [40 道样例题](data/eval_rag_dataset.json) · [评测脚本](scripts/eval_rag.py) · [离线测试](tests/test_service.py)

## 从追问到条款依据

假设用户先问「这款产品的保障范围是什么」，再追问「出险后多久要通知保险公司」。路由器参考上轮工作流和最近一条可见回复，决定是否切换到理赔指引。产品不明确时，理赔 Agent 会先询问产品信息。确定产品后，检索工具按产品 ID 限定范围，再返回命中章节的路径和正文。

```mermaid
flowchart TD
    A["FastAPI · 用户限流与会话归属校验"] --> B{"LangGraph 意图路由"}
    B -->|简单寒暄| C["固定回复"]
    B -->|咨询或理赔| D["保险顾问 / 理赔指引"]
    B -->|其他| E["闲聊 / 人工提示 / 澄清"]
    D --> F["PostgreSQL 候选产品筛选"]
    D --> G{"Redis 条款缓存"}
    G -->|未命中或不可用| H["Milvus 产品过滤 + 向量与 BM25 混合检索"]
    H --> I["gte-rerank-v2 重排"]
    I --> J["按父块 ID 去重并从 PostgreSQL 回查章节"]
    G -->|命中| K["带章节路径的条款内容"]
    J --> K
    K --> D
    D --> L["SSE 文本流"]
    C --> L
    E --> L
```

- **知识库构建**　[MinerU 解析 PDF](app/rag/pipeline.py)，模型整理 Markdown 层级。按标题分父块，子块按 500 字符、50 字符重叠切分，附加章节路径。Milvus 存子块，PostgreSQL 存父块。模型整理过的条文需要与原件核对。
- **缓存与限流**　缓存键包含产品 ID、召回数及归一化问题的摘要。有效结果默认保存 1 小时并随机延长 0 至 300 秒，空结果缓存 60 秒。每个用户在首个请求开启的 60 秒窗口内可发送 5 条消息，第 6 条在 SSE 开流前返回 HTTP 429。Redis 不可用时直接检索并放行请求。
- **上下文与记忆**　顾问和理赔 Agent 用字符数乘 0.7 估算消息 Token 数。超过 2,000 后，在模型输入副本中折叠旧工具输出，保留最近一次工具结果及调用 ID。原消息仍由 LangGraph 按 `thread_id` 写入 PostgreSQL 检查点。Langfuse 追踪默认关闭。
- **服务边界**　只演示信息检索和流程指引。未接入真实保单、方案保存、报案、理赔核定或人工坐席。演示接口依赖 `x-user-id`，部署到公网前需由可信网关验证身份并覆盖该请求头。

## 检索评测

历史实验使用 40 条由条款父块生成的口语问题，评测时已知产品 ID。每题以生成问题的父块为目标，按子块排名去重回查。Hit@1 表示目标父块排在首位的题目占比，无法据此推断最终回答正确率。

| 检索配置 | 首位命中数 | 父块 Hit@1 |
| --- | ---: | ---: |
| 向量权重为 1 | 33 / 40 | 82.5% |
| BM25 权重为 1 | 22 / 40 | 55.0% |
| 向量与 BM25 经 RRF 融合 | 30 / 40 | 75.0% |
| 混合召回 + gte-rerank-v2 | 35 / 40 | 87.5% |

在这组样本上，直接用 RRF 融合比向量基线少命中 3 题。采用混合召回加语义重排后，比向量基线多命中 2 题，历史记录的 MRR@5 为 0.931。各组的候选数量和排序方式有差异，结果只代表这次配置对比。仓库保留题集与评测代码，未附原始条款库或逐题运行日志。

## 先跑离线测试

推荐 Python 3.14 和 uv。在仓库根目录执行以下命令，无需配置密钥或启动数据库。

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
```

测试使用内存检查点和模拟的外部依赖，覆盖寒暄路由、SSE 消息、会话归属、限流、缓存命中和异常回源、上下文折叠、父块保序去重及评测指标计算。测试不会调用付费模型。

## 启动本地服务

1. 准备 PostgreSQL 数据库和有建表权限的账号。使用 Redis 7 或更高版本启用缓存和限流。
2. 执行 `cp .env.example .env`，填写数据库连接和 `DEEPSEEK_API_KEY`。只做寒暄演示时可用非空占位值。启用 Langfuse 前先确认会话与工具数据允许上报。
3. 在根目录建表并启动服务。LangGraph 会在启动时初始化检查点表。

```bash
uv run --locked python -m scripts.init_db
uv run --locked python -m app.main
```

打开 [API 文档](http://127.0.0.1:8001/docs) 或在另一个终端发送请求。

```bash
base=http://127.0.0.1:8001
curl -sS "$base/health"
thread_id=$(curl -fsS "$base/api/v1/chat-threads" -H 'x-user-id: 1' \
  -H 'Content-Type: application/json' -d '{"title":"条款咨询"}' \
  | uv run --locked python -c 'import sys,json; print(json.load(sys.stdin)["id"])')
curl -N "$base/api/v1/chat" -H 'x-user-id: 1' -H 'Content-Type: application/json' \
  -d "{\"thread_id\":\"$thread_id\",\"message\":\"你好\"}"
```

响应依次包含 `message` 文本事件和 `done` 结束事件，`data` 为 JSON。可通过 `GET /api/v1/chat-threads/{thread_id}/messages` 读取会话记录。

## 导入条款与运行评测

仅使用有权处理的测试材料。入库会将文档或文本发送至 MinerU、DeepSeek 和百炼，评测也可能产生模型费用。

1. 准备支持中文 BM25 和模型重排的 Milvus 实例，配置服务端 `ali` 重排凭据。客户端在 `.env` 中配置 Milvus 地址、`DASHSCOPE_API_KEY` 和 `MINERU_TOKEN`。
2. 将条款放到 `data/raw/kb/`，在 `products` 表登记对应文件。例如，使用自行准备的 `demo.pdf` 时可执行以下 SQL 一次。

```sql
INSERT INTO products (name, clause_name, category, insurer, min_premium)
VALUES ('示例医疗险', 'demo.pdf', 'medical', '示例机构', 100);
```

3. 在测试库中运行入库和评测。入库会替换启用产品的旧索引和父块，建议使用独立测试库及空缓存。更新后原缓存可能在 TTL 内继续命中。

```bash
uv run --locked python -m scripts.ingest_rag
uv run --locked python -m scripts.eval_rag
```

脚本从当前数据库抽取最多 40 个父块生成问题并保存至 `data/eval_rag_local.json`，后续运行复用本地题集，报告 Hit@1/3/5、MRR@5 和平均检索耗时。重新入库会生成新的父块 UUID，如脚本提示不匹配，请先备份并移走本地题集。仓库内的 `eval_rag_dataset.json` 仅供查阅，不会自动套用到新的数据库。
