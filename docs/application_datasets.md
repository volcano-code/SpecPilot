# 真实应用验收的数据准备

下载来源初次核对日期：2026-12-08。Dev15 接入状态更新：2026-12-11。

云端服务、发布和恢复流程可以继续使用现有受控负载开发。下面的数据用于后续
RTX 5090 D 的真实模型与应用验收；下载完成不是当前云端开发的前置条件。
首批原始文件合计约 **525 MB**，在
`/data/SpecPilot_Development/datasets/` 预留 **2 GB** 作为下载和小规模衍生负载预算即可。
这里不包含模型权重、训练语料、完整 Wikipedia 或代码执行镜像。

机器可读的[来源目录](../configs/application_dataset_sources.json)记录来源、固定版本、
许可标签、校验值的出处及缺口。**它是参考目录，不是现有 CLI 的可执行配置。**
Dev15 已实现 HumanEval+ 和 HotpotQA 的独立 `application dataset prepare` 接入，
使用[私有 recipe 示例](../examples/application_dataset_humaneval.json)同时固定来源、
tokenizer、分组、采样和请求预算；使用方式见[完整准备协议](APPLICATION_DATASET_PREPARATION.md)。
原始 `test.jsonl` 或 `data.json` 仍不能直接作为旧 `application prepare --tasks` 输入。

本轮已下载并校验真实 HumanEval+：**11,452,868 bytes / 164 条**，SHA256 与下方固定值
一致；冻结 Qwen tokenizer 的三个本地资产已单独校验并完成实际聊天模板计量。
官方 HotpotQA 端点返回 HTTP 503，本轮没有获得其全量验收结果；Hotpot 格式与分组验证
使用独立构造的小样本，明确标识为 fixture。没有下载模型权重或执行模型。

## 先下载什么

| 优先级 | 文件 | 本次选定下载量 | 后续用途 |
| --- | --- | ---: | --- |
| P0 | [EvalPlus HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus) 的 `test.jsonl` | 11.5 MB，164 条 | 代码请求、响应负载与独立正确性评估的基础样本 |
| P0 | [HotpotQA](https://hotpotqa.github.io/) 的 `hotpot_dev_distractor_v1.json` | 44 MB | 带候选文档的问答和证据引用验证 |
| P1，可提前下载 | [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2) 的 `data.json` | 465 MB，503 条 | 在模型和上下文预算确定后，准备长输入分桶负载与多选题质量评估 |
| P0，可选；已有则复用 | [GSM8K](https://github.com/openai/grade-school-math) 的固定 `train.jsonl` | 4,166,206 bytes，7,473 条 | 保留原有数学提示负载和历史回归 |

前三项的 MB 数来自官方页面的四舍五入显示，不能用它们做精确字节数断言。
GSM8K 的精确大小来自本项目[既有下载记录](dataset_preparation.md)。
仅两项新 P0 文件约 55.5 MB；加上可选 GSM8K 约 59.7 MB。525 MB 是包含 P1 的规划值。

### Coding：HumanEval+ 是小型成熟基线

这里选的是 EvalPlus 官方 `evalplus/humanevalplus` 的 JSONL 文件，避免同时下载
同一数据的 Parquet 副本。它适合先把代码类请求接入服务验收；它是成熟基线，
**不代表最新代码基准或真实代码仓库开发的全部能力**。

构造请求时只使用 `prompt`；固定 HF 文件中的 `canonical_solution`、`entry_point` 和
`test` 全部留在单独的私有标签文件。此 HF 发布格式恰有五列，不要求它包含 native
EvalPlus 格式的 `contract`、`base_input`、`plus_input` 和 `atol`；适配器也支持完整的
native 字段组合，并同样将其隔离为标签。
下载或准备请求时不执行其中的代码。HTTP 成功、流协议正确和 SLO 达标都不能证明
代码正确，更不能替代 pass@1。后续若评估代码正确率，需要独立的隔离执行环境、
固定测试版本、资源上限和逐题结果。[当前应用客户端](APPLICATION_WORKLOADS.md)
只提供文本请求与服务质量证据。

### RAG：HotpotQA distractor 已包含候选上下文

[官方说明](https://hotpotqa.github.io/)规定 distractor 设置每题提供 10 个段落，
要求回答问题并定位 supporting facts。因此先下载 44 MB 的开发集即可开展
带干扰材料的 reader 验收，无需完整 Wikipedia。

`question` 与 `context` 可以构造请求，`answer` 与 `supporting_facts` 留作评估标签。
Dev15 将所有候选段落及原始句子顺序完整写入请求，并保留段落 ID 与从零开始的句子索引；
它不依据 supporting facts 选择材料，也不调用旧的词法检索器。全来源先按规范化问题、
所有文档标题及正文建立连通组，再固定 tune / evaluation 划分。共享文档可能导致很大的
连通组；报告会保留这个结果，不为了凑比例拆组。此过程不证明语义去重或企业知识库的
索引、召回、权限和引用质量。官方原始文件仍待获取后的严格全量解析与验收。

### 长上下文：先检查预算，再决定样本

[LongBench v2 官方数据卡](https://huggingface.co/datasets/zai-org/LongBench-v2)
给出的上下文跨度是 **8K–2M words（词），不是 tokens**。`length: short` 也不能
保证适合当前模型或服务预算。下载 465 MB 的原始文件不意味着 5090 D 能运行全部样本。

后续必须固定目标模型 revision、tokenizer 和聊天模板，计算完整请求的实际 token 数，
再为输出预留空间。超预算样本要排除并保留原因和统计，不能静默截断。
按预算筛选的子集结果要标明样本数、覆盖率和长度区间，不能报告为完整官方
LongBench v2 分数。数据仓库把它存为 `train` split，不意味着本项目将用它训练模型。

还需要同时满足[应用层输入限制](APPLICATION_WORKLOADS.md)：当前一个请求体最多
1 MiB，一个 RAG 文档最多 64 KiB，文档集最多 1 MiB，私有 plan 最多 16 MiB。
文本在 JSON 中的编码开销、消息模板和 gateway 租户限额也要计入。即使 token 数可接受，
超出这些界限的原始长文档也不能直接提交。

### GSM8K：复用原始文件，重新核对新目标的模板

已有文件符合下面的固定 SHA256 时可直接复用。旧
[`dataset_gsm8k_qwen3.json`](../configs/dataset_gsm8k_qwen3.json) 的 tokenizer 和
模型元数据属于历史配置，不说明新目标模型已经准备好。新目标仍需重新量化实际
token 长度并固定聊天模板。原有基础设施实验分组也不能代替官方 GSM8K 正确率协议。

## 固定来源与校验值

| 来源 | 固定版本 | 文件 SHA256 的依据 | 许可依据 |
| --- | --- | --- | --- |
| HumanEval+ | `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` | [官方文件页](https://huggingface.co/datasets/evalplus/humanevalplus/blob/main/test.jsonl)发布的 SHA256；[commit 页面](https://huggingface.co/datasets/evalplus/humanevalplus/commit/d32357cf319e50e9c8d8dab5ea876c72b0fd321b)确认 revision | 官方数据卡标为 Apache-2.0 |
| HotpotQA distractor dev | 文件名 `hotpot_dev_distractor_v1.json` | 官网未给出本次可核对的固定 commit 或 SHA256；目录中的对应值为 `null` | 官网标为 CC BY-SA 4.0 |
| LongBench v2 | `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9` | [固定版本文件页](https://huggingface.co/datasets/zai-org/LongBench-v2/blob/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json)发布的 SHA256 | 官方数据卡标为 Apache-2.0 |
| GSM8K | `3101c7d5072418e28b9008a6636bde82a006892c` | 本项目固定 recipe 与已有下载记录；不是此次新发现的上游校验声明 | 官方仓库与既有 recipe 标为 MIT |

许可标签用于保留来源信息；若重新分发原始数据或衍生数据，应保留各来源对应的许可
和署名，不要把它们一律标成 SpecPilot 的许可。

## 在 `/data` 下载

以下命令只用系统 `bash`、`curl`、`sha256sum` 和常见文件工具，无需修改 Python 环境，
没有模型下载或远程 Python 加载。命令建议在同一个 Bash 终端中依次执行。

先检查 `/data` 剩余空间和目录写权限；不要把文件放入已经接近满盘的 `/home` 缓存。

```bash
export SP_DATA_ROOT=/data/SpecPilot_Development/datasets
df -h /data
mkdir -p "$SP_DATA_ROOT/raw" "$SP_DATA_ROOT/receipts"
test -w "$SP_DATA_ROOT/raw"

sp_fetch_dataset() (
  set -euo pipefail
  umask 077
  destination="$1"
  url="$2"
  expected_sha256="$3"
  mkdir -p "$(dirname -- "$destination")"
  if [[ -e "$destination" || -L "$destination" ]]; then
    printf 'File already exists; keep and verify it: %s\n' "$destination" >&2
    exit 1
  fi
  partial=$(mktemp "${destination}.part.XXXXXX")
  trap 'rm -f -- "$partial"' EXIT
  curl --fail --location --retry 3 --connect-timeout 30 \
    --proto '=https' --proto-redir '=https' \
    --output "$partial" "$url"
  if [[ -n "$expected_sha256" ]]; then
    printf '%s  %s\n' "$expected_sha256" "$partial" | sha256sum --check -
  else
    printf 'No upstream SHA256 is available; record a local consistency hash.\n' >&2
  fi
  # Hard-link publication refuses an existing destination, including a symlink.
  # The temporary name is in the same directory; the EXIT trap removes only it.
  ln -T -- "$partial" "$destination"
  sha256sum -- "$destination"
)
```

下载两项 P0：

```bash
sp_fetch_dataset \
  "$SP_DATA_ROOT/raw/humanevalplus/test.jsonl" \
  'https://huggingface.co/datasets/evalplus/humanevalplus/resolve/d32357cf319e50e9c8d8dab5ea876c72b0fd321b/test.jsonl' \
  '908377f1daf28dcb36846db73a5662b2e05a9907407c2696c89ad9d3b0b04492'

sp_fetch_dataset \
  "$SP_DATA_ROOT/raw/hotpotqa/hotpot_dev_distractor_v1.json" \
  'https://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json' \
  ''
```

HotpotQA 官网链接已核对；Dev15 两次下载尝试均返回 HTTP 503，已停止重试，未把错误
响应当作数据，也没有切换到未核对的镜像。后续获取文件后记录本地 SHA256，并使用
`sha256_origin: "local"` 保留其校验来源，不能写成已经获得上游真实性认证。

需要提前准备长上下文时下载 P1：

```bash
sp_fetch_dataset \
  "$SP_DATA_ROOT/raw/longbench-v2/data.json" \
  'https://huggingface.co/datasets/zai-org/LongBench-v2/resolve/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json' \
  '15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2'
```

仅缺少已验证的历史 GSM8K 原始文件时补下载：

```bash
sp_fetch_dataset \
  "$SP_DATA_ROOT/raw/gsm8k/train.jsonl" \
  'https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl' \
  '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'
```

函数拒绝覆盖已有目的文件；失败的临时文件会删除，已有文件保留。这里没有断点续传。
若已经下载过，不必再次运行下载命令。对有预期校验值的文件，可以独立复核，例如：

```bash
printf '%s  %s\n' \
  '908377f1daf28dcb36846db73a5662b2e05a9907407c2696c89ad9d3b0b04492' \
  "$SP_DATA_ROOT/raw/humanevalplus/test.jsonl" | sha256sum --check -
```

保存一次新的本地下载凭据；下面在 Bash 中使用独立进程的 `noclobber`，拒绝覆盖同名记录：

```bash
(
  set -euo pipefail
  umask 077
  set -o noclobber
  receipt="$SP_DATA_ROOT/receipts/download-$(date -u +%Y%m%dT%H%M%SZ)-$$.txt"
  {
    date -u '+recorded_at_utc=%Y-%m-%dT%H:%M:%SZ'
    printf '%s\n' \
      'source_humanevalplus=https://huggingface.co/datasets/evalplus/humanevalplus/resolve/d32357cf319e50e9c8d8dab5ea876c72b0fd321b/test.jsonl' \
      'source_hotpotqa=https://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json'
    sha256sum -- \
      "$SP_DATA_ROOT/raw/humanevalplus/test.jsonl" \
      "$SP_DATA_ROOT/raw/hotpotqa/hotpot_dev_distractor_v1.json"
    wc -c -- \
      "$SP_DATA_ROOT/raw/humanevalplus/test.jsonl" \
      "$SP_DATA_ROOT/raw/hotpotqa/hotpot_dev_distractor_v1.json"
  } > "$receipt"
  printf 'Saved download receipt: %s\n' "$receipt"
)
```

下载了 P1 或可选 GSM8K 时，也把它们的 `sha256sum`、实际字节数、获取时间和上面的
固定 URL 记录到单独的新凭据中。HotpotQA 的本地 hash 只证明后续是否仍是相同字节，
**不能代替上游发布的真实性校验值**。后续适配前还必须确认文件能按预期 JSON / JSONL
结构解析；仅有 HTTP 200 和一个本地 hash 不足以确认下载了正确的数据。

## 下载后的接入与下一步

原始文件保留在 `datasets/raw/`，下载记录放在 `datasets/receipts/`；适配器生成的
任务和长度审计放在另一个新目录，例如 `datasets/prepared/<run-id>/`，不修改原始文件。
这些数据与含正文的私有请求 plan 都不提交到 GitHub。

Dev15 已完成两种格式到私有 plan 的接入、源哈希复核、标签隔离、全来源先分组、
离线聊天模板计量与输出预留。选定 split 内的请求先按来源轮转固定候选，再按预算
排除，不截断、不补位；最多提出 128 个候选请求。零条合格时仍保留 manifest、标签
空表和全来源审计，返回退出码 1，并且不生成 `plan.json`。正常可运行计划返回 0，
输入或完整性错误返回 2。prepare 与 validate 之间的范围区别见[准备协议](APPLICATION_DATASET_PREPARATION.md)。

下一阶段继续以下工作：

1. 独立采集与请求 ID 对齐的私有模型响应，明确保存权限、字节预算、超时和不完整输出。
2. 实现单独的内容质量评估；代码评估需要独立隔离执行环境，问答与引用评估要固定评分
   规则和数据版本。现有公开延迟记录不保存正文，无法据其重算正确率或 pass@1。
3. 将真实模型、引擎、tokenizer、聊天模板与运行主机绑定，验证服务实际使用的模板和
   输入设置与离线计量一致；先完成小样本真实模型检查，再执行固定负载与重复比较。
4. 取得并完整验证官方 HotpotQA 文件后补充真实数据验收；LongBench v2 继续作为后续
   有单独长度预算的适配器，不把其 465 MB 文件交给当前 64 MiB 单源读取器。

当前结果没有产生代码正确率、问答准确率、引用质量或 5090 D 性能结论。

当前不必提前下载全量 Wikipedia、The Stack、SWE-bench 执行镜像或整套大型代码语料。
也无需因名称含 `lite` 就整仓库下载 LiveCodeBench：其[官方数据卡](https://huggingface.co/datasets/livecodebench/code_generation_lite)
目前显示约 4.49 GB，后续应先明确日期窗口、所需文件、许可及独立执行协议。
RULER 等受控合成长度负载可在 tokenizer 和上下文预算确定后按需生成。
