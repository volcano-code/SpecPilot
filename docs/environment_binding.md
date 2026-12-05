# 成本模型的环境绑定

v0.4 的 table/ridge 模型默认写为 `model_version=2`。模型除数值、特征顺序和支持域以外，
还保存 `environment_binding`。这项约束用于阻止把一套硬件或执行配置的成本模型直接用于
另一套运行环境；它比较采集声明和运行时探测值，不能独立认证物理 GPU、测量来源或 kernel
实际分派，也不能证明吞吐提升。

## 从采集到模型

正式流程保持原命令：

```bash
python3 -m specpilot capture merge --run-dirs runs/train1/capture runs/train3/capture runs/train5/capture runs/val1/capture runs/val3/capture runs/val5/capture --output data/rounds.jsonl
python3 -m specpilot fit table --rounds data/rounds.jsonl --output models/table.json
python3 -m specpilot fit ridge --rounds data/rounds.jsonl --output models/ridge.json
```

`fit` 自动读取相邻的 `data/rounds.jsonl.captures.json`。该文件不是可选的正式部署材料：
它把 capture 审计、输入文件哈希、完整行数、split/step 分布和匹配 provenance 连接到确切的
训练 JSONL 字节。sidecar 存在但损坏、与数据不匹配、缺少必要环境信息时，拟合明确失败，
不会静默退化成没有绑定的模型。模型内保存 merged rows 哈希、sidecar 哈希和每个采集输入
的文件哈希，移动模型文件不会影响它的身份。

| 输入 | 新模型状态 | 可进行的操作 |
|---|---|---|
| 通过审计合并、环境信息完整的 engine capture | `bound` | 离线预测；通过两阶段环境检查后部署 |
| 没有合并 sidecar 的原始 engine JSONL | `unbound` | 离线拟合和 `policy decide`，拒绝真实策略部署 |
| 显式允许的 fixture / mixed 数据 | `fixture` | 演示；部署仍需 `allow_fixture_model=true`，运行记录保留 fixture 来源 |
| 旧 `model_version=1` 文件 | 没有绑定 | 兼容离线加载；真实策略部署拒绝 |

`allow_fixture_model=true` 只允许 fixture 演示，不是跳过真实模型环境校验的开关。把真实模型
设置为 unbound 后仍不能借用该开关部署。启用 fixture 模型的实际 worker 也不会输出可重新
标成 engine 的训练记录。

## 绑定内容

部署身份包括以下字段；字段缺失或处于未知状态时不能生成正式绑定。

- target / draft 模型名与不可变的 40 或 64 位十六进制 revision。
- SGLang、SpecPilot、bridge、PyTorch 和 CUDA runtime 版本。
- GPU 名称、compute capability、总显存字节数。这些识别设备类型，不是物理设备序列号。
- BF16 权重与 KV dtype，单卡并行约束，non-overlap，EAGLE3/topk 和模拟 acceptance 关闭状态。
- context、token pool、最大活跃请求、静态显存比例、chunked prefill、attention backend、
  draft runner 的独立 attention override、speculative attention mode、CUDA graph backend /
  buckets / 最大 batch / padding、target/draft runner KV dtype。
- 已应用的 worker/scheduler 补丁文件路径与 SHA-256；安装根目录不参与比较。
- prompt ID 方案、历史特征语义和 `history_alpha`。

prefill/decode attention override 为 `null` 时继承具体的基础 backend；如果继承后仍是
`null`、`auto` 或未知值则拒绝绑定。这里比较的是启动时已解析的 backend 配置，范围明确写入
`execution_profile_scope`；它没有把配置名称当作实际 kernel 路径的独立证据。

`torch.bfloat16` 与 `bfloat16` 规范化成同一 dtype。`cuda:0` 与进程内其他 CUDA ordinal
不被误当作不同设备类型。模型 revision 不做别名解析：`main`、branch 或 release tag 不能
代替不可变 commit。

明确设置 decode graph backend 为 `disabled` 时，上游省略 bucket/limit 参数所产生的
`null` / `null` 与项目配置的 `[]` / `0` 规范化为同一状态；启用 graph 时仍要求完整的
bucket 与最大 batch，缺失字段也不会由此获得默认值。该规则对应固定版本的
[graph 参数默认值](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/fields/exec_.py)
及 [CUDA graph 参数合并](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/cuda_graph_hook.py)。

draft override 读取 runner 本身的字段：上游
[ModelRunner v0.5.22](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/model_executor/model_runner.py)
在构造阶段设置 `draft_attention_backend`，
[DraftBackendFactory](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/draft_utils.py)
实际以该 override 或继承的 prefill/decode backend 构建 draft 路径；因此只比较全局
`attention_backend` 不足以覆盖成本执行条件。`speculative_attention_mode` 的定义来自
[固定版本 Spec 字段](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/fields/spec.py)。

## 两阶段部署检查

`engine launch` / cloud job 准备阶段先核对已知 launch 条件，包括 model revision、软件版本、
执行预算、graph 配置、并行条件和 history 参数。发现不符时不会启动引擎或下载模型。
启动前，launcher 还会重新验证复制到运行目录的模型快照，避免只检查原文件却运行另一份。

worker 创建 bridge 时读取实际进程的 GPU / PyTorch / CUDA、resolved SGLang 配置、runner
KV dtype 和补丁状态，重新生成完整身份并逐项比较。检查在 observer 创建和原生策略替换前
完成。`SGLangRoundBridge` 自身也要求真实成本策略提供运行时 provenance，不能通过直接构造
bridge 绕过工厂检查。成功检查写入 capture provenance / bridge-ready 事件；已通过配置检查
仍不表示硬件检查已完成。

| 改动 | 结果 |
|---|---|
| 移动安装目录、输出目录、模型 JSON，改变 run ID 或 split | 不改变成本模型身份 |
| 收集不同的固定深度 1 / 3 / 5 | 可合并，前提是其余环境和数据分割兼容 |
| 在同一固定 engine profile 下改变 HTTP 到达率或 client workers | 环境身份可以保持一致；仍受特征支持域和实验协议约束 |
| 改变 GPU 类型、模型 commit、软件版本、后端、KV dtype、graph buckets、engine context 或 token pool | 拒绝复用；需要在新环境重新采集并拟合 |
| 改变 `history_alpha` 或历史特征语义 | 拒绝复用，因为模型输入含义已经改变 |

## 校准计时与服务计时

训练绑定要求 `cuda_sync` 校准，并保存整个 worker forward 的计时范围及其排除项。
部署明确允许 `cuda_sync → none`：关闭同步计时用于端到端服务实验，不应因为这个预期切换
而误判硬件不兼容。`none → cuda_sync` 的性能结论不存在；这只是记录模式的准入规则。

无论是否允许计时切换，`round_time_scope` 和排除边界必须一致。`timing=none` 不生成假的
round 耗时，校准中的毫秒/token 也不能直接换算成未同步服务的吞吐收益。模型绑定仍将
`timing_transition_is_performance_evidence=false`、`source_independently_attested=false`，
所有拟合模型仍保持 `performance_claims_allowed=false`。

模型支持域检查独立保留：匹配同一个 5090 profile 不会让 B=1 校准突然覆盖 B=8，也不会为
未执行动作生成标签。实际策略仍须通过 support / uncertainty / domain 检查并按规则回退。

## 软件验证与剩余硬件验证

`tests/test_binding.py` 使用临时目录中的构造数据验证 merge → fit → load → launch/runtime
的契约，覆盖 sidecar / 行哈希篡改、旧模型、未绑定模型、fixture 来源、硬件与后端漂移，以及
同步校准到无同步服务的合法切换。`tests/test_sglang_runtime.py` 验证无法通过直接构造真实
bridge 绕过检查。测试中的 GPU 名称和计时明确是构造值，不是 RTX 5090 测量结果。

真实 5090 上仍需验证实际 backend 配置能完整解析、worker 初始化时各 probe 可用、真实
context / KV / graph 配置，以及有绑定策略的端到端正确性、回退分布和性能。
