# 数据与策略协议

## 请求 trace

UTF-8 JSONL，每行一个请求。到达时间相对一次运行的 monotonic 原点，必须非负且非递减。

```json
{
  "request_id": "test-17-000001",
  "arrival_s": 0.5,
  "prompt": "Prompt text",
  "max_tokens": 128,
  "temperature": 0.0,
  "split": "test",
  "metadata": {
    "source": "your-dataset@revision",
    "prompt_id": "sha256-of-exact-utf8-prompt",
    "purpose": "benchmark"
  }
}
```

`metadata.prompt_id` 由 trace 生成器计算，但跨文件泄漏检查会重新对 prompt 文本散列，不信任
用户提供的 ID。训练、验证、测试应按提示词族和轨迹分组；当前工具只自动检出精确重复。
`val` 与 `validation` 在 trace 检查中视为同一 split；round schema 统一使用 `val`。

批量请求生成器不会自动 tokenizer 编码。`max_tokens` 是输出 token 上限，输入 token 数须由
实际模型的 tokenizer 计算；不能把字符串长度代入显存公式。

## 真实 round 记录

一行描述**实际执行过的一轮**，不是一次 HTTP 请求，也不是一个流式内容块。

```json
{
  "schema_version": 1,
  "run_id": "calibration-run-001",
  "request_group_id": "train-trajectory-group-001",
  "split": "train",
  "prompt_ids": ["stable-prompt-id-001"],
  "batch_size": 1,
  "padded_batch_size": 1,
  "context_mean": 512.0,
  "context_max": 512.0,
  "recent_accept": null,
  "step": 3,
  "round_ms": 1.0,
  "committed_tokens": 1,
  "accepted_draft_tokens": 0,
  "source": "fixture",
  "complete_round": true
}
```

上面的数值只演示格式，所以 `source=fixture`。来自 worker 实测的记录才使用 `engine`；
schema 能检查标签存在，不能独立证明来源真实。

| 字段 | 约束与语义 |
|---|---|
| `run_id` | 一次具有固定运行条件的采集标识 |
| `request_group_id` | 轨迹组标识；不允许跨 split 复用 |
| `prompt_ids` | 每个 active request 一个 ID；独立请求可以具有相同提示词；跨 split 禁止复用 |
| `batch_size` | 本轮开始时的活跃请求数 |
| `padded_batch_size` | 动作前计划的 graph/bucket batch，不能小于 active batch；bridge 仅在本轮 target 实际路径匹配时写训练行 |
| `context_mean/max` | **本轮动作前**的上下文状态；max 不小于 mean |
| `recent_accept` | 先前已提交轮的每请求保留 draft 数 EMA；按 active batch size 保存，非负或 null |
| `step` | 实际执行的投机深度，不是预测器提出但未执行的动作 |
| `round_ms` | 正有限数；完整轮须包括约定的 draft、verify、extend 边界 |
| `committed_tokens` | 整个 active batch 在停止条件处理后保留的 token 增量，包含保留的末尾额外 token |
| `accepted_draft_tokens` | 可选的实际保留草稿 token 总数，不计 EOS/长度截断后的已验证后缀 |
| `source` | engine 或 fixture；fixture 需显式启用才能训练 |
| `complete_round` | 未完整观察的记录保留，但不参与拟合 |

即使 `complete_round=true`，v1 schema 也不能证明计时边界正确。bridge 在 `observer.json`
的 provenance 中另存固定引擎版本、源码哈希、计时方法、配置、设备和 feature 定义；在事件
日志中保存实际 graph bucket 与观测开销。
当前模型协议始终保留 `feature_history_verified=false`；软件测试或文件审计不会把它自动改为 true。

### Bridge 的计时与提交边界

`timing="cuda_sync"` 使用 CUDA 同步后的主机 wall time，覆盖原始 worker 的状态激活、
draft、verify、draft extend。动作前特征读取/决策、scheduler 的 D2H 与停止处理，以及
observer enqueue/write 不在 `round_ms` 内。完整 forward 不是完整服务轮转耗时；这些排除项
仍会影响客户端表现，必须用匹配的 HTTP 对照衡量。

`timing="none"` 只保存动作、graph 和提交审计，`forward_ms=null`，不生成虚构的训练耗时。
prefill/idle、窗口开启前的预热不属于正式 decode 训练行。零提交、计时/动作错误、target
graph 与动作前计划不匹配等情况保留排除事件；不能把它们改成正 token 或丢掉再宣称完整覆盖。

每请求提交数采用 scheduler 处理后 `len(output_ids_through_stop)` 与动作前长度的差。
在当前 greedy EAGLE3 topk=1、每请求一个额外 token 的范围内，保留草稿数为
`sum(min(raw_accepted_i, retained_delta_i))`。必须逐请求截断；不能对两个 batch 总数取一次 min。
例如 raw `[3, 1]`、实际增量 `[1, 2]` 的保留 draft 总数为 2，而 aggregate min 会误报 3。
上游定义见 [schedule_batch.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/schedule_batch.py)
和 [eagle_utils.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/eagle_utils.py)。

target runner 的 `bs` 只在本轮确实使用 graph、`raw_bs` 等于 active batch 时采信，避免 eager
fallback 读取上一轮残留 bucket。`draft_graph_used` 和 `draft_extend_graph_used` 当前为 null；
target 的 graph 命中不证明这两个阶段也使用 graph。

### 提示词与历史来源

HTTP trace ID 对原始 UTF-8 文本散列；bridge 使用 canonical `origin_input_ids` JSON 的 SHA256，
前缀为 `token-ids-sha256:`。两种方案不是同一个 ID 空间，不能直接用字符串相等把 HTTP 请求
与训练行连接。token ID 方案要求 tokenizer 与模型快照固定；它能在跨运行的 round 文件中
检查同一编码提示词的 split 泄漏，不能检出近重复或同模板派生。

bridge 在当前轮决策前读取历史，提交后再以 `history_alpha` 更新。历史按 active batch size
聚合，不按请求身份、提示词族或当前动作分开，跨请求保留到本次采集窗口结束。开启窗口时
清空 SpecPilot 历史；某 batch 首次出现为 null。固定 step 校准得到的历史分布与 online
切换后的分布可能不同，不能认为有“动作前”标签就已经消除了分布偏移。

## 已关闭 capture 与训练准入

分发的 bridge 配置设置 `start_paused=true`：启动和有意预热后调用 `capture start --run-dir`，
在下一个 decode 边界消费 START 标记并进入本进程唯一的正式窗口。config 的 `split` 应与
随后重放的 trace 一致；bridge 无法从模型输入重建 HTTP trace 的 split。一个 capture 不应
混跑 train/val/test，修改 JSON 标签也不能修复数据泄漏。

| 文件 | 内容与使用方式 |
|---|---|
| `rounds.jsonl` | 真正满足完整轮条件的训练行；保留 engine/fixture 来源 |
| `events.jsonl` | 动作、原始接受、停止后提交、排除/中断和最终 bridge summary |
| `observer.json` | provenance、关闭状态、逐类 accepted/written/flushed/loss 计数和计时 |
| `START.json` | 由 `capture start` 创建、在 decode 边界检查的单次开始标记 |

observer 的 writer 线程异步写盘，队列入队不等待空位；JSON 校验、序列化和入队仍在 producer
路径，不能称为“零开销”。队列满、写盘失败、关闭超时都有显式状态。正常关闭排空已接纳记录
并刷新，但不承诺每条记录 fsync 或崩溃后完整恢复。

`capture audit` 要求 recorder 已正常关闭，逐类计数与 JSONL 行数一致、无丢失或 I/O 错误、
来源一致且 split 不泄漏，并核对可用的 bridge summary。结果含义如下：

- `valid`：结构、关闭状态、来源和最终账目检查通过。
- `eligible_for_training`：可使用该 engine capture 中已完整观察的行；还需有非空完整行且 bridge 未被禁用。
- `full_round_coverage`：对 summary 所报告 decode 的完整覆盖情况；排除量独立展示，缺少 summary 时不能推断。
- `gpu_validated=false`、`timing_boundaries_verified=false`：文件检查不能证明设备运行或计时边界。

因此 `valid=true` 不必然表示可训练：noop/无计时运行可以有完整审计而没有训练行；fixture
运行也不能变成真实硬件证据。允许使用完整观察子集时必须同时报告排除率和原因。

推荐 `capture audit` → `capture merge --run-dirs ... --output ...` → `fit table/ridge`。
merge 保留来源并检查跨 capture 的 split，fixture 只有显式 `--allow-fixture` 才能进入演示流程。
engine merge 还要求具体的 target/draft revision、非空 `capabilities` / `execution_profile`，
以及一致的模型、运行条件、源码、计时和特征声明。它只忽略 config 的 `run_id`、`output_dir`、
`split`，collect 时额外忽略 `fixed_step`，以及源码检查的安装路径；不混合 engine 与 fixture。
输出旁的 `*.captures.json` 保留输入哈希、审计结果、排除数、匹配 provenance 和输出行哈希。
这些是声明及文件一致性检查，不是物理 GPU 或 kernel 路径的独立认证。
不要用 `cat` 合并后删行来绕过原始 capture 审计。`rounds check` / `fit --rounds` 仍可接收外部
round 文件，但它们不能替代采集关闭与来源审计。

## 成本模型

共享特征顺序：

1. `log2(batch_size)`。
2. `log2(padded_batch_size)`。
3. `log2(1 + context_mean)`。
4. `log2(1 + context_max)`。
5. `log2(1 + recent_accept)`，缺失时为 0。
6. 独立的 `recent_accept_missing` 标记。

查表按 active/padded batch、上下文和历史接受信息分桶，使用同域的邻近样本；ridge 按深度
拟合两个对数目标，并在标准化特征上施加 L2 正则。两种方法使用相同的完整 train 数据。
模型只依赖 JSON 保存数值；加载后推理不需要 NumPy，也不会反序列化任意 Python 对象。

模型文件校验 kind、特征版本、数值与支持域。v0.4 的 `model_version=2` 还包含
`environment_binding`：由审计合并 sidecar 继承原始行/采集文件哈希、模型 commits、GPU 属性、
软件/精度、attention、graph、补丁与特征历史身份，并区分 bound、unbound 和 fixture。
launcher 核对已知配置，worker 在启用在线策略前核对实际探测的完整身份；缺失或不匹配会拒绝。
旧格式和没有审计 sidecar 的原始 engine JSONL 模型只能离线使用，fixture 需要显式许可。
完整字段和允许的同步校准到服务转换见 [environment_binding.md](environment_binding.md)。

这些校验不独立认证物理 GPU 或数据来源。训练用 B=1 smoke 数据不会自动支持主配置的
B=2/4/8，也不应在更换模型/精度后直接复用。来源文件和原始 capture/launch 证据仍应保留。

预测的不确定性是经验提示，不是经过校准的概率置信区间。模型支持域只是一种有限的外推
保护，不能替代分布漂移检测。当前所有离线模型都标记 `performance_claims_allowed=false`，
因为预测误差本身不能证明线上加速。

## 策略状态与输出

`examples/policy_state.json` 给出输入样例。除了模型特征，还包括当前深度与已驻留轮数。
每次决策返回选择深度、原因、估计的毫秒/token，以及是否使用回退。回退逻辑发生在图状态
切换之前；v0.2 worker bridge 会检查候选状态是否已创建，并核对实际执行 step 与决策一致。

`policy decide` 永远返回 `online_applied=false`。在线安装通过
`engine launch --mode adaptive --bridge-config configs/bridge_table.json` 或 ridge 配置完成，
不是调用离线命令。推理异常、域外/低支持预测会按固定深度回退；这种回退保护不构成性能保证。

