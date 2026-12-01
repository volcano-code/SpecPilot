# Worker bridge：从真实采集到在线深度选择

v0.2 已实现针对 **SGLang v0.5.22 EAGLE3 V2** 的显式源码桥：在原生预建的深度 1、3、5
之间选择动作，观测完整 forward 和停止处理后的提交量，异步写盘，正常关闭后审计并训练
table/ridge。源码变换、生命周期和文件/CLI 链路已有 CPU 验证，实际结果见
[reports](../reports/README.md)。本指南中的 GPU 命令需要在你的 RTX 5090 上执行；当前没有
模型、CUDA graphs、在线切换或性能收益通过 GPU 验收的声明。

## 1. 运行条件与模式

先完成 [M1 基线验收](milestones.md)：同一环境的 target、static 1/3/5、native adaptive
能够加载；模型 commit、显存、实际 graph 捕获/执行有记录；相同 greedy trace 无未解释的
输出差异。HTTP smoke 的一个成功响应不代替这项验收。

bridge 限定单 CUDA GPU、BF16、单节点、TP/PP/DP 及 attention/context parallel 维度为 1、
`num_continuous_decode_steps=1`、关闭 overlap、EAGLE3 topk=1、不使用 block verification。
请求使用纯文本贪心，不包含 grammar、beam、multimodal/input embeds、LoRA 或 session。
上游会把 `temperature=0` 归一化为 `temperature=1.0, top_k=1`，runtime 因而检查 `top_k==1`。
出处：[sampling_params.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/sampling/sampling_params.py)。

| 配置 | 正式窗口中的行为 | 计时与训练行 |
|---|---|---|
| 不传 bridge 配置 | SGLang 原生策略 | 无 SpecPilot capture |
| `bridge_noop.json` | 原生策略，跳过逐轮特征/记录路径 | `none`，无训练行 |
| `bridge_observe.json` | 原生策略，加动作前状态与提交审计 | `none`，无耗时训练行 |
| `bridge_collect_step1/3/5.json` | 固定执行该深度，保留全部候选状态 | `cuda_sync`，满足完整条件时写训练行 |
| `bridge_table.json` | 已训练查表选择深度，受支持域/驻留/回退约束 | `none`，写决策与提交审计 |
| `bridge_ridge.json` | 已训练 ridge 选择深度，使用相同保护 | `none`，写决策与提交审计 |

所有分发配置都设置 `start_paused=true`。暂停时不生成正式 round；noop/observe 继续原生
选择，collect/table/ridge 使用配置的 `fixed_step` 预热（table/ridge 默认 3）。这些受控模式
不会在暂停阶段调用学习策略。`capture start` 在下一 decode 边界激活窗口，并清空 SpecPilot
历史、驻留计数；它不清空原生 KV/prefix cache，也不重置原生 adaptive 的 EMA。

一个进程只有一个开始窗口，没有 stop/pause/restart capture 命令。正式窗口前等待有意预热
请求全部结束，窗口后只提交该 split 的正式请求。下一次重复实验使用新进程、新 `run_id`
和空输出目录；不要删掉原始记录来模拟新窗口。

## 2. 固定环境和源码补丁

以下命令都在仓库根目录、同一个可访问 GPU 的 Python 环境中执行。容器安装方式见
[README](../README.md)。先将四份 engine 配置实际使用的 `model_revision` 与
`draft_model_revision` 填为固定 commit SHA；默认 null 便于首次下载，但真实 capture 合并
要求这两个 provenance 字段具体且一致。模型名称相同不代表模型快照相同。

```bash
python3 -m pip install -e '.[learning]'
python3 -m specpilot doctor --require-gpu --output runs/5090/doctor.json
python3 -m specpilot engine probe --output runs/5090/engine_api.json
```

`engine_5090_bridge_smoke.json` 的容量为 B=1、上下文 2048、输入/输出规划 1024/256、KV
池 4096、decode graph batch `[1]`。`engine_5090_bridge.json` 沿用主配置的上下文 4096、
最大请求数 8、KV 池 16384、graph batches `[1, 2, 4, 8]`。两者均显式关闭 overlap；从 smoke
升级主配置前重新验证容量与图状态，不能把 8 个长请求都视为能同时驻留。

在安装补丁前，先用相同 bridge profile、**不传 bridge 配置**，保存 pristine native 对照。
如果已安装本补丁，可在服务停止后通过经过检查的 revert 恢复，完成 pristine 组再 apply。

```bash
python3 -m specpilot engine launch \
  --config configs/engine_5090_bridge_smoke.json --mode adaptive \
  --output runs/native-pristine-r1/launch
```

第二终端执行同一预热与正式测试 trace，保存请求结果；结束后在启动终端按一次 Ctrl-C。
服务完全停止后检查和应用补丁：

```bash
python3 -m specpilot engine patch inspect
python3 -m specpilot engine patch apply
python3 -m specpilot engine patch apply --write
python3 -m specpilot engine patch inspect --output runs/5090/source_patch.json
python3 -m specpilot engine probe --output runs/5090/patched_engine_api.json
```

`--sglang-root` 可指定另一份已停止的源码安装，例如包目录 `/work/sglang/python/sglang`。
不传时定位当前 Python 的安装。apply/revert 默认 dry run；只有 `--write` 会修改文件。
clean/applied 的完整哈希被验证，未知源码或用户修改会拒绝覆盖；备份与操作记录保留在
安装目录。全部 diff、Git blob SHA、原始/修改后 SHA256 见 [patches](../patches/README.md)。
不能通过修改清单把别的版本强行标成兼容。

补丁增加工厂、完整 forward 包装、提交后 hook 和 scheduler `finally` 关闭 hook，保留原始
forward 函数体、sampler 与 KV 算法。即使不启用 bridge，Python 包装也有额外开销；因此
仍须记录 patched 未配置组，不能把它直接等同于 pristine。

## 3. 准备独立数据和预热 trace

正式输入由用户准备，每行至少包含 `id`、`source`、`prompt`，格式见
[数据协议](data_contracts.md)。下列 `data/train_prompts.jsonl`、`val_prompts.jsonl` 和
`test_prompts.jsonl` 是需准备的真实数据文件，不是仓库附带的数据集。每份至少 24 条，提前
按提示词族分割并去除精确/近重复，再用实际 tokenizer 确认输入不超过 smoke 的 1024 token。
这里的 24 条只演示小规模软件/硬件链路，不构成充足校准或稳定 P99 证据。

```bash
python3 -m specpilot trace build \
  --prompts data/train_prompts.jsonl --split train \
  --kind steady --count 24 --rate 0.5 --max-tokens 128 --temperature 0 \
  --output runs/traces/train.jsonl

python3 -m specpilot trace build \
  --prompts data/val_prompts.jsonl --split val \
  --kind steady --count 24 --rate 0.5 --max-tokens 128 --temperature 0 \
  --output runs/traces/val.jsonl

python3 -m specpilot trace build \
  --prompts data/test_prompts.jsonl --split test \
  --kind steady --count 24 --rate 0.5 --max-tokens 128 --temperature 0 \
  --output runs/traces/test.jsonl

python3 -m specpilot trace check \
  runs/traces/train.jsonl runs/traces/val.jsonl runs/traces/test.jsonl

python3 -m specpilot trace example \
  --kind steady --count 4 --rate 0.5 --max-tokens 32 --temperature 0 \
  --output runs/traces/warmup.jsonl
```

`warmup.jsonl` 是有明确样例来源的协议预热，不进入正式训练。SGLang 自己也会发送固定启动
warmup 请求；如果从进程启动就采集，这些相同提示词会混入不同 split。暂停窗口将它们与
正式 round 隔离。上游请求与调用点见
[http_server.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/entrypoints/http_server.py)。

## 4. 采集固定深度 1、3、5

先采 step=1。终端 A：

```bash
python3 -m specpilot engine launch \
  --config configs/engine_5090_bridge_smoke.json --mode adaptive \
  --bridge-config configs/bridge_collect_step1.json \
  --output runs/collect-s1-train-r1/launch
```

`--mode adaptive` 用于构建原生多状态，实际选择由 `mode=collect` 的 bridge 固定为 1。
启动器保存 engine/adaptive/bridge 配置；训练模型模式还会快照模型文件及其 hash。正式 capture
输出由 bridge JSON 的 `output_dir` 决定，**不是** `engine launch --output`。分发配置里的
相对路径以配置文件所在目录解析，因此这次 capture 为 `runs/collect-s1-train-r1/capture`。

终端 B，等服务准备好后执行 smoke 和有意预热：

```bash
python3 -m specpilot engine smoke \
  --base-url http://127.0.0.1:30000 --model specpilot-8b \
  --output runs/collect-s1-train-r1/warmup_smoke.json

python3 -m specpilot benchmark \
  --trace runs/traces/warmup.jsonl \
  --base-url http://127.0.0.1:30000 --model specpilot-8b \
  --workers 1 --timeout 60 --label collect-s1-warmup \
  --output runs/collect-s1-train-r1/warmup_requests

python3 -m specpilot capture start \
  --run-dir runs/collect-s1-train-r1/capture

python3 -m specpilot benchmark \
  --trace runs/traces/train.jsonl \
  --base-url http://127.0.0.1:30000 --model specpilot-8b \
  --workers 1 --timeout 60 --label collect-s1-train-r1 \
  --engine-config configs/engine_5090_bridge_smoke.json \
  --output runs/collect-s1-train-r1/requests
```

`capture start` 只原子写入匹配 `run_id` 的 `START.json`，不发送推理、不等待 worker ACK。
返回的 `worker_acknowledged=false` 是预期行为；下一次 decode 会记录 `capture_started`。
不要为了等 ACK 在正式窗口插入额外 smoke 请求，直接开始该 split 的正式 trace。错误标记、
重复开始或对非 running observer 操作会被拒绝；全部请求在 prefill 即结束时可能没有 decode 行。

benchmark 结束后，在终端 A 按一次 Ctrl-C，等待服务及记录线程结束。然后在终端 B 审计：

```bash
python3 -m specpilot capture audit \
  --run-dir runs/collect-s1-train-r1/capture \
  --output runs/collect-s1-train-r1/capture_audit.json
```

检查 `valid`、`eligible_for_training`、`full_round_coverage`、完整行数、排除原因和 observer
丢失/错误计数。`valid=true` 不是 GPU 或采样认证；`full_round_coverage=false` 时须解释未覆盖
部分及可能偏差，不能删掉排除事件再宣称完整。

停止旧服务后，对 step=3、step=5 重复相同流程，只替换下表三项；正式 train trace、模型和
其他配置保持一致：

| 深度 | Bridge 配置 | 本次所有输出目录的共同前缀 |
|---|---|---|
| 1 | `configs/bridge_collect_step1.json` | `runs/collect-s1-train-r1` |
| 3 | `configs/bridge_collect_step3.json` | `runs/collect-s3-train-r1` |
| 5 | `configs/bridge_collect_step5.json` | `runs/collect-s5-train-r1` |

同一 train 提示词可以在不同深度/重复运行中复用，必须保持 train 标签。跨 train/val/test
的 tokenized prompt hash 复用会拒绝合并。每次完整重复需要同时更新 bridge 的 `run_id`、
`output_dir` 与 launch/请求目录，已有输出不会自动覆盖。

## 5. 审计合并与训练

三个 train capture 都关闭并通过审计后：

```bash
python3 -m specpilot capture merge \
  --run-dirs runs/collect-s1-train-r1/capture \
             runs/collect-s3-train-r1/capture \
             runs/collect-s5-train-r1/capture \
  --output runs/calibration/rounds.jsonl

python3 -m specpilot rounds check --input runs/calibration/rounds.jsonl

python3 -m specpilot fit table \
  --rounds runs/calibration/rounds.jsonl --output runs/models/table.json

python3 -m specpilot fit ridge \
  --rounds runs/calibration/rounds.jsonl --output runs/models/ridge.json
```

merge 会重新审计所有输入，在读取前后检查原始文件 hash，拒绝跨 split 泄漏、不同来源混合和
不兼容的声明 provenance。模型/草稿 revision、PyTorch/CUDA/GPU 名称、特征/计时定义、
源码状态、`capabilities`、`execution_profile` 等必须具体且一致；只忽略 run ID、目录、split
等运行身份字段，以及 collect 组用于比较动作的 `fixed_step`。因此 smoke 与主配置、不同
backend 或不同计时方法的 capture 不应直接混在一个校准文件中。

输出同时包含 `rounds.jsonl` 与 `rounds.jsonl.captures.json`，后者保留每份输入的审计、来源、
哈希、排除量和合并行 hash。任一输出已存在都会拒绝覆盖。两文件不承诺崩溃时原子落盘，
使用前应同时保留；SHA256 证明文件身份，不认证真实 GPU。

上述三个 train capture 只验证训练链路，尚不能调好阈值。正式实验还应按相同流程采集独立
val：在 `configs/` 复制对应 collect 配置，改为 `split="val"`、`run_id="collect-sN-val-r1"`、
`output_dir="../runs/collect-sN-val-r1/capture"`，重放 `runs/traces/val.jsonl`。保持其他字段
不变，将 train 和 val capture 合并到一个新的输出文件，再拟合。`fit` 只学习完整 train 行，
val 只报告实际执行动作的误差。选定 static、native 与 cost policy 参数后冻结，再做 test。

fixture 只用于协议演示：`capture merge` 和 `fit` 都需要显式 `--allow-fixture`；engine 与
fixture capture 不能混合合并。在线 table/ridge 默认拒绝 fixture-trained 模型，只有配置中
显式 `allow_fixture_model=true` 才允许测试安装，模型来源仍不会升级为硬件性能证据。

## 6. 安装 table/ridge 并进行测试

`configs/bridge_table.json` 读取 `runs/models/table.json`；ridge 对应 `runs/models/ridge.json`。
两者分发配置均为 `split=test`、`timing=none`、`start_paused=true`。以 table 为例，终端 A：

```bash
python3 -m specpilot engine launch \
  --config configs/engine_5090_bridge_smoke.json --mode adaptive \
  --bridge-config configs/bridge_table.json \
  --output runs/table-test-r1/launch
```

终端 B 按上一节相同方式完成 smoke 和 `warmup.jsonl`，输出放在 `runs/table-test-r1/` 下。
然后开始正式 test：

```bash
python3 -m specpilot capture start --run-dir runs/table-test-r1/capture

python3 -m specpilot benchmark \
  --trace runs/traces/test.jsonl \
  --base-url http://127.0.0.1:30000 --model specpilot-8b \
  --workers 1 --timeout 60 --label table-test-r1 \
  --engine-config configs/engine_5090_bridge_smoke.json \
  --output runs/table-test-r1/requests
```

请求完成后 Ctrl-C 正常结束服务，再执行：

```bash
python3 -m specpilot capture audit \
  --run-dir runs/table-test-r1/capture \
  --output runs/table-test-r1/capture_audit.json

python3 -m specpilot report \
  --run-dir runs/table-test-r1/requests \
  --output runs/table-test-r1/report.html
```

ridge 将配置与所有目录前缀换为 `ridge-test-r1`；noop 和 observe 分别使用对应配置与
`noop-test-r1`、`observe-test-r1`。这四种默认无计时配置的 `rounds.jsonl` 为空、
`eligible_for_training=false` 是预期现象；动作与提交在 `events.jsonl`，服务指标在请求报告。
noop 本身不读取逐轮特征或生成这些逐轮事件，仅保留窗口/汇总等轻量审计。

必须以同一正式 test trace 与 target/static 的请求日志运行 `correctness`，具体命令见
[README](../README.md)。HTTP 文本一致不等于 token ID 或随机采样分布等价。当前 bridge
不支持随机采样、overlap 或多 GPU；不要从这条窄路径推断其他路径正确。

HTTP smoke 的 adaptive 分类为 `adaptive_engine_policy_unattested`，不证明 native/table/ridge。
核对 launch 快照、bridge provenance 和事件中的 `decision.step` / 实际 `step`；同样保留
fallback 原因、graph 不匹配、异常与 OOM，不能只展示成功切换。

## 7. 计时、提交与扰动边界

完整原始 worker forward 的顺序包含 state activation、draft、verify、draft extend；
`on_publish` 在 verify 后且早于 extend，不能充当完整轮结束。原生 acceptance CPU hook
也早于 scheduler 的最终停止处理。具体顺序见
[eagle_worker_v2.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/eagle_worker_v2.py)
与 [batch_result_processor.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler_components/batch_result_processor.py)。

| 数据 | 实现口径与限制 |
|---|---|
| `round_ms` | 同步校准的主机 wall time，覆盖完整原始 forward；同步会扰动执行 |
| 计时外工作 | 特征/决策准备、scheduler D2H/提交、observer enqueue/write；仍影响服务性能 |
| `committed_tokens` | 停止处理后 `output_ids_through_stop` 长度的前后增量，不统计丢弃后缀 |
| 保留 draft 数 | 每请求 `min(raw_accepted, retained_delta)` 再相加；保留原始接受数供核对 |
| 计划 padded batch | 动作前选定；本轮实际 target 路径不匹配时排除训练行 |
| Target graph | 本轮 `can_run_cuda_graph` 加 runner `raw_bs/bs` 核对，避免读到上轮残值 |
| Draft / extend graph | 当前逐轮字段为 null，需真实 GPU 证据补充，不能由 target 命中推断 |

总耗时包括调度/提交等额外工作，所以预测的 forward 毫秒/token 不是直接的端到端优化目标
真值。同步校准的数据还可能与无同步在线运行存在系统偏差；必须用 HTTP 对照验证收益。
observer 的异步写盘不会消除主线程特征读取、JSON 序列化、锁和入队开销。记录的各段 wall
time 属于不同边界，不能简单相加当作纯 GPU 时间。

公平测量至少包含 pristine native、patched 未配置 bridge、noop、observe 四组，再比较
table/ridge；使用相同非 overlap profile、候选集合、KV 池、快照、trace、预热和 SLO。static
与 adaptive 的单/多状态图内存差异也要报告。每条件多次运行、轮换顺序、保留失败及区间估计，
详细要求见 [experiment_protocol.md](experiment_protocol.md)。

还有一项必须实测的图集合差异：`PolicyAdapter.cuda_graph_bs_for_step` 在 noop/observe
中委托上游的按深度裁剪逻辑；collect/table/ridge 则为 1、3、5 的每个候选预建全部共同配置
的 capture buckets。这是为了让受控模式中的动作都有可用状态，并不是测得的性能优化。
即使候选集合和 profile 相同，也不能据此认定实际 captured graph 集与图显存相同；需要
记录并比较每个候选的实际捕获 batch、各阶段图状态和内存，把差异写进对照解释。

## 8. 模型支持域与当前限制

模型检查 kind、六维特征版本、数值、动作支持域和 fixture 来源，但不会自动证明部署所用
模型 commit、GPU 或 attention backend 与训练完全匹配。合并文件保留这些来源声明；载入
模型前仍须与当前 launch 核对。`execution_profile` 是初始化阶段的已解析配置快照，部分
runner 字段尚未完成分配；它不是实际 kernel dispatch 或完整图捕获报告。

支持域按动作、active/padded batch 和 history missing 分组。B=1 smoke 数据不足以支持
B=2/4/8；上下文/接受历史越界、样本不足、经验不确定性过高或预测异常都会触发固定深度
回退。回退深度和切换罚项须在 validation 上选定；默认值没有被证明最优。

`recent_accept` 是先前停止后保留 draft 数的每请求平均 EMA，按 active batch size 聚合，
不是接受率，也不是每请求独立历史。固定 step 校准与在线混合动作产生不同历史分布；正式
验证要查看域外比例和回退，不能仅凭离线预测误差宣称策略会选出最优动作。模型仍标记
`feature_history_verified=false`、`performance_claims_allowed=false`。

## 9. 关闭、失败与恢复

`engine launch` 终端按一次 Ctrl-C 后，启动器先向自己创建的 SGLang 主进程发送 SIGTERM，
同时继续读取日志。上游 drain 请求并向 scheduler 发送 `ShutdownReq`，scheduler 退出循环
进入本补丁的 `finally`，显式 close observer，再执行原生资源清理。源码依据为
[tokenizer_manager.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/tokenizer_manager.py)
与 [scheduler.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler.py)。

上游在发送 ShutdownReq 后给 scheduler 15 秒退出窗口，observer 单次 close 最多等待
10 秒；启动器还会记录超时强制终止和日志是否读完。直接启动 SGLang 时应向 HTTP/tokenizer
主进程发送 SIGTERM；直接终止 scheduler 或整个进程组可能绕过这条路径。该固定版本没有
用于此流程的 `/shutdown` HTTP endpoint。

关闭后同时检查 launch 退出记录与 `capture audit`。丢失、writer 错误、未关闭、部分 JSONL、
不匹配计数都不能当作完整采集。`eligible_for_training` 只允许结构有效的完整观察子集，
不保证覆盖无偏、GPU 计时正确或采样正确。不要修改原始 capture 来强行获得 valid；修复
触发原因，在新目录重跑。

需要恢复上游时，停止服务后执行：

```bash
python3 -m specpilot engine patch revert
python3 -m specpilot engine patch revert --write
python3 -m specpilot engine patch inspect
```

这一流程恢复固定上游源码，保留备份与运行证据。只有经过真实硬件测量的结果才能进入性能
结论；fixture、CPU stub、文件审计和代码已连接到 worker 都不能代替这一步。
