# SGLang v0.5.22 集成与验证边界

## 版本与验证范围

本项目的命令生成和 API 检查绑定 **SGLang v0.5.22**。默认目标模型为
`meta-llama/Llama-3.1-8B-Instruct`，草稿模型为
`lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge`。
`model_revision` 和 `draft_model_revision` 暂时为 `null`，表示尚未冻结模型快照；
首次本地下载后应填入实际模型 commit SHA，并在全部对照实验中保持一致。包版本固定不等于模型快照固定。

v0.2 已实现显式 worker bridge、异步 observer 和已关闭采集审计，软件验证覆盖固定源码
变换、真实源码 hook 的 CPU 执行与 CLI 链路。当前机器的实际环境与测试结果见
[reports](../reports/README.md)。**尚未完成 RTX 5090 模型启动、CUDA graph 捕获、在线策略
GPU 正确性或吞吐提升验证。**

| 能力 | 当前行为 | 验证边界 |
|---|---|---|
| 环境诊断 | 检查当前执行机、可选 nvidia-smi、隔离进程探测 PyTorch | 不把云端机器等同于用户的 5090 |
| Target-only | 生成不包含投机参数的 SGLang 命令 | 须在 GPU 主机上验证启动 |
| Static EAGLE3 | 生成 step=1/3/5 的命令；draft tokens=step+1 | 须测试输出正确性和显存 |
| Native adaptive | 未配置 bridge 时启动 SGLang 原生 acceptance EMA 策略 | 单凭 HTTP 模式字段不能证明每轮动作 |
| HTTP smoke | 查询 `/server_info`，真实发出一次短文本补全 | 不是性能测试或逐 token 正确性证明 |
| 显式 bridge | 固定源码补丁接入 collect/table/ridge，noop/observe 保留原生选择 | 状态与生命周期有 CPU 证据；GPU 采样和图行为待验收 |
| Round observer | 预热后开启单次窗口，记录完整 forward 与停止处理后的提交量 | 同步校准存在扰动；无计时模式不生成耗时标签 |
| Capture audit / merge | 检查关闭状态、计数、来源与 split，形成训练输入 | 不能独立认证 GPU 或计时边界 |

## 5090 启动配置

`configs/engine_5090_smoke.json` 是第一步的较小配置：单请求、2048 总上下文、
最多 1024 输入 token、256 输出 token、单个 decode graph batch=1、KV 池 token 上限 4096。
建议依次验证 target-only、static step=3、native adaptive，再进入主实验配置。

`configs/engine_5090.json` 使用 4096 总上下文、最多 3072 输入 token、512 输出 token、
最大在运行请求数 8、decode graph batches `[1, 2, 4, 8]`、KV 池 token 上限 16384。
这些是保守的起始设置，实际显存适配需要在目标机器上验证。

两种配置都使用 BF16 权重和 KV、TP=1、topk=1、候选深度 `[1, 3, 5]`、
初始深度 3、`mem_fraction_static=0.7`，并关闭 prefill graph，只对 decode 捕获。
静态内存比例不是“显卡只使用 70% 显存”的承诺：工作区、CUDA graph、动态分配和其他进程
也可能占用显存。须以启动日志和显存采样为准。

bridge 专用配置 `engine_5090_bridge_smoke.json`、`engine_5090_bridge.json` 分别沿用以上
smoke / 主配置的容量设置，并显式关闭 scheduler overlap。所有 bridge 对照都使用同一个
非 overlap 配置；不要把原配置的默认 overlap 与新配置的非 overlap 差异算成策略收益。

最大运行请求数和总 KV 容量是两个限制。`8 × (3072 + 512)=28672` 超过主配置的
16384 token 池，所以最大输入长度时不能把 8 个请求都视为能够同时保持完整 KV 的固定 batch。
HTTP 可以提交这些请求，调度器可能排队/回收；这不等于完成了固定 resident batch=8 的实验。
`validate_request_budget()` 可在完成 tokenizer 编码后校验实际 token 数和指定的常驻 batch。

## Python 接口

```python
import json
import shlex
from specpilot.environment import diagnose
from specpilot.integrations.sglang import (
    build_launch_command, load_engine_config, probe_installed_api,
    smoke_http, validate_request_budget,
)

print(json.dumps(diagnose(), indent=2))
print(json.dumps(probe_installed_api(), indent=2))

profile = "configs/engine_5090_smoke.json"
argv = build_launch_command(profile, mode="target")
print(shlex.join(argv))  # 只显示命令，不执行

fixed = build_launch_command(profile, mode="static", step=3)
native = build_launch_command(profile, mode="adaptive")
config = load_engine_config(profile)
validate_request_budget(config, input_tokens=512, output_tokens=128, batch_size=1)

# 在自己的 GPU 机器上启动服务之后执行：
result = smoke_http("http://127.0.0.1:30000", model="specpilot-8b")
print(json.dumps(result, indent=2, ensure_ascii=False))
assert result["ok"], result["errors"]
```

实际运行建议使用 `engine launch`，以保存日志、配置快照并完成正常退出握手；切换模式需先
停止前一个同端口/同 GPU 服务。命令生成不会安装依赖、接受模型许可、下载权重或执行 shell
字符串。自定义 Python 调用如使用 `subprocess.run(argv, shell=False)`，需自行管理退出和日志；
完整 CLI 操作见根目录 README 与 [worker bridge 指南](worker_bridge.md)。

`SPECPILOT_API_KEY` 环境变量可为 HTTP smoke 的请求提供 Bearer 密钥。报告只复制模型、
投机参数、上下文和显存设置的字段白名单，不复制完整服务配置或密钥。
`ok=true` 表示 server info 查询及一次补全的 HTTP/基本结构通过；报告还单独记录
`version_matches_reference`、`observed_mode`、`runtime_config`，须检查其符合预期。
`observed_mode="adaptive_engine_policy_unattested"` 表示 HTTP 暴露了 adaptive 参数，但不能
证明具体策略。bridge 复用相同参数与状态控制器，table/ridge 也可能得到这个值。确认自定义策略需查看
launch 的 `bridge_mode`、capture provenance、`bridge_ready` 和逐轮 decision/executed step；
这些运行声明还需与 GPU 验收结合。

## 与 v0.5.22 对齐的具体接口

该版本的 graph 参数已分阶段。生成器使用：

```text
--cuda-graph-backend-decode full
--cuda-graph-backend-prefill disabled
--cuda-graph-max-bs-decode 8
--cuda-graph-bs-decode 1 2 4 8
```

不使用旧教程中的 `--cuda-graph-bs` 和 `--cuda-graph-max-bs`。若为了排查 graph 问题
设 `cuda_graph_backend="disabled"`，需同时设 `cuda_graph_bs=[]`、`cuda_graph_max_bs=0`。

原生 adaptive 的额外参数为：

```text
--speculative-algorithm EAGLE3
--speculative-eagle-topk 1
--speculative-num-steps 3
--speculative-num-draft-tokens 4
--speculative-adaptive
--speculative-adaptive-config /absolute/path/to/adaptive_5090.json
```

JSON 中所有 batch slot 均使用相同候选集合。SGLang 当前源码也支持零深度等其他候选；
本项目主动限定 `[1, 3, 5]` 以控制 graph 状态数量并保持实验 action space 一致。
配置校验拒绝 bool 冒充整数、非有限数、重复 JSON 键、未知字段以及上下文越界。
启动深度 3 对应 4 个 draft token 槽；该版本的 adaptive 容量接口另外按候选最大值
`max([1, 3, 5]) + 1 = 6` 计算运行时缓冲区需求，因此初始状态大小和最大状态容量不同。
这也是 adaptive 的多状态显存开销必须在 GPU 上单独观测的原因。

## 已实现的显式策略桥

`AdaptiveSpecPolicy` 的协议有五个成员：`candidate_steps`、`set_cuda_graph_bs`、
`get_steps_for_batch`、`on_verify_complete`、`cuda_graph_bs_for_step`。
`probe_installed_api()` 用 AST 检查安装目录中的成员名称与参数签名，并检查新 graph 字段；
它不会导入 torch/sglang 或执行 GPU kernel。

`AdaptiveController` 为候选深度建立 runtime state，每个 state 的 draft tokens 为
`steps + 1`。固定上游 worker 直接构造 `AdaptiveSpeculativeParams`；本项目通过两个经过
哈希校验的源码文件增加显式工厂与生命周期 hook。工厂在原生 controller 已存在、候选状态
构建之前安装 `PolicyAdapter`，状态分配和激活仍交给原生 controller。
对应源码为 [adaptive_runtime_state.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/adaptive_runtime_state.py)
与 [eagle_worker_v2.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/eagle_worker_v2.py)。

`engine launch --mode adaptive --bridge-config ...` 才启用该入口。启动器清除继承环境中的
`SPECPILOT_BRIDGE_CONFIG`，再按显式参数设置，避免上一次实验改变基线。未启用时不导入
SpecPilot runtime；已打补丁的 wrapper 仍有额外 Python 转发，必须单独量化。

| 位置 | 数据与动作 |
|---|---|
| Worker forward 前 | 检查采集窗口；读取动作前 batch/context/历史；选择已建深度 |
| 原始完整 forward | 原生激活 state，再执行 draft、verify、draft extend |
| Worker forward 返回后 | 完成同步计时；保存本轮实际 step 与 target graph bucket |
| Scheduler decode processor 返回后 | 读取 `output_ids_through_stop` 增量，形成 EOS-aware 提交计数 |
| Scheduler 进程 `finally` | 显式关闭 observer，随后继续原生资源清理 |

原生 `on_verify_complete_cpu` 发生在 scheduler 停止处理之前；`on_publish` 位于 verify 后、
draft extend 前。两者均不能单独承担完整轮结束或最终保留 token 计数。
补丁保留原始 forward 函数体、sampler 和 KV 算法；源码 AST 验证并不代替 GPU 输出验证。
出处见 [batch_result_processor.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler_components/batch_result_processor.py)
与 [schedule_batch.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/schedule_batch.py)。

### 支持范围与检查

首个 bridge 限定一张 CUDA 卡、BF16、TP/PP/DP 及 attention/context parallel 维度均为 1、
单节点、`num_continuous_decode_steps=1`、关闭 overlap、EAGLE3 topk=1、原生 adaptive 状态
完整覆盖 `[1, 3, 5]`、不使用 block verification。正式请求为纯文本贪心，不包含 grammar、
beam、multimodal/input embeds、LoRA 或 session。prefill/idle/mixed extend 不产生 decode round。

上游把 `temperature=0` 归一化为 `temperature=1.0, top_k=1`，所以 runtime 的贪心检查使用
`top_k==1`，不能要求处理后的 temperature 仍为零。出处：
[sampling_params.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/sampling/sampling_params.py)。

工厂读取已解析的 `get_model()`、`get_spec()`、`get_parallel()`、`get_schedule()` 和
`get_device()`；检查实际源码补丁为 `applied`，并拒绝 target/draft dummy 权重或启用模拟
acceptance 的配置。`SIMULATE_ACC_LEN` 来自已经导入的
`sglang.srt.speculative.spec_utils`，不只检查后来可能改变的环境变量。
出处：[model fields](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/fields/model.py)、
[spec_utils.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/spec_utils.py)。

### 安装与恢复

停止服务后运行 `engine patch inspect`，确认 clean；`engine patch apply` 默认 dry run，
只有 `--write` 才替换文件。`engine patch revert --write` 恢复逐字节的固定上游源码；未知
修改不覆盖，受支持的 clean/applied 混合状态可恢复。工具保留备份和操作 manifest。
两个文件的上游 Git blob SHA、原始/修改后 SHA256 以及完整 diff 见 [patches](../patches/README.md)。

正常退出依赖 HTTP/tokenizer 主进程的 SIGTERM → `ShutdownReq` → scheduler `finally`；
不能仅依赖子进程 `atexit`。`engine launch` 会保留退出方法、超时强制终止标记与日志读取状态。
上游退出链见 [tokenizer_manager.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/tokenizer_manager.py)
与 [scheduler.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler.py)。

计时扰动、模型兼容性、采集窗口和可执行命令集中在 [worker_bridge.md](worker_bridge.md)。

## 显存估算解释

完整注意力 KV 公式为：

`2 × batch × (input_tokens + output_tokens) × layers × kv_heads × head_dim × dtype_bytes`。

以 Llama-3.1-8B 的 32 层、8 KV heads、head_dim=128、BF16 为例，每 token 的目标 KV 为
128 KiB。仅 B=16、8192 输入+512 输出的目标 KV 就约 17 GiB，再加约 14.96 GiB 目标权重，
还未包括草稿、graph、工作区；因此不能把该配置作为 32GB 5090 的默认实验。

`estimate_memory()` 默认将草稿权重、草稿 KV、CUDA graph 和工作区保留为未知。
未知项存在时不返回“保证装得下”；即使全部补齐也只是估计。实际 SGLang 会预分配 KV 池，
应区分公式中的活跃请求 KV 与 `nvidia-smi` 看到的分配显存。

## 固定来源

所有接口说明对应以下固定 tag 的上游源码；部署前同时记录安装 wheel/container digest。

- [v0.5.22 release](https://github.com/sgl-project/sglang/releases/tag/v0.5.22)
- [CLI graph fields](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/fields/exec_.py)
- [CLI speculative fields](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/fields/spec.py)
- [Adaptive runtime protocol](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/adaptive_runtime_state.py)
- [Native adaptive policy](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/adaptive_spec_params.py)
- [Adaptive 参数解析](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/speculative_hook.py)
- [Speculative 容量接口](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/spec_info.py)
- [EAGLE worker v2](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/eagle_worker_v2.py)
- [Scheduler 生命周期](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler.py)
- [最终提交与停止处理](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler_components/batch_result_processor.py)
- [HTTP server endpoints](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/entrypoints/http_server.py)
- [Llama-3.1-8B model config](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/config.json)
- [SpecForge draft model](https://huggingface.co/lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge)
