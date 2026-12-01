# 正式实验：准备、校准、选参、冻结与测试

v0.5 提供完整阶段命令，复用现有 SGLang launcher 和实际子进程监督。它不创建付费机器、
安装依赖、下载模型权重或自动更改 SGLang 源码。正式执行需要用户已准备好的单卡 Linux 主机。

本次云端完成了软件流程验收；没有执行 SGLang 模型。默认 GSM8K 源文件已实际下载并核对，
但目标 Llama tokenizer 的固定版本返回 HTTP 401，正式 token 化数据仍需授权资产。
详见 [数据准备](dataset_preparation.md) 和 [实际报告](../reports/README.md)。

现已有独立的 [公开 Qwen3 配置](public_qwen3_profile.md)，其固定 tokenizer 下载和 7,473 条
正式数据准备已实际完成。选择该路线时使用 `configs/experiment_5090_qwen3.json` 和发布包中的
`data/gsm8k-qwen3-prepared`。两条路线的成本模型和实验结果不能混用。

## 1. 准备数据与两个源代码环境

正式数据入口使用 [dataset_gsm8k.json](../configs/dataset_gsm8k.json)。它固定数据源、许可证、
target/draft revision、tokenizer 文件和软件版本。先取得有权限访问的目标 tokenizer 文件，
按配置放在 `assets/llama-3.1-8b-tokenizer/`，然后执行：

```bash
python3 -m pip install -e '.[learning,data]'
python3 -m specpilot dataset fetch \
  --config configs/dataset_gsm8k.json --output data/gsm8k-source
python3 -m specpilot dataset prepare \
  --config data/gsm8k-source/prepare.json --output data/gsm8k-prepared
python3 -m specpilot dataset check --dataset data/gsm8k-prepared
```

`dataset fetch` 只下载配置中的公开源数据。`prepare` 只加载哈希核对过的本地 tokenizer，
不隐式下载、不接受模型许可证、不使用镜像代替目标 tokenizer。输出实际 token 数与每个 split
的长度桶数量，超预算记录保留为 exclusions。数字模板与近重复分组是明确的词法规则，
不能当成已证明消除了所有语义重复。

正式对照同时需要两个 Python 环境，它们应有相同 Python、PyTorch、CUDA、SGLang 0.5.22
和 tokenizer 依赖，唯一计划中的源码差异是 SpecPilot 的受控补丁：

| 环境 | 使用的组 | 准入要求 |
| --- | --- | --- |
| Pristine | target、static 1/3/5、native 候选与最终 pristine native | `engine patch inspect` 报告 `clean` |
| Patched | collect、patched native、noop、observe、table、ridge | 报告 `applied`，补丁文件哈希完全匹配 |

在每个环境安装同一份 SpecPilot。目标/草稿模型可使用同一个已授权的模型缓存，两个环境
无需同时启动服务。按照 [cloud_gpu.md](cloud_gpu.md) 完成基本 GPU 准入与 smoke 后，显式
检查两个解释器。补丁安装仍使用原有的明确写入命令：

```bash
.venv-pristine/bin/python -m specpilot engine patch inspect
.venv-patched/bin/python -m specpilot engine patch inspect
.venv-patched/bin/python -m specpilot engine patch apply --write
```

只有在用户有意修改 patched 环境时执行最后一条。实验编排会拒绝不符的 source state，
不会为了运行下一个组而临时 patch/revert 同一个安装。模型下载与实际 Blackwell kernel/graph
兼容性仍需 GPU 主机验证，不能由两个环境的版本字符串证明。

## 2. 冻结实验规格

默认 [experiment_5090.json](../configs/experiment_5090.json) 使用相同的非 overlap、BF16、
TP=1 主 profile。填写实际 pristine/patched Python 路径；带 `/` 的相对解释器路径按规格文件
目录解析并在计划里固定。共享 profile 中空的 model revision 会从已校验 dataset 的模型锁
补齐；已有非空但不同的 revision 会失败。

默认规格是一个有限的功能与方法学实验矩阵：

| 项目 | 默认值 |
| --- | --- |
| 到达过程 | steady、step、burst；基准 0.5 请求/秒，step 后半段为 3 倍 |
| 输入长度桶 | 1–128、129–256 个实际目标 token |
| HTTP client workers | steady 为 1，step/burst 为 4 |
| 输出预算 | 每请求最多 128 token，temperature=0 |
| SLO | planned TTFT ≤ 2 秒；可见内容间隔/结束停顿 ≤ 0.2 秒 |
| 每次测量 | 32 个请求；另有 8 个同类请求预热和 1 个短 smoke |
| 独立重复 | validation/test 每条件每组 3 次，每次独立启动服务 |
| Native 预声明候选 | default、responsive、conservative；尚未证明哪一个更好 |

prepare 会检查每个 split 和每个桶是否有足够不重复 prompt。当前未获得授权 tokenizer，
因此不能声称这两个默认桶实际都满足 32 条；应以 `dataset check` 为准。只有在准备计划前
才能调整桶、负载、SLO、请求数或候选。短数学请求不能支持 2K/4K 长上下文或通用聊天结论。

默认 6 个条件对应 **36 个校准作业、162 个验证作业、180 个测试作业，共 378 次服务运行**。
这不是一个几分钟的 smoke。首次正式执行可用 `--max-jobs` 分段运行，真实用时由模型加载、
请求耗时与排队决定。client workers 是 HTTP 并发限制，不是已证明的 resident GPU batch。

```bash
python3 -m specpilot experiment prepare \
  --spec configs/experiment_5090.json --output runs/formal-01
python3 -m specpilot experiment status --plan runs/formal-01
python3 -m specpilot experiment preflight --plan runs/formal-01
```

`experiment preflight` 在临时目录复用正式 job 的检查，提前检查 pristine native 和 patched
collect 两套环境，并比较报告的 Python/PyTorch/CUDA、tokenizer 与 GPU 属性。它不启动引擎、
不改写计划或日志，fixture 计划直接阻塞；模型访问、显存容纳和 kernel/graph 仍需真实启动。
每个实际作业继续执行自己的预检，先前的 ready 结果不能跳过运行时检查。

计划保存完整 train/val/test trace、dataset manifest、engine/候选设置、输入 SHA256 和每个
阶段的运行顺序。每个条件/重复内，各组重放完全相同的 trace；重复之间使用固定种子产生
不同 trace。模式从种子决定的排列开始循环轮换，条件顺序也随重复轮换，避免固定顺序与重复
周期重合。所有组使用同一 SLO、超时和 token 预算。

## 3. 校准与拟合

```bash
python3 -m specpilot experiment run --plan runs/formal-01 --stage calibration
python3 -m specpilot experiment fit --plan runs/formal-01
```

校准对 train/val 的各条件分别运行 collect 1/3/5，使用 `cuda_sync` 完整轮标签；capture
保持暂停直到预热完成。所有计划作业都必须通过关闭后审计，才能合并并拟合 table/ridge。
训练只使用 train 行，val 行用于已执行动作的预测误差评估，任何 test 行都会拒绝。

拟合产物继承审计 sidecar 的运行环境指纹。real 模型必须具有 `bound` 状态；裸 JSONL 或旧
无绑定模型只能用于离线分析。启动时检查已知配置，worker 构造时核对实际探测的 GPU 属性、
模型 revision、torch/CUDA、attention backend、graph、精度与补丁身份。`cuda_sync` 校准允许
转为 `timing=none` 服务，但这不证明同步校准可以直接预测真实服务加速。
绑定规则见 [environment_binding.md](environment_binding.md)。

开始验证后不能重新拟合，拟合后不能往原计划追加校准。需要改变数据或校准配置时，建立一个
新计划，保留原计划及其失败证据。

## 4. 验证、选择与冻结

```bash
python3 -m specpilot experiment run --plan runs/formal-01 --stage validation
python3 -m specpilot experiment compare --plan runs/formal-01 \
  --stage validation --output runs/validation-comparison.html
python3 -m specpilot experiment freeze --plan runs/formal-01
```

验证组包括 target、static 1/3/5、三个 native 候选、table 和 ridge。每条件至少 3 次完整运行，
环境/trace/SLO 必须匹配，全部组还要通过与 target 的贪心 HTTP 文本及 usage 一致性检查。
冻结按各条件等权的 mean goodput 分别选择一个全局 static 与一个 native 候选。完全相等时
按预先声明的 label 顺序选择，并记录所有并列项，不把并列决定写成已证明的最优。

策略的支持度、驻留与切换控制参数在 prepare 时预声明；本轮未实现事后挑选策略参数。
`freeze.json` 记录分数、候选、SLO、模型及验证证据哈希，`freeze.lock.json` 固定该选择。
若验证某次已开始正式测量并失败，后续单独重试不能把该失败从统计清单中删除，也不能再冻结
出一个看似完整无失败的验证矩阵。需要诊断后以新的完整计划复验。

## 5. 最终测试和报告

```bash
python3 -m specpilot experiment run --plan runs/formal-01 --stage test
python3 -m specpilot experiment collect --plan runs/formal-01 --output runs/final-report-01
```

test 在完整 freeze 通过后才能启动。它包含 target、static 1/3/5、已选择的 pristine native、
相同 native 配置的 patched native/noop/observe，以及 table/ridge。校准数据、模型与选择文件
在每个作业边界重新核对；不在 test 更新模型或按测试条件重新选择最佳 static。

collect 保存逐请求贪心一致性、全部 attempt 历史，以及分别对 target、**验证集选出的 static**、
**验证集选出的 pristine native** 的 JSON 和自包含 HTML 报告。可单独生成指定基线报告：

```bash
python3 -m specpilot experiment compare --plan runs/formal-01 --stage test \
  --baseline best_static --output runs/against-best-static.html
```

置信区间以完整、独立、配对的 run 为 bootstrap 单位，不把同一运行中的请求当作独立重复。
至少 3 对有效运行且所有计划 pair 的指标覆盖完整才提供区间；3 次重复仍是探索性证据，
32 请求/次不能建立稳定 P99 改善。缺少可信 token usage 时 tokens/s 为 null。失败、缺失或
有正式测量的历史重试均保留，缺少配对会关闭相应 CI。详见 [统计口径](statistical_comparison.md)。

## 6. 暂停、恢复与证据

```bash
python3 -m specpilot experiment run --plan runs/formal-01 --stage calibration --max-jobs 3
python3 -m specpilot experiment status --plan runs/formal-01
python3 -m specpilot experiment run --plan runs/formal-01 --stage calibration --retry-failed
```

每次尝试保存到新目录，原始失败不会被覆盖。恢复时只跳过经过完整证据核对的成功作业。
已测量的失败仍进入验证/test 比较清单；仅在预检或正式测量之前失败的尝试只进入 attempt
历史。阶段未全部完成时 `experiment run` 返回非零，包括通过 `--max-jobs` 主动分段的情况。
同一个计划以文件锁限制并发启动，已有 endpoint 被占用会拒绝连接到未知进程。

job 自身哈希有效还不够：恢复和汇总时会重新核对其 mode、step、bridge、trace、模型、候选
与执行契约是否对应计划中的组，防止一个内部自洽的任务被误标为另一个对照。

文件哈希检查发现意外修改和证据替换；它不独立证明文件来源、物理 GPU 身份或真实 kernel
调度。当前运行器只验证部分启动字段和受控进程 HTTP 生命周期；仍应保存 driver、显存、graph
捕获与引擎日志，并完成真实 GPU 行为检查。软件 fixture 永远不能成为硬件收益证据。

## 7. 当前云端可复现的软件验收

```bash
python3 scripts/validate.py
python3 scripts/validate_cli.py
python3 scripts/validate_cloud.py
python3 scripts/validate_experiment.py
python3 scripts/validate_package.py
```

`validate_experiment.py` 只替换实际 GPU job 执行边界，使用明确的 CPU fixture 写出 request 与
capture 文件，其余准备、审计、真实拟合、配对统计、选择冻结、测试及汇总均调用正式 API。
随后单独调用真实 preflight/run，确认 fixture formal job 在引擎启动前被阻止。报告会明确记录
该边界；校准耗时与模拟策略分数不能用于简历中的加速数字。
