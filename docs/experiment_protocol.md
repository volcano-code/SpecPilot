# 实验口径与验收

## 目标与对照

目标是在相同单卡、模型快照、精度、图候选和负载条件下，检验成本感知的深度选择是否改善
端到端服务表现。v0.2 已实现 worker 策略桥和完整采集到训练的软件链路，还没有真实 GPU
证据证明该改善。软件测试结果见 [reports](../reports/README.md)。

必须保留 target-only、validation 上选出的最佳 static、使用相同特征/数据的查表、调优后的
SGLang native adaptive 和 ridge。控制 observer 开销还需要下表中的完整链路。所有 bridge
组及其原生对照都使用同一份 `engine_5090_bridge_smoke.json` 或 `engine_5090_bridge.json`，
保持非 overlap。原配置的 overlap 服务可以单独报告，但不能与非 overlap 策略差异混为一谈。

| 对照 | 源码 / bridge 配置 | 用途 |
|---|---|---|
| Pristine native | 恢复到固定上游哈希；无 bridge | 原生非 overlap 基线 |
| Patched native | 补丁已应用；不传 `--bridge-config` | 与 pristine 之差包含 wrapper/属性检查开销 |
| Noop | `bridge_noop.json`，`timing=none` | 原生策略，跳过逐轮特征与记录；观察 bridge 基础路径 |
| Observe | `bridge_observe.json`，`timing=none` | 原生策略，加真实特征/提交审计与异步记录 |
| Table / ridge | 对应配置，`timing=none` | 比较成本策略的实际动作与端到端服务表现 |
| Collect s1/s3/s5 | 对应固定深度配置，`timing=cuda_sync` | 生成校准标签；不作为未扰动的服务性能结果 |

static 1/3/5 仍需分别运行。static 只持有相应深度，而 adaptive/受控 bridge 预建多套状态；
报告图显存与容量差异，不能声称只改变了选择算法。分发的 adaptive 配置每个 batch slot
均允许 `[1, 3, 5]`；collect/table/ridge 对全部候选使用完整 capture batch 集，noop/observe
保持上游 graph 路由。更改候选或 batch slot 后必须重新核对实际图集合与内存预算。

static 的最优深度与所有阈值在校准/验证阶段确定，不能看完测试负载后逐条选择最优动作。
未来如果使用穷举对照构造近似 oracle，要明确同一状态无法在持续变化的 live batch 中自然
得到全部动作真值，不能用离线预测结果冒充 oracle。

## 单卡实验顺序

1. 在同一环境记录 driver、torch/CUDA、SGLang、模型 SHA、attention backend 和 graph 配置。
2. 先执行 smoke preset 的 target、static step=3、native adaptive。检查服务模式、响应与 OOM。
3. 在没有 profiler/observer 的条件下完成小规模贪心文本一致性检查。
4. 用真实 tokenizer 构造受控长度；smoke 从 512 输入、B=1 起步，通过主配置准入后再测 2K 与更多 batch。
5. 单独预热到模型、kernel 和 graph 已准备好；bridge 保持暂停，预热结束后 `capture start`，再提交正式 trace。
6. 同一 trace 在各模式间重放，轮换模式次序，每条件至少 3 次独立运行。
7. 最后才扩大到 4K/8K 或更高并发；把 OOM、排队和达不到的 resident batch 保留在容量结论中。

一次只有一个模型服务占用这张卡。先停止自己启动的旧服务，再换模式；不同服务同时驻留会
混入显存与调度竞争。主 preset 的 max-running-requests=8 不保证长上下文 resident B=8。

## 到达过程与计时

压测工具先固定每条请求的 `arrival_s`，不根据上一条请求完成时间补发。线程池限制 HTTP
传输并发，但不改变计划到达；客户端等待造成的延迟被记录，超时也从计划到达计算。

| 指标 | 定义 |
|---|---|
| planned TTFT / `ttft_s` | 计划到达至第一个非空内容事件 |
| HTTP TTFT / `server_ttft_s` | HTTP 尝试开始至第一个内容事件；包括连接和网络，不是引擎内部计时 |
| E2E / `e2e_s` | 计划到达至完整流结束或观察到失败 |
| `client_lag_s` | 实际 HTTP 开始晚于计划到达的时间 |
| `max_content_gap_s` | 连续非空内容事件之间最长间隔 |
| `final_stall_s` | 最后一个内容事件至流结束/失败 |
| `goodput_rps` | 同时满足 TTFT 与 max(content gap, final stall) SLO 的完整请求数 / 整次运行时长 |
| `slo_attainment_offered` | 达标的完整请求数 / 全部计划请求数，含失败和缺失 |
| `output_tokens_per_s` | 所有完整请求均有可信 token 计数时，输出总 token / 整次运行时长；否则为 null |

整次时长包含客户端调度与尾部 drain，是有限 trace 指标，不直接等同于稳定饱和容量。
HTTP 流式内容块可能一次包含多个 token。当前工具记录真实接收块与间隔，不把块时间均匀
摊给 token。因此这些内容间隔应称为用户可见流式停顿，不能改名为 GPU inter-token latency。

请求只有拿到非空 finish reason 与 `[DONE]` 才标记完整。finish 后的 usage-only 事件仍被读取。
缺少 usage 时不使用字符数补齐 token 计数。所有失败计入 offered 分母；有部分时间戳的失败
仍进入相应的 all-observed 分布，completed 分布另列。只有少数样本时，P99 仅作为描述统计。

## 分割、调参和重复

v0.4 的 `dataset prepare` 按 prompt/trajectory、规范化文本、数字模板和词法近重复连通组
分割，train/val/test 互斥；算法边界与授权 tokenizer 要求见 [数据准备](dataset_preparation.md)。
这不等于对全部语义重复的证明。多种到达率/phase shift 可以复用同一测试 split 的 trace；不得在训练
中出现同一提示词的另一条轨迹。

HTTP trace 检查使用原始文本 SHA256；worker round 检查使用固定 tokenizer 下的 token ID
散列。两者不能直接当成可连接的同一种 ID。每个 bridge 服务进程只设定一个 split 和一个
采集窗口；启动后的自动 warmup 和有意 smoke 在窗口外执行，避免相同固定提示词被标成
train/val/test 后重复进入合并数据。`capture start` 在下一次 decode 生效，并重置 SpecPilot
特征历史；正式 trace 在标记写入后才开始提交。上游自动 warmup 请求确实执行生成，出处为
[http_server.py](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/entrypoints/http_server.py)。

至少包含 steady、step 与 burst，跨上下文长度和并发区间报告结果。正式结论需要逐次运行
的指标和区间估计；v0.4 新增配对 run bootstrap 与完整计划覆盖检查，见
[统计比较](statistical_comparison.md)。单次 HTML 仍只提供描述统计；3 次独立重复与少量请求
也不能据此声称稳定 P99 提升。每个 SLO 在调参之前固定；不能为某策略单独放宽。

## Observer 的已定义口径与硬件准入

| 问题 | v0.2 实现与剩余验证 |
|---|---|
| 轮何时结束 | worker 的原始完整 forward 返回，包含 draft extend；校准以 CUDA 同步后的主机 wall time 计时 |
| 计时排除什么 | 动作前特征/决策、scheduler D2H/提交、observer enqueue/write；仍须用 HTTP 衡量这些开销 |
| overlap 如何归属 | 当前 bridge 拒绝 overlap；不提供重叠设备工作的归属证明 |
| 特征何时读取 | context、计划 padded batch、历史在动作前读取；实际 target bucket 不符时排除训练行 |
| token 如何计数 | scheduler 完成 EOS/stop/长度处理后的 `output_ids_through_stop` 增量；保留原始接受数供复核 |
| graph 能确认到哪一层 | 保存 target graph/bucket；draft 与 draft extend 独立图路径仍需 GPU 日志/分析工具核对 |
| observer 如何退出 | 主进程 SIGTERM 排空请求后触发 scheduler `finally` 的显式 close；队列/关闭结果进入审计 |

这些边界有固定源码和 CPU 测试支持，仍需在 5090 上核对 kernel 时间、真实图状态、停止边界
和观察器扰动。`cuda_sync` 会改变执行节奏，不应直接从校准 round 的毫秒/token 推断未同步
服务吞吐。设备事件也不能在未处理相邻工作归属时自动等于完整 round。

队列不阻塞入队不表示没有开销：特征读取可能产生 D2H，同步、prompt hash、校验、JSON
序列化、锁与文件写入都需测量。保留 `producer_before_ms`、`decision_ms`、observer producer/
write/flush 时间、dropped/error 计数，并以匹配的 native → patched → noop → observe 端到端
结果给出整体影响；不要把这些重叠或不同口径的主机时间相加当作 GPU 时间。

每次正式服务结束后运行 `capture audit`，并保留 audit 报告。`valid` 只确认文件结构和关闭
账目；`eligible_for_training` 允许完整观察子集，`full_round_coverage` 和排除率须同时报告。
无计时组没有训练行是预期行为，不能为方便拟合填充 0 或合成耗时。只有审计通过的真实观察
才进入推荐的 merge/fit 工作流；HTTP 日志与 fixture 不提供真实完整 round 标签。

## 模型与策略结果的解释

table/ridge 使用同一 train 数据与特征，只在实际执行过的动作上评估预测误差。支持域按
depth、active/padded batch、history missing 分组；B=1 smoke 训练不会自动覆盖主配置的
B=2/4/8。固定深度训练产生的历史与在线切换的历史可能不同，须在独立 validation 的采集
结果中查看回退率、动作分布和域外比例，不能把动作前因果顺序当作消除分布偏移的证明。

v0.4 的模型 JSON 继承审计合并的环境身份，启动前核对模型 revision/精度/profile，worker 内
进一步核对探测到的 GPU 属性、torch/CUDA、attention backend、图设置、补丁与历史特征设置。
缺失或不同会阻止 real table/ridge 部署；旧/裸 JSONL 模型保留离线用途。规则见
[环境绑定](environment_binding.md)。相同 GPU 名称/属性仍不独立证明同一块物理 GPU 或文件来源。
更改受绑定条件需要重新校准；同步校准与 `timing=none` 服务之间允许的转换是显式规则。

正式编排在 validation 完整且贪心检查通过后，选择并冻结全局 static 与 native 候选；策略
阈值在 prepare 已预声明，test 不参与选参。模型/trace/freeze/实际作业身份在阶段与作业边界
核对，早先已测量的失败不能通过单独重试从比较中消失。入口见 [正式工作流](formal_experiments.md)。

## 可写入简历的证据标准

当前可以描述“实现了固定版本 SGLang 的可逆 worker 扩展、完整轮/停止后提交量观测、异步
采集与审计、流式延迟/goodput 统计、强查表及受约束成本策略，并完成 CPU 软件验证”。
只有真实运行日志支持时，才加入百分比收益、长上下文容量或线上性能结论。
上游 PR 只有实际提交/合并后才能写进贡献记录；本次没有创建外部仓库或提交上游 PR。

