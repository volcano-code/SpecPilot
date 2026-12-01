# 云端先做：准备任务与验收真实引擎

云端工作分为两个可以独立执行的部分：**CPU 环境准备、验证软件链路；接入 GPU 后运行模型验收**。
当前开发云端未发现 NVIDIA 设备或驱动，当前 Python 也没有 PyTorch 与 SGLang。因此这里可以
生成任务、校验配置、测试进程和 HTTP 协议、保存预检结果，但尚未运行真实模型，也没有 RTX 5090
性能数据。实际软件验证记录见 [reports](../reports/README.md)。

这一版增加 `cloud prepare`、`cloud preflight`、`cloud run`，以及三组对照的
`scripts/cloud_acceptance.py`。这些工具在**当前主机**执行，不申请实例、不建立 SSH 连接；需要
真实 GPU 时，在已经授权使用的云 GPU 主机或容器中运行相同命令。

## 1. 一条命令先准备三组任务

在源码根目录执行：

```bash
python3 scripts/cloud_acceptance.py \
  --prepare-only \
  --output runs/cloud-prepared-001
```

该命令使用 `configs/engine_5090_bridge_smoke.json`：单 GPU、BF16、B=1、上下文 2048、
decode graph batch `[1]`、关闭 overlap。它生成一份明确标记为 fixture 的贪心 trace，并将
**完全相同的输入字节**用于下面三组任务：

| 任务 | 引擎模式 | 用途 |
|---|---|---|
| `target` | 仅目标模型 | 保存贪心输出对照 |
| `static3` | 固定 EAGLE3 深度 3 | 验证基础投机路径与输出比较 |
| `collect3` | 原生 adaptive 状态加固定深度 3 bridge | 验证暂停采集、正式窗口、完整轮记录与关闭审计 |

三组任务保留同一服务模型别名，并加上该验收批次的唯一后缀。这样既满足现有逐请求比较的
模型身份检查，也减少误认旧服务的可能。每组仍检查当前端口、实际服务版本、模型名称及模式。

`--prepare-only` 在具有 GPU 的主机上同样不会调用引擎启动。它会执行同一 Python 环境的只读
预检，因此 `acceptance.json` 中可以同时出现 `status="prepared"` 与 `ready=false`：这表示
**任务准备成功，但当前主机不满足 GPU 运行条件**。它不是模型验收通过，`passed` 仍为 false。
三组独立的预检结果位于 `preflight/`，任务文件位于 `jobs/`。

## 2. 云 GPU 主机需要具备什么

先按 [README 的运行环境说明](../README.md#31-准备同一个运行环境) 配置 Linux、NVIDIA 驱动、
可访问 CUDA 的 PyTorch，以及固定版本 **SGLang 0.5.22**。本项目的源码补丁按该版本的文件哈希
检查；另一个版本不能通过改一个版本号来获得兼容性。

诊断、补丁、启动及验收必须使用配置中 `python_executable` 指向的**同一个 Python 环境**。
执行器还需要在同一容器命名空间中读取 `/proc` 的进程与 socket 元数据，以核对监听端口属于
自己启动的引擎或其子进程；这些信息不可见时执行会被阻止，该核对也不独立证明 GPU 执行。
若主机有多张卡，可在运行前明确选择本次使用的设备，例如：

```bash
export CUDA_VISIBLE_DEVICES=0
python3 -m specpilot doctor --require-gpu --output runs/cloud-host/doctor.json
python3 -m specpilot engine probe --output runs/cloud-host/engine_api.json
```

预检要求该 Python 只看到一张 CUDA GPU，并核对 Python、SpecPilot、SGLang 版本、启动参数 API
和所需 bridge 补丁状态。它会记录显存与 CUDA 信息；**显卡可见并不代表模型能装入显存，也不
代表 CUDA kernel 或 graph 已经运行成功**。这些条件由后续真实启动和请求验收逐步检查。

目标模型和草稿模型沿用配置中的路径。首次下载需要当前账号拥有相应模型访问许可；凭据使用
主机的环境或凭据管理方式提供，不写进任务 JSON。首次功能 smoke 可以暂时保留 revision 为
null，预检会给出提示。需要可重复对照及后续真实 capture 合并时，固定两个模型的实际 commit
SHA，并保留驱动、CUDA、镜像 digest 等环境证据。

`collect3` 还要求已安装本项目的精确源码补丁。确认相关服务已停止后执行：

```bash
python3 -m specpilot engine patch inspect
python3 -m specpilot engine patch apply
python3 -m specpilot engine patch apply --write
python3 -m specpilot engine patch inspect --output runs/cloud-host/source_patch.json
```

第一条 apply 仅检查将要进行的变换，第二条带 `--write` 才实际安装。补丁的验证、恢复方式及
pristine / patched 基线差异见 [worker bridge 指南](worker_bridge.md)。本次三组 smoke 只验收
功能链路，尚未包含完整的 pristine、patched、noop、native adaptive 和 learned policy 消融。

## 3. 在 GPU 主机上执行三组验收

保持模型和运行环境一致，使用一个新的输出目录：

```bash
python3 scripts/cloud_acceptance.py \
  --output runs/cloud-gpu-001 \
  --startup-timeout 900 \
  --request-timeout 120
```

若已取得两个模型的真实 commit SHA，可以覆盖本次复制出的配置，不修改原始配置文件：

```bash
python3 scripts/cloud_acceptance.py \
  --output runs/cloud-gpu-pinned-001 \
  --target-revision "$SPECPILOT_TARGET_REVISION" \
  --draft-revision "$SPECPILOT_DRAFT_REVISION"
```

上述两个环境变量应事先设置为真实的模型 commit SHA；脚本不接受分支名、空字符串或示例占位
值作为 override。模型访问权限和对应快照的可下载性仍由真实启动验证。

脚本先准备并预检全部三组。任一组被阻塞就结束，**不会先启动可以运行的两组再发现第三组缺少
补丁**。预检全部通过后，按 target、static3、collect3 顺序运行；每组退出并完成清理后才开始
下一组。失败立即停止后续任务，已经产生的输入、日志、请求和采集证据仍保留。

每个 `cloud run` 负责以下流程：

1. 校验任务输入哈希并保存独立输入副本，重新预检实际运行环境。
2. 检查本地端口，启动自己拥有的引擎进程，等待服务就绪，核对实际服务身份和监听进程归属。
3. 发送预热 smoke 请求；对于暂停的 bridge，在预热完成后发布采集开始标记。
4. 执行有限的贪心 trace，保存请求与流式事件，再生成 HTML 报告。
5. 请求引擎正常关闭并等待清理；随后审计 capture，记录异常、关闭方式和结果索引。

`capture start` 的成功只说明开始标记已经发布。真正的采集确认来自后续 worker 记录以及关闭后
审计；不能把文件存在当作 CUDA 轮已经执行。启动超时、HTTP 失败、引擎提前退出、采集失败或
强制清理均应检查对应的 `result.json` 与 `launch/launch.json`，不能只看一条成功的响应。

三组均完成后，脚本从原始 HTTP 事件重建输出，将 static3 和 collect3 分别与 target 逐请求比较。
输出差异、缺失请求、流式协议不完整或报告的 completion token 数不同都会阻止整体验收通过。

## 4. 单独准备或重跑一个任务

例如只验证 static 深度 3：

```bash
python3 -m specpilot cloud prepare \
  --config configs/engine_5090_bridge_smoke.json \
  --mode static --step 3 --count 8 \
  --output runs/static3-job

python3 -m specpilot cloud preflight \
  --job runs/static3-job/job.json \
  --output runs/static3-preflight.json

python3 -m specpilot cloud run \
  --job runs/static3-job/job.json \
  --output runs/static3-cloud-001 \
  --startup-timeout 900 --request-timeout 120
```

已准备的任务包含配置、必要的模型策略文件和 trace 的副本，可复制到云 GPU 主机上再执行。
任务文件更改后应重新 prepare，不能保留旧哈希并把修改过的输入视为同一实验。每次执行使用
新的结果目录，失败后也不覆盖原目录。`cloud run` 管理当前主机的引擎进程，不会自动关闭云厂商
的虚拟机或停止实例计费。

## 5. 如何判断结果，以及下一步做什么

首先查看最外层的 `acceptance.json`：

| 字段或状态 | 能说明什么 |
|---|---|
| `status=prepared` | 任务文件与预检已生成；尚未启动引擎 |
| `status=blocked` | 缺少当前任务要求的环境条件；检查各组预检 |
| `status=failed` / `interrupted` | 任务或输出比较未完成；保留的日志用于定位问题 |
| `status=passed`、`passed=true` | 三组任务及同一 trace 的两次贪心比较均通过功能验收 |
| `performance_speedup_measured=false` | 这一批次没有产出可用于简历或报告的加速比结论 |

每组真实执行结果位于 `runs/<case>/`。其中包含 `result.json`、`preflight.json`、原始引擎日志、
HTTP 请求/事件、HTML 报告，以及 bridge 场景中的 capture 审计；`evidence_index.json` 记录保存
文件的内容哈希。哈希帮助检查文件是否变化，不独立证明硬件身份或计时正确性。

默认每组只有 8 条 fixture 请求。它适合发现安装、模型加载、接口、生命周期与基本输出问题；
不能支撑稳定吞吐、P99 改善或业务效果结论。collect3 使用同步计时，不能直接与无同步的服务
耗时计算线上加速比。Greedy 文本一致也不等价于 token ID 一致或随机采样分布等价。

通过这一步后，再按 [实验协议](experiment_protocol.md) 扩展真实训练/验证/测试集、深度 1/3/5
采集、native / noop / learned policy 对照与重复测量。若云 GPU 不是 RTX 5090，得到的性能数字
应标注那张云 GPU 的实际型号；本地 5090 仍需要自己的模型与性能验收。
