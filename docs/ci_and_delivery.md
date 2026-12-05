# CI 与可移交发布包

本次交付包含可执行的 CI 配置和独立发布校验器。当前没有已指定且可访问的远程 SpecPilot
仓库，因此没有发布仓库、触发 GitHub Actions 或注册 GPU runner。已有本地报告只代表报告中
记录的本次执行环境；配置文件存在不等于远程 CI 已通过。

## CPU CI

`.github/workflows/cpu.yml` 在 push、pull request 或手动触发时，分别使用 Python 3.11 和
3.12 运行测试、CLI、云端任务准备/阻塞检查及 wheel 验证。Python 3.12 还保留一次完整的
CPU fixture 实验编排产物。测试本身也覆盖实验状态机；这份额外产物用于检查和交付。

本版补齐的运行行为：

- 两个 Python job 不因另一个失败而提前取消；同一个 job 的独立验收在依赖安装成功后仍会继续，
  任意失败保持 job 失败状态。
- 报告统一保存到 `ci-results/python-3.11/` 或 `ci-results/python-3.12/`。上传范围只含此次产生的
  结果，不会把源码中历史报告当成新的 CI 证据。
- 无论验收成功或失败，最后一步都会尝试上传已有报告；artifact 名含 Python 版本、run ID 和
  attempt，保留 14 天。GitHub 强制终止 runner 或网络中断时，上传仍可能失败。
- wheel 产物仅在本次实际安装验证通过后纳入上传；不对打包缓存或历史 wheel 宣称验证通过。
- 权限为 `contents: read`，checkout 不在工作目录保留 GitHub 凭据。CPU 验收不执行模型，隐藏
  CUDA 并开启 Hugging Face 离线模式；下载 CPU 测试依赖仍需要 PyPI 网络。

`execution_context.json` 在真实 workflow 中生成，记录仓库、提交、run ID、attempt 和运行范围。
各验证报告中的固定限制标记继续保留；应把上下文与该次报告一起阅读，不能用配置替代执行结果。

## 可选：已经配好机器的 GPU smoke

`.github/workflows/gpu-smoke.yml` 只接受手动 `workflow_dispatch`，且 job 只在选择默认分支时
运行；不接受任意 checkout ref、pull request 或 fork 输入。它使用带有
`self-hosted, linux, x64, specpilot-gpu` 标签的现有 runner，以及名为 `specpilot-gpu` 的 environment。
environment 的允许分支应设为默认分支，并按仓库需要设置保护规则。这些 GitHub 侧设置不由
本地 YAML 自动创建。

该入口不会购买机器、启动云实例、安装依赖、安装/撤销源码补丁、下载模型或接受模型许可。
运行前应准备好同一解释器中的 SpecPilot、固定版本 SGLang、PyTorch/CUDA、精确 bridge 补丁和
已获授权的完整模型缓存。模型读取保持离线；缺少文件会失败并保留日志。

在该 environment 中配置变量：

| 变量 | 含义 |
| --- | --- |
| `SPECPILOT_GPU_PYTHON` | 主机上已经配好的 Python 可执行文件绝对路径 |
| `SPECPILOT_GPU_CONFIG` | 主机上的 engine JSON 绝对路径；其中 `python_executable` 必须与上一项完全一致 |
| `SPECPILOT_GPU_DEVICE` | 可选，本次使用的单设备选择值；默认 `0` |

engine 配置应使用 B=1、非 overlap、127.0.0.1 的 smoke profile，并固定 target/draft 的实际
commit SHA。workflow 会拒绝未固定 revision。它只进行有限的 8 请求/组功能验收，不提供
正式策略收益结论。

手动触发时，`run_engine=false` 是默认值：准备三个任务并预检，但不会执行模型。只有明确
选择 `run_engine=true` 才会在全部预检通过后启动三个引擎任务。应以 `acceptance.json` 判断
`prepared`、`blocked`、`failed` 或 `passed`；prepare-only 的工作流退出成功不能当成 GPU 验收通过。

GPU 任务按仓库串行执行，并且不会因后来提交自动取消前一次运行。每次输出到带 run ID 和
attempt 的新目录，成功、阻塞和失败证据都会尝试保留为 artifact。此 workflow 并不独立验证
物理显卡身份，也不替代正式实验的 pristine/patched 对照、校准、冻结和性能统计。

## 校验下载后的发布包

在新解压的项目根目录运行，不需要安装 SpecPilot 或任何第三方依赖：

```bash
python3 -S scripts/verify_release.py --root . --strict
```

也可以在项目目录之外保存 JSON 校验结果：

```bash
python3 -S scripts/verify_release.py --root . --strict --output ../release-verification.json
```

校验器会检查 `release_manifest.json` 中每个文件的长度和 SHA256，拒绝路径穿越、绝对路径、
重复清单项和指向文件/父目录的符号链接。严格模式还拒绝清单之外的文件，适合第一次解压后、
安装依赖或运行程序之前使用。运行后产生的 `__pycache__`、日志和数据属于新增文件；需要保留
这些文件时可以省略 `--strict`，但所有清单中的文件仍然必须匹配。

退出码：`0` 表示校验通过；`1` 表示清单文件缺失/变化或严格模式发现额外文件；`2` 表示清单
格式、访问或报告写入错误。`--output` 只创建新文件，不覆盖旧报告。

清单明确不包含自身哈希，并且没有数字签名；它只能发现相对于这份清单的字节变化，不能证明
发布者身份，也不能独立证明报告里的实验真实发生。发行 ZIP 的单独 SHA256 可用于校对拿到的
是否是同一份归档；真实性仍依赖可信的交付渠道。

## 上游参考

- [GitHub workflow 语法](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
- [手动触发事件](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_dispatch)
- [Workflow artifacts](https://docs.github.com/en/actions/how-tos/writing-workflows/choosing-what-your-workflow-does/storing-and-sharing-data-from-a-workflow)

这些链接用于核对配置语义；本项目的实际远程执行结果仍需在目标仓库中产生。
