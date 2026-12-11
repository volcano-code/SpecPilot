# Tokenizer 资产准备与检查

`assets` 命令把数据配置中的 tokenizer 文件变成可以实际检查、导入或下载的输入。
它只处理配置列出的固定版本文件，不下载目标/草稿模型权重、不接受模型许可证，也不会
把“文件已准备好”标记为“模型可以在 5090 上运行”。

## 1. 先检查已有文件

```bash
python3 -m specpilot assets check \
  --config configs/dataset_gsm8k.json \
  --output reports/llama-assets-check.json
```

默认目录取自数据配置的 `tokenizer.path`，按配置文件所在目录解析。
`--directory /absolute/path` 可以改为检查另一个目录。
`check` 完全只读，不创建缺失目录，不访问网络，不加载 Transformers。

报告中的 `ready=true` 只表示所有必需文件的字节数及声明的 SHA256/Git blob SHA1 均通过。
它不验证实际 tokenizer 软件运行、模型权重、许可证权限、GPU 或 kernel。后续仍需执行
`dataset prepare` 和 `dataset check`，由该流程加载固定版本的真实 tokenizer。
`ready=false` 时命令返回非零，`blockers` 提供可机器读取的原因。

## 2. 从已获授权的本地目录导入

```bash
python3 -m specpilot assets import \
  --config configs/dataset_gsm8k.json \
  --source /absolute/path/to/authorized-tokenizer \
  --output reports/llama-assets-import.json
```

命令只复制配置中列出的文件。源目录中其他文件，包括权重，不会被复制。
源文件先检查，复制后的字节再次核对；任意文件缺失、被改动或哈希不符，最终目录都不会发布。
这适合从已有模型快照中提取 tokenizer，但不会自动搜索用户的凭据或模型缓存。

## 3. 从官方固定版本下载

公开的 Qwen3 可选配置可直接使用：

```bash
python3 -m specpilot assets fetch \
  --config configs/dataset_gsm8k_qwen3.json \
  --output reports/qwen3-assets-fetch.json
```

对于需要账户权限的原 Llama 配置，只有调用方明确指定 `--token-env` 时，才会读取那个环境
变量。令牌应通过当前主机的凭据管理方式预先提供；不要把令牌写入配置、报告、命令行参数或
代码仓库。下面示例只传环境变量的名称：

```bash
python3 -m specpilot assets fetch \
  --config configs/dataset_gsm8k.json \
  --token-env HF_TOKEN \
  --output reports/llama-assets-fetch.json
```

没有 `--token-env` 时不会隐式读取 `HF_TOKEN` 或 Hugging Face 缓存中的凭据。
HTTP 401/403 会返回 `model_access_required` 和 HTTP 状态码；命令不会替用户接受条款、寻找
镜像或绕过访问限制。只指定一个环境变量名也不表示该账户已获模型访问权限。

下载 URL 始终由配置中的 `owner/repository`、完整 commit 和文件名构造。
默认只接受 `https://huggingface.co`，以及本次从官方 Qwen tokenizer 响应实际观察到的
`https://us.aws.cdn.hf.co`。跨 origin 跳转移除 Authorization、Cookie 和 Proxy-Authorization；
不接受任意域名、HTTP、凭据嵌入 URL 或非标准端口。若官方以后改变 CDN，未识别的 origin
会明确失败，应先核对新来源，再更新代码或通过 `import` 使用已核对的本地资产。
报告不会记录签名下载 URL、响应错误正文或令牌。

`--timeout` 设置每次网络连接/读取的超时，默认为 60 秒，允许范围为 `(0, 300]`。
下载也在重定向和分块读取之间检查每个文件的传输时间，持续的小块响应不会无限延长读取。
文件数最多 16 个，单文件最多 64 MiB，总文件字节数最多 128 MiB；资源界限和哈希检查
共同防止异常响应被当成完成的 tokenizer。

## 4. 目录发布与重试

每次导入/下载先写入与最终目录同一父目录的临时目录。全部文件通过后，使用 Linux
`renameat2(RENAME_NOREPLACE)` 原子发布，目标目录即使在执行期间由另一个进程创建，也不会
被覆盖。异常时临时文件会清理；报告可保留失败前已经核对的文件条目，但 `ready` 仍为 false。

已有完整且完全匹配的目标目录会直接复用，不再访问网络。已有不完整、损坏或冲突的目标目录
不会自动修复或覆盖；保留原目录用于检查，并选择一个新的 `--directory` 重新准备。
必需文件和路径组件中的符号链接会拒绝；可先从授权快照导出真正的普通文件，再导入。

原子发布要求 Linux 及可用的 `renameat2`。不满足时明确返回阻塞状态，不回退到可能覆盖已有
目录的操作。只读 `check` 不依赖该发布机制。

如果使用了不同于配置的 `--directory`，后续 `dataset prepare` 仍会读取数据配置本身的
`tokenizer.path`。在准备和冻结数据之前，将该字段改为实际目录，或将已验证文件导入默认目录；
资产命令不会偷偷改写已有数据配置或实验计划。

## 5. 证据边界

文件哈希核对的是字节一致性，模型版本身份来自配置中的固定版本声明。
它不会独立证明下载者账户权限、物理 GPU 身份或 tokenizer 实现行为。
准备程序不下载权重；若复用的输入目录本来包含权重，也不检查它们。
公开 Qwen3 配置与原 Llama 配置是不同模型组合，必须分别准备数据、校准和建立实验计划，
不能把其中一组的成本模型或性能结果直接当作另一组的结果。
