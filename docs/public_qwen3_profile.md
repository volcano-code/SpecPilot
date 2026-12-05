# 可选公开模型路线：Qwen3-8B + EAGLE3

本路线用于在不依赖 Llama tokenizer 访问授权的条件下完成正式数据准备。它是独立的可选
profile，原有 Llama 配置、模型锁和此前实验记录保留。不同目标模型的成本标签、拟合模型和
性能结果不能互相复用或合并。本次完成了真实公开 tokenizer 的下载、核验、token 化和数据
检查；没有下载模型权重，也没有执行 GPU 推理。

## 固定模型与来源

| 项目 | 固定值 |
|---|---|
| 目标模型 | `Qwen/Qwen3-8B` |
| 目标 revision | `b968826d9c46dd6066d109eabc6255188de91218` |
| 草稿模型 | `Tengyunw/qwen3_8b_eagle3` |
| 草稿 revision | `2a1059d51f622b8cad7d7d72840153ffea5488a0` |
| tokenizer 软件 | `transformers==5.19.0`、`tokenizers==0.23.2` |
| SGLang | `0.5.22`；继续使用项目已有的受控 worker bridge 补丁 |
| tokenizer 协议 | 原始 completion prompt、`add_special_tokens=True`、不截断、不使用 chat template |

[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/README.md)
标明 Apache-2.0；本次官方 Hub 元数据和资产请求确认该目标仓库为公开非 gated。
[EAGLE 官方项目](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/README.md)
列出了此目标/草稿组合。草稿属于社区 checkpoint，不能称为 lmsys/SpecForge 官方发布。
[固定草稿模型卡](https://huggingface.co/Tengyunw/qwen3_8b_eagle3/blob/2a1059d51f622b8cad7d7d72840153ffea5488a0/README.md)
正文声明 MIT；其 Hub `cardData` 为空，文件列表没有单独 LICENSE。本发布包不分发草稿权重。

固定 SGLang 源码中的 `Qwen3ForCausalLM.set_eagle3_layers_to_capture` 和
`LlamaForCausalLMEagle3` 已核对，因此没有执行旧模型卡所写的额外 `qwen3.py` 替换。
这只证明相应源码入口存在，不能替代 RTX 5090 上的模型、kernel、CUDA Graph 和输出验收。
上游模型卡中的速度数字没有被采用为本项目的结果。详细来源与 SHA256 见
[`model_profile.json`](../reports/public_dataset_preparation/model_profile.json)。

## 可使用的配置

| 文件 | 用途 |
|---|---|
| `configs/dataset_gsm8k_qwen3.json` | 固定公开数据、模型与 tokenizer 资产的准备配置 |
| `configs/engine_5090_qwen3_smoke.json` | 单请求、较小 KV 池的功能 smoke 候选配置 |
| `configs/engine_5090_qwen3.json` | 正式实验的单卡 BF16、非 overlap 候选配置 |
| `configs/experiment_5090_qwen3.json` | 与原正式流程相同的三阶段、378 作业矩阵 |

“5090”是目标执行配置的名称，不表示已证明可启动、不会 OOM 或有性能收益。先用实际主机
完成小规模功能验收，之后再展开正式矩阵。Qwen 和 Llama 使用不同数据目录与模型身份。

## 本次真实数据准备结果

数据仍使用固定 GSM8K train 文件的 **7,473 个问题**，不把答案发送给服务。先按词法重复、
数字模板和近重复关系分成 **7,469 组**，再按固定种子进行组级划分。

| split | 总记录数 | 1–64 token | 65–128 token | 129–256 token |
|---|---:|---:|---:|---:|
| train | 4,536 | 3,001 | 1,486 | 49 |
| val | 1,478 | 995 | 475 | 8 |
| test | 1,459 | 959 | 484 | 16 |

这些 token 数来自固定版本的真实 Qwen tokenizer，不是词数估计。准备和复核命令均实际退出
为 0；输出 `formal_ready=true`、`contains_fixture_data=false`，没有超预算排除记录。
`formal_ready` 只表示输入数据满足本项目的数据合约，不表示 GPU 环境或模型已经通过验收。

原 129–256 token 桶在 val/test 中不足每次运行所需的 32 条独立 prompt，因此**在任何推理
实验开始前**，可选 Qwen 规格改用 1–64 和 65–128 两个桶。原 Llama 规格未修改。
这是一组短数学 completion 工作负载，不能推出长上下文、聊天、代码或任务准确率结论。
词法分组也不能证明所有语义重复均已排除。

真实数据还暴露了 JSONL 的一个问题：某条问题中含两个 U+2028 字符，`str.splitlines()` 会将
合法 JSON 字符串拆开。v0.5 改为按 LF 分隔 JSONL，并在整包自检成功后才发布输出目录。
初次失败与后续通过记录都保留在
[`public_dataset_preparation`](../reports/public_dataset_preparation/README.md)。

## 从发布包使用已准备数据

发布包包含 `data/gsm8k-qwen3-prepared/` 的 JSONL、manifest 和上游 MIT 许可。使用该输入包
不需要重新下载 tokenizer，也不需要为了检查数据而安装 PyTorch：

```bash
python3 -m specpilot dataset check --dataset data/gsm8k-qwen3-prepared
```

在 `configs/experiment_5090_qwen3.json` 中填写实际 pristine/patched Python 路径，然后准备
计划并检查两套执行环境：

```bash
python3 -m specpilot experiment prepare \
  --spec configs/experiment_5090_qwen3.json --output runs/qwen3-formal-01
python3 -m specpilot experiment preflight --plan runs/qwen3-formal-01
```

准备计划和 preflight 不会下载模型或启动服务。未配置 GPU 环境时预检应明确返回阻塞；这不
妨碍检查输入和实验矩阵。实际执行阶段沿用 [正式实验指南](formal_experiments.md)。

## 从固定源重新生成

需要重建数据时，在独立 Python 环境安装项目的数据依赖，然后执行：

```bash
python3 -m pip install -e '.[data]'
python3 -m specpilot assets fetch --config configs/dataset_gsm8k_qwen3.json
python3 -m specpilot assets check --config configs/dataset_gsm8k_qwen3.json
python3 -m specpilot dataset fetch \
  --config configs/dataset_gsm8k_qwen3.json --output data/gsm8k-qwen3-source
python3 -m specpilot dataset prepare \
  --config data/gsm8k-qwen3-source/prepare.json --output data/gsm8k-qwen3-rebuilt
python3 -m specpilot dataset check --dataset data/gsm8k-qwen3-rebuilt
```

数据输出目录需要是新目录；已有源目录时可复用其通过哈希核验的 `prepare.json`，无需再次
执行 `dataset fetch`。如要把重建结果用于新实验，在准备实验计划前填写新的 dataset 路径。

资产下载只取配置列出的 3 个 JSON 文件，不取权重、不接受许可证条款，也不读取隐式账号
凭据。`tokenizer.json` 在 Hub 上使用 LFS：配置核对实际下载内容的 SHA256 及 Git blob SHA，
没有将 LFS pointer 的 blob ID 错当成 tokenizer 内容的身份。公开下载的实际重定向、文件大小
和哈希记录见 [`tokenizer_download.json`](../reports/public_dataset_preparation/tokenizer_download.json)。
