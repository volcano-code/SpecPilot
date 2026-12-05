# 固定版本 SGLang 的显式源代码补丁

该目录提供针对 **SGLang v0.5.22** 的 2 个文件 unified diff，以及原始/修改后
SHA256 清单。`UPSTREAM_LICENSE` 保留上游 Apache-2.0 许可。

## 改动边界

`eagle_worker_v2.py` 增加环境变量控制的工厂调用和显式 forward 包装。环境变量
`SPECPILOT_BRIDGE_CONFIG` 不存在时不导入 SpecPilot；原始 forward 实现仅改名，函数体保持
不变。包装器在完整 forward 返回后调用 `finish`；draft、verify、draft extend 的算法代码均保留。

`scheduler.py` 在 `process_batch_result_decode` 之后调用 `after_commit`。这个位置已处理停止
条件，桥接器可读取 `output_ids_through_stop` 的实际增量。verify CPU 回调发生在提交之前，
不能把它的接受数直接当作 EOS 截断后的提交量。

`scheduler.py` 还在 `run_scheduler_process` 已有的 `finally` 中显式调用 `bridge.close()`，
先排空观察器队列、刷新文件和写入最终统计，再继续上游 FPM 与主机资源清理。这个调用不执行
CUDA 同步。观察器关闭失败会记录异常，并继续上游清理；不会用观察器异常替换正在传播的
引擎异常。Python `atexit` 仅作为补充，scheduler 子进程退出不能依赖它。

首个 bridge 运行范围应限定为单 GPU、TP/PP/DP=1、关闭 overlap、EAGLE3 topk=1、候选 1/3/5。
安装补丁本身不证明这些条件已经满足；运行工厂和启动配置仍必须检查。

没有启用桥接时，补丁仍增加 Python 方法转发与一次属性检查，因此应分别测量原始引擎、
已打补丁但未启用、no-op observer、完整 observer 和 learned 模式的开销。

## 检查与应用

`sglang_root` 指包含 `srt/` 的 SGLang 包目录，例如源码 checkout 的 `python/sglang`，
或安装环境中的 `site-packages/sglang`。先停止待修改安装中的服务。

```python
from specpilot.integrations.sglang_patch import inspect_patch, apply_patch, revert_patch

sglang_root = "/absolute/path/to/sglang"
print(inspect_patch(sglang_root))
print(apply_patch(sglang_root))                 # 默认只规划，不修改
print(apply_patch(sglang_root, dry_run=False))  # 显式执行
print(revert_patch(sglang_root))                # 恢复前检查
```

只有匹配固定上游文件哈希或本补丁完整变换的文件才会被修改。未知版本、用户自定义改动、
逃出包目录的符号链接会被拒绝。重复 apply/revert 幂等；正常的第二文件写入故障会回滚第一文件。
若进程在两个替换之间崩溃，已知的 clean/applied 混合状态可由 revert 恢复；未知修改仍拒绝覆盖。
操作记录写入 `specpilot_patch_manifest.json`，恢复副本留在 `_specpilot_patch_backup/`。

## 正常结束采集

通过 `specpilot engine launch` 启动时，在启动终端按一次 `Ctrl-C`。启动器会先向自己创建的
SGLang 主进程发送 `SIGTERM`，继续读取服务日志，并等待其正常结束。上游 HTTP / tokenizer
主进程接到 `SIGTERM` 后先排空请求，再发送内部 `ShutdownReq`；scheduler 在当前迭代完成后
退出事件循环，进入本补丁挂接的 `finally`。直接启动 SGLang 时，应向 HTTP / tokenizer
主进程发送 `SIGTERM`。不要把 scheduler 子进程或整个进程组的 `SIGTERM` 当作这条正常退出路径。
固定版本中未提供用于该用途的 `/shutdown` HTTP 接口。

上游在发送 `ShutdownReq` 后给 scheduler 15 秒退出窗口；观察器单次关闭最多等待 10 秒。
强制终止、进程崩溃、磁盘故障或窗口超时都可能使排队记录和最终统计未完成。采集结束后应检查
`observer.json` 的 `status="closed"`、`complete_capture=true`，并核对记录数量与 drop/error
统计；缺失最终状态的运行不能作为完整采集。这些状态只证明观察器记录完整，不证明模型输出、
GPU 计时或加速比正确。

## 可重复的源代码测试

`tests/fixtures/sglang_v0522_sources.json.gz` 保存从该固定 tag 获取并按 Git blob SHA 校验的
worker、scheduler、adaptive runtime controller 与原生 adaptive policy。测试在临时目录应用
补丁，做 AST 检查，并执行从实际修改源码抽取的包装器、提交 hook、完整 scheduler 进程入口
与 `ShutdownReq` handler。测试还校验分发的 unified diff 与修改后哈希一致，覆盖正常退出只
关闭一次、未启用桥接、引擎异常、观察器关闭失败及 scheduler 初始化失败。

这些测试不导入 CUDA 或运行模型，不代表 RTX 5090 上的 graph、采样正确性或性能通过。
原始 source URLs 为：

- https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/eagle_worker_v2.py
- https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler.py
- https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/adaptive_runtime_state.py
- https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/speculative/adaptive_spec_params.py
- https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/tokenizer_manager.py
- https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/entrypoints/http_server.py
