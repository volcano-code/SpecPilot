# 格式样例，不是硬件实验结果

`rounds.fixture.jsonl` 的时间与 token 数人为构造，仅用于测试读取、训练、保存和策略选择。
`source=fixture` 与独立的 train/val/test prompt IDs 是样例的一部分；请勿改为 engine。

`policy_state.json` 是与这些样例同域的预动作状态。README 中的训练演示显式使用
`--allow-fixture`，产出的模型和策略决定也持续标记 fixture。任何预测的毫秒/token
都不是 NVIDIA GPU 的实测数据，不能生成加速比结论。

