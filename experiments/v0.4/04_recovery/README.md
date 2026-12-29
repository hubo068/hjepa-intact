# V0.4 恢复实验代码对照

[历史报告](../../../reports/v0.4/V04_recovery.md)保留归档前的文件名。请从下表打开现在的脚本，或在仓库根目录使用 `python -m experiments list` 按文件名定位。

| 用途 | 归档后的脚本 |
|---|---|
| 腕部判据 | [contact45.py](contact45.py) |
| 轨迹复算 | [roll45.py](roll45.py) |
| 训练 | [learn45.py](learn45.py) |
| 部署推理 | [worker45.py](worker45.py) |
| 控制 | [control45.py](control45.py) |
| 随机布局与方法分配 | [protocol45.py](protocol45.py) |
| 结果核查 | [audit45.py](audit45.py) |
| 保护方案 | [guard45.py](guard45.py) |
| 最后两轮配置 | [confirm45.py](confirm45.py) |
| 同帧重算 | [counter45.py](counter45.py) |
| 报告校验 | [verify_report45.py](verify_report45.py) |

本地核验用 `python -B -m experiments verify_report45.py`。首轮报告中的 `audit_results04.py` 也通过同一入口运行，见[首轮核验脚本](../01_foundation/audit_results04.py)。
