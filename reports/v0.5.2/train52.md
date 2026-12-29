# V0.5.2　动作微调与消融复现

本阶段只处理五步动作学习。使用 V0.5 真机示教分区、训练集统计量与已训练技能条件头。仿真示教取自已结束的 V0.5 几何插值控制器，使用通过物理核查的成功抓取段。以下命令在 A10 项目根目录运行，不启动机器人或仿真。

```bash
cd /data/hubo/H-JEPA+INTACT
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/v04:$PWD/runtime/traj04"
python -m unittest discover -s src -p test_train52.py -v
python -u src/cache52.py --output v052_sim
python -u src/train52.py --run v052_fit --cache cache/v052_sim
```

缓存若已生成且校验通过，则直接复用。每次训练选择新的 `v052_` 开头的运行名。训练前自动核对真实示教划分、归一化、基座权重、仿真缓存哈希和布局隔离。若出现不一致则停止。

| 组别 | 本轮更新 | 用途 |
|---|---|---|
| T0 | 无 | 已训练的 INTACT 技能头与原 Actor |
| T1 | 条件头 | 仅改变目标映射 |
| T2 | Actor | 仅改变动作映射 |
| T3 | 条件头、Actor | 与 T1 比较，估计允许更新 Actor 的收益 |
| T4 | 条件头、Actor、动作编码器 | 与 T3 比较，估计更新历史动作表征的收益 |
| BC0、BC | 原 BC 技能头冻结、同数据续训 | 直接动作解码对照 |

固定末次更新。每个种子预生成同一批索引，半数真机训练窗口，半数仿真训练窗口。仿真中先按纠正分层，再使技能等权、同技能内布局等权。纠正样本的目标比例最高为仿真批次的 1/4 或原始占比的 3 倍，取较小值并保留至少 1 个名额。缺少某层时用另一层。视觉融合与动力学保持冻结。Actor 使用零权重衰减，逐组核对方差输出行与所有冻结权重的精确一致性。

每组记录在 `runs/<运行名>/<组别>_<种子>.json`。汇总 `summary.json` 中的 `paired_macro` 先对三种子平均，再按完整验证轨迹或布局配对重采样 10,000 次。误差为前一组减后一组，负值代表误差减少。红绿替换试验只说明模型对输入变化的反应。原示教没有同时示范另一目标，正确抓取须另跑指定目标闭环。保持预先选定的 601 种子做仿真，避免按验证成绩挑权重。

主离线比较沿用 V0.5 的混合精度。另存 `deployment_precision` 和 `paired_macro_deployment_precision`，前者逐组记录与仿真相同精度路径下的指标，后者做配对汇总。编码器仍启用混合精度，动作头在自动混合精度环境外执行，沿用项目的矩阵乘法 high 设置。两者均为离线回放。

线上加载时，使用与 V0.5 相同的视觉融合和归一化。每套控制器持有独立的 `ctrl`，因为加载会同步恢复该控制器的 Actor 与动作编码器。

```python
from train52 import load52
from skillfit50 import predict
net, method = load52(ctrl, "weights/v052_fit/T3_601.pt")
mu = predict(net, method, ctrl, z, anchor, prev, x)
```

输入按批次组织，维度分别为 384、14、5×14 与 149。输出是 20 Hz 的归一化 5×14 均值。解码后使用与 V0.5.1 相同的坐标变换、重采样及公共保护。比较时同时报告原始动作、实际下发动作及物理抓取结果。
