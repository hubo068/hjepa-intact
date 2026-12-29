# V0.5.4　复核与复现实验

[本轮结论与下一步](V054.md) · [三任务接口](V054_interface.md) · [旧版示范](V054_replay.md) · [夹持验证器](V054_vobs.md)

## 1　先复核，不重跑

本地工作区保留了计数、配对、每局证据、回放图和校验值。下列操作只读本轮结果。第一、三条命令仅需要 Python 标准库，接口测试另需 NumPy。

```powershell
python -B -m experiments verify57.py
python -B -m experiments test test_interface57
python -B -m experiments replay57_verify.py
```

请在 [A10 工程根目录](../../AGENTS.md) 运行以下命令，重读所有在线试验的原始轨迹、检查动作时钟和模型输出，重算每个配对。不会启动模拟器、下载资产或读取真机数据。

```bash
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum --quiet -c runs/v054_report/inputs.sha256
sha256sum --quiet -c logs/v054_vobs_evidence.sha256
sha256sum --quiet -c runtime/isaac04/pkgs/v054_assets/files.sha256
python -B src/test_interface57.py
python -B src/replay57_verify.py --root runs/v054_replay
python -B src/report57.py --check
python -B src/verify57.py --root runs/v054_report
```

[逐局数据](../../results/runs/v054_report/rollouts.jsonl) 中的 `run` 和 `slot` 分别对应服务器 `runs/<run>/` 和并行环境下标。配置 `config.json` 包含真实执行的任务、种子、物体列名、时钟、初始状态和代码摘要。每局的 `state.npz` 按时间、槽号排列，存命令、实测双臂、场景物体、接触力、终止标记与独立成功项。`trace.jsonl` 按动作包记录策略选择、输入状态与安全限制。图像名 `i_qqq_k.jpg` 表示第 i 槽在发第 q 包之前看到的第 k 台相机画面，0、1、2 分别为前视、左腕和右腕。第 4 拍观测对应已经执行的 20 个控制步，评估时用数组第 19 行。

## 2　每一组从哪里来

| 组名 | A10 批次 | 用途 |
|---|---|---|
| idle | 四个成功启动的序列各自的 00 | 40 步空载检查 |
| replay | v054x_g2 与 v054b_g3 的 01 | 旧版仿真示范在新随机场景上的运动回放 |
| single_pilot | v054s_g0、g1 的 01 | 首轮红绿右臂、黄色左臂，评估门槛诊断 |
| no_memory、memory | 同上 02 与 07 | 同 10 个开发种子，检查色纸缓存和短时重新定位 |
| single | 同上 03 至 06 | 20 个新布局各跑红绿两种目标、两种控制 |
| three | 同上 08 与 09 | 20 个布局各跑两种控制，放开成功早停 |
| original | 同上 10 | 前 10 个新布局恢复原版终止逻辑 |
| apple345、apple305 | v054x_g2 的 02、03 | 同 6 个开发种子，夹爪闭合量试验 |
| apple | 同上 04 至 07 | 12 个新布局对比积木抓姿与苹果专用抓姿 |
| stale、deep、shallow | v054b_g3 的 02、03、04 | 清除接触历史前后，及不同下压深度的开发试验 |
| buttons | 同上 05 至 08 | 同 12 个新布局跑两种给定顺序 |
| fixed_apple | v054a_fruit 的 00 至 03 | 恢复参考物体位姿后的 12 个水果布局 |
| fixed_three | v054a_sort1 和 v054a_sort2 的 00、01 | 恢复参考物体位姿后的 20 个积木布局 |

首轮计划见 [固定种子](../../results/logs/v054_study.json)、[三色](../../results/logs/v054_matrix_sort.json)、[苹果](../../results/logs/v054_matrix_fruit.json) 和 [按钮](../../results/logs/v054_matrix_button.json)。随机数种子 540001，先抽积木 20、苹果 12、按钮 12 个布局，三类种子范围互不重叠。单块与三色共用积木布局，不可相加成 40 个独立布局。三色原版回合只复跑前 10 个，不能直接用其比例减去全 20 个延长回合的比例。

### 对照如何执行

- 在原版积木任务里只包装成功判据以便记录它首次返回真的步数。原版仍照常结束。环境会在返回观测前复位，故原版整局仅报告首次成功与首次复位。延长分支保留成功项的实测值，只取消它引起的提前复位。超时与物体掉落仍会终止。没有用自动复位后的帧补全尾窗。
- 每个正式在线环境在起点建立独立六拍观测缓存。每拍 5 步，动作以 30 Hz 执行，模型观测间隔约 167 毫秒。首拍只有当前数据，之前五格依时序逐拍填满。程序检查动作形状、有限性、历史有效位与命令时间。缓存传给控制模块，既有模块仍用自己的感知和历史处理，未将所有新增字段输入 Actor。顺序标签、接触力和物体真值不参与通用策略。给定按键次序只出现在专用诊断组。
- 物体轨迹仅供评估与独立的仿真起点构造。原始同种子试验在第 20 步逐物体比较根位置，各物体三维距离的最大值为 `delta_mm`。未以落稳差异筛选主结果。辅助子集要求同布局所有配对均不超过 1 毫米，仅约束位置。姿态最大角差另存 `delta_deg`。单块子集要求红、绿各自的两组对照满足门槛，不保证红与绿两次执行之间完全相同。
- 发现落稳漂移后，按预先固定的 [水果](../../results/logs/v054a_fruit_start.json)、[积木前半](../../results/logs/v054a_sort1_start.json) 和 [积木后半](../../results/logs/v054a_sort2_start.json) 补跑。取前一轮每批首份已保存的第 20 步物体位姿。水果用 04、06，积木用 GPU 0 单块 03、05。将全部刚体位姿写入同槽，刚体速度置零，读回校验后再按原流程预热 20 步。双臂仍从环境复位姿态开始。两组使用相同起点文件，无结果筛选。该方法不恢复求解器内部接触缓存，仍须核对行动前实测差异。其结果与原始试验分栏。
- 比较单位是布局。单块每个布局有红绿两次任务，合并计算二者的通过数之差后整组交换标签。按布局有放回抽样 20,000 次，取差值分布 2.5% 至 97.5% 分位。精确双侧检验按布局整体交换方法，两个主对比为单块和三色，补报 Holm 校正。检验方案在分析阶段确定，均为探索性结果。水果、按钮和恢复位姿组单列。样本小、相同种子下的落稳物体会有差异，区间不包含不同训练种子等所有不确定性。
- `safety_steps` 统计至少触发一个位置、角度、夹爪、边界或双臂间隔限制的控制步。每步只计一次。按类别汇总时可重复。原版早停对照仅统计首次命中和复位，汇总表中缺少有效分母的动作包与限制步数合计为 0，不能据此推断未使用网络或未限幅。末端撤回只按双臂实测 XYZ 判断，不保证整套关节或姿态归零。

## 3　代码和版本

[原始计划](../../experiments/v0.5.4/04_isaac/design57.py) · [试验矩阵](../../experiments/v0.5.4/04_isaac/matrix57.py) · [计时与数据隔离](../../experiments/v0.5.4/04_isaac/bench57.py) · [位姿复现](../../experiments/v0.5.4/04_isaac/probeanchor57.py) · [判据计算](../../experiments/v0.5.4/05_analysis/measure57.py) · [配对统计](../../experiments/v0.5.4/05_analysis/report57.py) · [小包校验](../../experiments/v0.5.4/05_analysis/verify57.py)

[单块](../../experiments/v0.5.4/04_isaac/block57.py) · [三色](../../experiments/v0.5.4/04_isaac/sort57.py) · [水果](../../experiments/v0.5.4/04_isaac/fruit57.py) · [按钮](../../experiments/v0.5.4/04_isaac/button57.py) · [传感器兼容](../../experiments/v0.5.4/04_isaac/fixsensor57.py) · [时钟转换](../../experiments/v0.5.4/04_isaac/bridge57.py) · [三色复核页](../../experiments/v0.5.4/05_analysis/gallery57.py) · [连续抬高诊断](../../experiments/v0.5.4/05_analysis/continuity57.py)

- A10 仍用项目现有 Isaac 环境。最开始两个任务因 11 个官方 USD 只有 Git LFS 指针而启动失败。[资产校验脚本](../../experiments/v0.5.4/04_isaac/assets57.py) 使用项目固定的 8b1b53d 资源，依据每个原始指针中的大小和 SHA-256 核对，指针与清单留在 `runtime/isaac04/pkgs/v054_assets`。没有改动数据集或官方 Python 源码。
- 按钮在补全资产后仍出现传感器过滤器数量不符。独立进程临时将接触对改成每键一个刚体、两夹爪共十个过滤对象。按钮全部结果仅适用于该兼容分支。早期失败日志为 `v054s_g2.launcher`、`v054s_g3.launcher`、`v054x_g3.launcher`。Kit 退出时外层可能返回 0，成功批次须另核实内部退出标记、完整步数、按槽日志及独立复算。
- [批次与源文件摘要](../../results/runs/v054_report/jobs.json) 保存每次启动时的源文件哈希。试验期历史源码留在本地 `experiments/v0.5.4/04_isaac/pilot/`，A10 上是 `src/pilotbench57.py`、`preclear57.py`、`blockpilot57.py`、`sortpilot57.py`。单块 03 批后增加了仅在设置色纸缓存时生效的分支。单块不设置该字段，两组接口和参数均保留。
- 连接模型的权重来自 `weights/v053/Full_601.pt`，SHA-256 为 `2ebb06d44d96909f5cfdffcf929714f023beac8fb8cad6c1f3121d5ae9b0d02c`。本轮仅夹持验证器有新训练。没有重训 Actor、H-JEPA 或多任务大模型。
- 训练集归一化与划分仍为 `artifacts/v01/norm.json`、`artifacts/v01/split.json`，本轮复核的 SHA-256 前缀分别为 `9a35f0e3b28f` 和 `edeb4fd0b152`。数据入口 `data` 仍指向 `/data/hubo/maniparena`。真机测试集保持封存。

## 4　如何读失败记录

打开[逐块表](../../results/runs/v054_report/pieces.csv)，按 `panel` 和 `seed` 对齐。颜色 `c` 依次为红 0、黄 1、绿 2，手臂 `a` 为左 0、右 1。`first_miss` 是按目标、抬起、搬运、落稳、松开顺序第一个缺少的证据，不能单凭该字段断定物理根因。`final_carry` 单独要求搬运末 15 步均有近手抬高证据，`uninterrupted` 要求拾取末 15 步和后续 45 步全程满足。两项为追加检查。视觉确认与末段物理稳定的定义不同，前者只用前视图，不可把 `unknown` 计为放置失败。

[配对表](../../results/runs/v054_report/pairs.csv) 中，`x` 是对照、`y` 是候选，1 表示该组指标通过。原版组只看是否出现过原生成功项。`jobs.json` 中 `ms50` 和 `ms95` 代表并行批次整包处理的中位数和第 95 分位，包含图像编解码、抽帧写盘、策略、限制和控制格式转换，排除仿真推进。不能当作单臂网络延迟或实时 WebSocket 吞吐量。
