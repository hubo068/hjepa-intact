# 按实验编号查找代码

[实验报告与对话摘要写作规范](../reports/reference/REPORT_TEMPLATE.md)

[按编号查看实验报告](../reports/README.md) · [归档规范](../AGENTS.md#实验归档规范)

先选报告版本，再按研究问题进入子目录。每组的源码、调度脚本、测试和必要的网页模板放在一起，保留原文件名，方便与 A10 日志及历史报告核对。比如要找 V0.5.2 的成对示范，请进入 [02_paired](v0.5.2/02_paired/)，其中脚本的历史尾号为 `53`。

| 实验 | 代码目录 | 主要入口或线索 | 对应说明 |
|---|---|---|---|
| V0.1 | [数据与回放](v0.1/) | `audit.py`、`prepare.sh`、`replay.py` | [首轮记录](../reports/v0.1/V01.md) |
| V0.2 | [视觉特征与策略](v0.2/) | `features.py`、`policy.py` | [首轮记录](../reports/v0.2/V02_V04.md) |
| V0.3 | [INTACT](v0.3/) | `intact.py`、`test_intact.py` | [首轮记录](../reports/v0.3/V03_history.md) |
| V0.4 | [目标、轨迹与仿真](v0.4/01_foundation/) | `goal.py`、`observe.py`、尾号 `04` | [轨迹与仿真](../reports/v0.4/V04_trajectory.md) |
| V0.4 | [跨侧抓取](v0.4/02_cross_arm/) | `run43.py`、`control43.py` | [布局 43](../reports/v0.4/V04_layout43.md) |
| V0.4 | [随机布局泛化](v0.4/03_generalization/) | `bench44.py`、`protocol44.py` | [泛化测试](../reports/v0.4/V04_generalization.md) |
| V0.4 | [异常恢复](v0.4/04_recovery/) | `learn45.py`、`control45.py` | [恢复决策](../reports/v0.4/V04_recovery.md) |
| V0.5 | [任务条件与原子技能](v0.5/) | `skillfit50.py`、`execute50.py` | [技能消融](../reports/v0.5/V05.md) |
| V0.5.1 | [指定目标与闭环](v0.5.1/) | `condition51.py`、`study51.py` | [联合报告](../reports/v0.5.1/V051_V052.md) |
| V0.5.2 | [解冻微调](v0.5.2/01_finetune/) | `train52.py`、`cache52.py` | [训练说明](../reports/v0.5.2/train52.md) |
| V0.5.2 | [成对示范和相对目标](v0.5.2/02_paired/) | `study53.py`、`net53.py` | [成对示范](../reports/v0.5.2/V052_pair_guide.md) |
| V0.5.3 | [夹持验证与重抓](v0.5.3/01_verifier/) | `verifier54.py`、`trial54.py` | [首轮验证](../reports/v0.5.3/V053_guide.md) |
| V0.5.3 | [长距离搬运与滑落](v0.5.3/02_transport/) | `study55.py`、`trial55.py`、`55c`、`55w` | [搬运补测](../reports/v0.5.3/V053_supplement_guide.md) |
| V0.5.3 | [同状态恢复决策](v0.5.3/03_recovery/) | `trial56.py`、`fitvalue56.py`、`score56.py` | [恢复补测](../reports/v0.5.3/V053_recovery_guide.md) |
| V0.5.4 | [观测与计分](v0.5.4/01_interface/) | `interface57.py`、`test_interface57.py` | [接口与测试](../reports/v0.5.4/V054_interface.md) |
| V0.5.4 | [旧版仿真示范](v0.5.4/02_offline/) | `replay57.py`、`replay57_verify.py` | [离线回放](../reports/v0.5.4/V054_replay.md) |
| V0.5.4 | [夹持验证器](v0.5.4/03_verifier/) | `vobs57fit.py`、`vobs57eval.py` | [旁路结果](../reports/v0.5.4/V054_vobs.md) |
| V0.5.4 | [三任务仿真](v0.5.4/04_isaac/) | `bench57.py`、`sort57.py`、`anchor57.py` | [首轮结果](../reports/v0.5.4/V054.md) |
| V0.5.4 | [配对复核与图表](v0.5.4/05_analysis/) | `report57.py`、`verify57.py`、`gallery57.py` | [配对与复核](../reports/v0.5.4/V054.md) |
| V0.5.4 | [下探、时序与五组动作对照](v0.5.4/06_supplement/) | `schedule58.py`、`controller58.py`、`report58.py`、`verify58.py` | [补充实验](../reports/v0.5.4/V054_supplement.md) |
| V0.5.4 | [滑落、验证器与自主重抓](v0.5.4/07_regrasp/) | `controller59.py`、`schedule59.py`、`report59.py`、`verifyresult59.py` | [重抓与三种子配对](../reports/v0.5.4/V054_regrasp.md) |
| 共享 | [实验冻结、接续、核验与交付](shared/research/) | `deploy.ps1 -Stage research`、`science_runner.py`、`science_checks.py`、`science_delivery.py` | [日常指南](../reports/reference/RESEARCH_WORKFLOW.md) · [回归实测](../reports/v0.5.5/V055_workflow.md) |
| V0.6 在线规划 | [高层预测与目标适配](v0.6/) | `learn126.py`、`plan127.py`、`auditplan127.py` | [200 局规划报告](../reports/v0.6/V06_control.md) |
| V0.6 三任务 | [联合训练与跨域执行](v0.6/) | `mt128.py`、`mt128live.py`、`mt128audit.py`、`path129.py`、`grip129.py`、`publish129.py` | [150 局迁移报告](../reports/v0.6/V06_joint.md) |
| V0.6 先导 | [多时距预测、子目标与候选排序](v0.6/) | `adapt86.py`、`hjepa86.py`、`evidence86.py`、`plots86.py` | [先导报告](../reports/v0.6/V06_pilot.md) |
| V0.5.7 | [无网络三色积木策略与独立评分](v0.5.7/) | `hl_trial.py`、`hl_policy.py`、`hl_b.py`、`hl_c.py`、`hl_score.py`、`hl_review.py`、`hl_view.py` | [留出对照](../reports/v0.5.7/V057.md) |
| V0.5.7 演示 | [单局逐帧录制](v0.5.7/hl_record.py) | `hl_record_trial.py`、`hl_movie.py`、`hl_movie_review.py` | [录像与复核](../reports/v0.5.7/V057_movie.md) |
| V0.5.7 同步对照 | [R12 单局逐帧录制](v0.5.7/net_record.py) | `net_record_trial.py`、`hl_compare_video.py`、`net_movie_review.py` | [C 与 R12 的同步录像与复核](../reports/v0.5.7/V057_compare.md) |
| V0.5.7 红块移位 | [仿真环境注入一次横移](v0.5.7/shift_record.py) | `shift_trial.py`、`shift_audit.py`、`shift_video.py`、`shift_review.py` | [抓取过程与扰动复核](../reports/v0.5.7/V057_shift.md) |
| V0.5.7 复查后移位 | [第 50 帧移开红块](v0.5.7/shift50_record.py) | `shift50_trial.py`、`shift50_video.py`、`shift50_review.py`、`shift50_overlay.py` | [复查时机与抓取纠偏](../reports/v0.5.7/V057_shift50.md) |
| V0.5.7 新旧 C | [每五帧复查与对准后闭爪](v0.5.7/hl_c.py) | `follow_trial.py`、`follow_record.py`、`follow_review.py`、`follow_video.py` | [控制器与核查](../reports/v0.5.7/V057_follow.md) |
| V0.5.6 补充（八） | [黄块定位、正逆动力学](v0.5.6/) | `protocol121.py`、`scene121.py`、`dyn122.py`、`live123.py`、`stats124.py`、`close129.py`、`review121.py` | [400 局低层报告](../reports/v0.5.6/V056_spatial.md) |
| V0.5.6 补充（七） | [反馈、技能与正逆动力学](v0.5.6/) | `dyn116.py`、`spatial116.py`、`live117.py`、`branch120.py`、`review120.py`、`publish118.py` | [840 局正式报告](../reports/v0.5.6/V056_feedback.md) |
| V0.5.6 补充（七） | [手位反馈与跨包误差](v0.5.6/) | `response119.py`、`protocol116.py`、`fit116.py`、`trial117.py`、`stats118.py`、`review118.py` | [预实验](../reports/v0.5.6/V056_feedback_preflight.md) |
| V0.5.6 补充（六） | [目标相对运动与双手间距](v0.5.6/) | `protocol112.py`、`policy112.py`、`fit112.py`、`trial113.py`、`stats114.py`、`shadow115.py`、`review114.py` | [报告](../reports/v0.5.6/V056_relative.md) |
| V0.5.6 补充（五） | [目标适配、物体关系与参考消融](v0.5.6/) | `protocol107.py`、`goal107.py`、`fit107.py`、`policy107.py`、`trial108.py`、`stats109.py`、`review109.py`、`detail110.py` | [报告](../reports/v0.5.6/V056_adapter.md) |
| V0.5.6 补充（四） | [目标替换、坐标响应与规划器接口](v0.5.6/) | `protocol105.py`、`intents105.py`、`contrast105.py`、`protocol106.py`、`sweep106.py`、`adapter106.py`、`tokens106.py`、`review105.py` | [报告](../reports/v0.5.6/V056_goal.md) |
| V0.5.6 补充（三） | [分支重演与视觉局部逆向](v0.5.6/) | `protocol100.py`、`branch100.py`、`net101.py`、`trial102.py`、`prefix103.py`、`rev103.py`、`stats104.py`、`publish104.py`、`review104.py` | [报告](../reports/v0.5.6/V056_switch.md) |
| V0.5.6 补充（二） | [红块抓取与动力学配对消融](v0.5.6/) | `protocol96.py`、`actor97.py`、`train97.py`、`trial98.py`、`measure96.py`、`cross99.py`、`publish99.py`、`review99.py` | [报告](../reports/v0.5.6/V056_grasp.md) |
| V0.5.6 补充（一） | [原始 INTACT 复现与双臂适配](v0.5.6/) | `protocol90.py`、`original90.py`、`pushrun90.py`、`fitrun92.py`、`pairrun93.py`、`review94.py`、`red95.py` | [报告](../reports/v0.5.6/V056_original.md) |
| V0.5.6 | [配对复验、参考与时钟、少样本与遗忘](v0.5.6/) | `protocol81.py`、`confirm82.py`、`transfer83.py`、`motion84.py`、`control85.py`、`review88.py` | [报告](../reports/v0.5.6/V056.md) |
| V0.5.5 | [实测位置反馈、切换、失手、隐状态前向与迁移](v0.5.5/04_feedback/) | `protocol72.py`、`screen72.py`、`analysis72.py`、`transfer75.py`、`review78.py` | [补充报告（三）](../reports/v0.5.5/V055_feedback.md) |
| V0.5.5 | [参考与尺度、困难纠正、物体预测和时序消融](v0.5.5/03_dynamics/) | `fitpilot68.sh`、`pipeline69.sh`、`dynamics69.py`、`score69.py`、`clock70.py`、`review70.py` | [补充报告（二）](../reports/v0.5.5/V055_dynamics.md) |
| V0.5.5 | [双臂抓放、目标条件与逆动力学消融](v0.5.5/02_closed_loop/) | `design65.py`、`sensor65.py`、`net65.py`、`fit65.py`、`screen66.sh`、`audit66.py` | [补充报告](../reports/v0.5.5/V055_closed_loop.md) |
| V0.5.5 | [逐项放开右腕位姿和三任务全动作联合训练](v0.5.5/01_authority/) | `launch62.sh`、`launch63.sh`、`compare63.py`、`run62.py`、`actor62.py`、`inverse64.py` | [首轮报告](../reports/v0.5.5/V055.md) |
| V0.5.4 | [同状态续跑至收手与六动作学习](v0.5.4/09_full_recovery/) | `study61.py`、`finish61.py`、`pipeline61.py`、`fitvalue61.py`、`verify61.py` | [整局恢复对照](../reports/v0.5.4/V054_full_recovery.md) |
| V0.5.4 | [同状态恢复决策与整局消融](v0.5.4/08_recovery/) | `study60.py`、`branch60.py`、`fitvalue60.py`、`online60.py`、`score60.py` | [自主恢复实验](../reports/v0.5.4/V054_recovery.md) |
| V0.6 | [分层规划与统计协议](../v06/) | `protocol60.py` | [设计方案](../reports/v0.6/V06.md) |
| 跨版本 | [共享入口](shared/) | `env.sh`、`train.py`、`diagnose.py` | [项目说明](../README.md) |

## 运行与部署

本地在仓库根目录使用 Python 3.10 或以上版本。按原文件名启动即可加载跨版本依赖。训练和仿真仍需各自的环境及数据。离线核验脚本依赖本机已取回的 `results/`，公开仓库不含这些原始结果。

```powershell
python -B -m experiments list study
python -B -m experiments verify_report51.py
python -B -m experiments test test_edge56 test_score56
python -B -m unittest experiments.test_layout
```

在交互式 Python 中，可先运行 `import experiments; experiments.activate()`，再按原模块名导入。路径变更只作用于当前 Python 进程。

[部署脚本](../deploy.ps1) 打包时将各版本源码按原名放在同一层，A10 上继续用 `python src/...` 和 `bash src/...`。同名文件会中止打包。仓库根目录临时开发的 Python 和 Shell 文件也会随部署打包，上传前请检查文件清单。项目数据、权重、缓存、日志、回放及本地连接配置均不在打包目录中。

```powershell
# 仅生成本地压缩包，不访问服务器
./deploy.ps1 -Stage sync -BundleOnly
# 核对后按原流程同步到已配置的服务器
./deploy.ps1 -Stage sync
```

新增实验请在对应版本下建立目录，保留跨版本唯一的文件名，并在本表补上入口。共用的首轮脚本放在 `shared/`，避免在不同版本复制同一实现。
