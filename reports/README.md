# 实验报告索引

[实验报告与对话摘要写作规范](reference/REPORT_TEMPLATE.md)

[项目首页](../README.md) · [源码索引](../experiments/README.md) · [归档规范](../AGENTS.md#实验归档规范) · [20 项任务研发路线](reference/ManipArena_20任务研发路线_H-JEPA_INTACT.pdf)

按实验编号查找主报告，再从同一行进入复核指南、补充实验或静态图解。联合报告只存一份。表中的 V0.6 是设计方案，实验结果以各轮实测报告为准。

| 实验 | 报告或方案 | 补充材料与复核 |
|---|---|---|
| V0.1 | [数据检查、回放与时间对齐](v0.1/V01.md) | [V0.1 至 V0.4 训练与推理图解](v0.4/ManipArena_积木颜色匹配_INTACT_V0.1-V0.4_训练与推理图解.pdf) |
| V0.2 | [V0.2 至 V0.4 首轮训练对照](v0.2/V02_V04.md) | [数据检查与复现](v0.1/V01.md) |
| V0.3 | [INTACT 历史动作与误差累积](v0.3/V03_history.md) | [首轮联合对照](v0.2/V02_V04.md) |
| V0.4 | [重新观测](v0.4/V04_observe.md) · [识别、阶段与目标生成](v0.4/V04.md) · [轨迹约束与官方仿真](v0.4/V04_trajectory.md) | [完整报告 PDF](v0.4/V04_trajectory.pdf) · [抬升与撤臂曲线](v0.4/V04_release.svg) · [首轮联合对照](v0.2/V02_V04.md) |
| V0.4 扩展 | [布局 43](v0.4/V04_layout43.md) · [跨布局泛化](v0.4/V04_generalization.md) · [异常恢复](v0.4/V04_recovery.md) | [恢复实验代码对照](../experiments/v0.4/04_recovery/README.md) |
| V0.5 | [阶段历史、原子技能与独立验证](v0.5/V05.md) | [实验源码](../experiments/v0.5/) |
| V0.5.1 | [任务条件网络与指定目标抓取](v0.5.1/V051_V052.md) | 与 V0.5.2 首轮合并报告 |
| V0.5.2 | [Actor 解冻与消融](v0.5.1/V051_V052.md) · [成对示范与相对目标](v0.5.2/V052_supplement.md) | [训练说明](v0.5.2/train52.md) · [成对示范复核](v0.5.2/V052_pair_guide.md) |
| V0.5.3 | [夹持验证与重抓](v0.5.3/V053.md) · [长距离搬运与滑落](v0.5.3/V053_supplement.md) · [同状态恢复决策](v0.5.3/V053_recovery.md) | [首轮指南](v0.5.3/V053_guide.md) · [搬运补测指南](v0.5.3/V053_supplement_guide.md) · [恢复决策指南](v0.5.3/V053_recovery_guide.md) |
| V0.5.4 | [三任务优先级](v0.5.4/V054_priorities.md) · [三任务首轮实验](v0.5.4/V054.md) | [接口](v0.5.4/V054_interface.md) · [离线回放](v0.5.4/V054_replay.md) · [观测验证](v0.5.4/V054_vobs.md) · [复核指南](v0.5.4/V054_guide.md) |
| V0.5.4 | [绿块下探、双臂交接与五组配对实验](v0.5.4/V054_supplement.md) | [手位与关节曲线](v0.5.4/V054_supplement_diagnosis.svg) · [逐局复核，取回结果后可用](../results/runs/v054s2_report/pairs.html) |
| V0.5.4 | [自然失手、自主重抓与五组配对](v0.5.4/V054_regrasp.md) | [逐局对照，取回结果后可用](../results/runs/v054c_report/paired.html) · [实验代码](../experiments/v0.5.4/07_regrasp/) |
| 项目 | [科研工作流审计与 V0.5.5 回归](v0.5.5/V055_workflow.md) | [日常操作指南](reference/RESEARCH_WORKFLOW.md) · [项目科研技能](../.agents/skills/hjepa-research/SKILL.md) |
| V0.6 在线规划 | [两段预测与目标适配](v0.6/V06_control.md) | [四组在线对照](../experiments/v0.6/plan127.py) |
| V0.6 三任务 | [共享学习、遗忘与直接迁移](v0.6/V06_joint.md) | [三任务训练](../experiments/v0.6/mt128.py) · [开度复验](../experiments/v0.6/grip129.py) |
| V0.6 先导 | [用第一包动作预测抓放结果](v0.6/V06_pilot.md) | [候选排序图](v0.6/V06_pilot_rank.svg) · [实验代码](../experiments/v0.6/) |
| V0.5.7 | [三色积木的纯规则迭代与留出对照](v0.5.7/V057.md) | [逐局对照，取回结果后可用](../results/v057/index.html) · [实验代码](../experiments/v0.5.7/) |
| V0.5.7 演示 | [最终版 C 的单局逐帧录像与核验](v0.5.7/V057_movie.md) | [本地播放器，取回录像后可用](../results/v057/play_full.html) · [录制入口](../experiments/v0.5.7/hl_record.py) |
| V0.5.7 同步对照 | [同一布局下的 C 与 R12 抓放过程](v0.5.7/V057_compare.md) | [本地同步播放器，取回录像后可用](../results/v057/play_compare.html) · [网络录制入口](../experiments/v0.5.7/net_record.py) |
| V0.5.7 红块移位 | [伸手时将红块横移 3 厘米](v0.5.7/V057_shift.md) | [本地同步慢放，取回录像后可用](../results/v057/play_shift.html) · [扰动入口](../experiments/v0.5.7/shift_record.py) |
| V0.5.7 复查后移位 | [第 50 帧移开红块，比较 C 和 R12](v0.5.7/V057_shift50.md) | [本地同步慢放，取回录像后可用](../results/v057/play_shift50.html) · [扰动入口](../experiments/v0.5.7/shift50_record.py) |
| V0.5.7 新旧 C | [每五帧复查与对准后闭爪](v0.5.7/V057_follow.md) | [本地同步播放两局新录像](../results/v057/play_follow.html) · [控制器](../experiments/v0.5.7/hl_c.py) · [核查程序](../experiments/v0.5.7/follow_review.py) |
| V0.5.6 补充（八） | [黄块抓空与正逆动力学](v0.5.6/V056_spatial.md) | [闭环配对图](v0.5.6/V056_spatial_paired.svg) · [训练模型](../experiments/v0.5.6/dyn122.py) · [统计](../experiments/v0.5.6/stats124.py) |
| V0.5.6 补充（七） | [实测反馈、参考轨迹与 INTACT 正逆动力学](v0.5.6/V056_feedback.md) | [16 组闭环配对](v0.5.6/V056_feedback_paired.svg) · [动力学训练](../experiments/v0.5.6/dyn116.py) · [分支复核](../experiments/v0.5.6/branch120.py) |
| V0.5.6 补充（七） | [手位反馈与跨包误差预实验](v0.5.6/V056_feedback_preflight.md) | [CPU 回放与核验](../experiments/v0.5.6/response119.py) · [正式对照协议](../experiments/v0.5.6/protocol116.py) |
| V0.5.6 补充（六） | [物体相对动作、残差与双手间距](v0.5.6/V056_relative.md) | [成功与近距对照图](v0.5.6/V056_relative_paired.svg) · [实验代码](../experiments/v0.5.6/) |
| V0.5.6 补充（五） | [多跨度目标、手物关系与动作可执行性](v0.5.6/V056_adapter.md) | [两组闭环对照图](v0.5.6/V056_adapter_results.svg) · [实验代码](../experiments/v0.5.6/) |
| V0.5.6 补充（四） | [无目标图像的目标生成与动作响应](v0.5.6/V056_goal.md) | [目标替换对照图](v0.5.6/V056_goal_audit.svg) · [实验代码](../experiments/v0.5.6/) |
| V0.5.6 补充（三） | [前段误差、三色抓取与动力学消融](v0.5.6/V056_switch.md) | [整局配对差](v0.5.6/V056_switch_paired.svg) · [实验代码](../experiments/v0.5.6/) |
| V0.5.6 补充（二） | [红块抓取、三因素与动力学消融](v0.5.6/V056_grasp.md) | [红块与整局配对图](v0.5.6/V056_grasp_pairs.svg) · [实验代码](../experiments/v0.5.6/) |
| V0.5.6 补充（一） | [原始 INTACT、PushT 机制复现与双臂配对](v0.5.6/V056_original.md) | [六项配对差](v0.5.6/V056_original_pairs.svg) · [实验代码](../experiments/v0.5.6/) |
| V0.5.6 | [前向监督复验、参考与时钟依赖、三任务遗忘](v0.5.6/V056.md) | [配对复验](v0.5.6/V056_pairs.svg) · [迁移与遗忘](v0.5.6/V056_transfer.svg) · [实验代码](../experiments/v0.5.6/) |
| V0.5.5 | [手位反馈、技能切换、动力学消融与跨任务迁移](v0.5.5/V055_feedback.md) | [按种子](v0.5.5/V055_feedback_seeds.svg) · [配对差图](v0.5.5/V055_feedback_pairs.svg) · [实验代码](../experiments/v0.5.5/04_feedback/) |
| V0.5.5 | [参考、时序、物体预测与动力学独立贡献](v0.5.5/V055_dynamics.md) | [逐布局图](v0.5.5/V055_dynamics_layouts.svg) · [配对差图](v0.5.5/V055_dynamics_pairs.svg) · [实验代码](../experiments/v0.5.5/03_dynamics/) |
| V0.5.5 | [双臂示范、跨域校准和三色闭环消融](v0.5.5/V055_closed_loop.md) | [下探诊断](v0.5.5/V055_closed_loop_dip.svg) · [逐布局图](v0.5.5/V055_closed_loop_pairs.svg) · [配对差图](v0.5.5/V055_closed_loop_results.svg) · [实验代码](../experiments/v0.5.5/02_closed_loop/) |
| V0.5.5 | [双臂五步动作生成与三任务联合训练](v0.5.5/V055.md) | [仿真逐局图](v0.5.5/V055_layouts.svg) · [离线消融图](v0.5.5/V055_effects.svg) · [实验代码](../experiments/v0.5.5/01_authority/) |
| V0.5.4 | [同状态直至整局的恢复实验](v0.5.4/V054_full_recovery.md) | [九组配对表，取回后可用](../results/runs/v054e_report/paired.html) · [实验代码](../experiments/v0.5.4/09_full_recovery/) |
| V0.5.4 | [闭爪滑落、双臂避让与自主恢复](v0.5.4/V054_recovery.md) | [整局配对表，取回后可用](../results/runs/v054d_report/paired.html) · [实验代码](../experiments/v0.5.4/08_recovery/) |
| V0.6 设计 | [H-JEPA 分层规划与 INTACT 技能控制](v0.6/V06.md) | [架构图](v0.6/architecture.svg) · [PDF](v0.6/V06.pdf) · [HTML](v0.6/V06.html) · [统计协议](../v06/) |

## 阅读与复核

- 历史报告保留当轮实验条件和结论。先核对评估对象、样本数和环境，再跨版本比较。离线误差、单块夹持、完整分拣与真机得分分别报告。
- 报告中的 `results/` 链接指向仓库根目录的本地结果副本。GitHub 不存放这些原始数据、日志和回放。PDF 和 HTML 为归档快照，更新以 Markdown 为准。
- `V04.md` 和 `V04_recovery.md` 按原文归档，文中的旧链接按原目录编写。可直接查阅[恢复代码对照](../experiments/v0.4/04_recovery/README.md)，或在仓库根目录运行 `python -B -m experiments v04-links`，打开 `tmp/v04-links/` 内带有本地链接的阅读副本。
- 本地从项目根目录运行 `python -B -m experiments list`，按历史脚本名定位文件。复核已取回的数据可运行 `python -B -m experiments verify_report45.py`。
