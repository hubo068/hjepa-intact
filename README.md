# H-JEPA + INTACT · ManipArena 积木颜色匹配

[实验报告与对话摘要写作规范](reports/reference/REPORT_TEMPLATE.md)

[按实验编号浏览报告](reports/README.md) · [按实验编号浏览代码](experiments/README.md) · [本地运行与 A10 打包](experiments/README.md#运行与部署) · [V0.6 规划代码](v06/)

按相同版本号查找 `reports/` 中的报告和 `experiments/` 中的代码。部署包保留 A10 原有的 `docs/` 和 `src/` 布局。`results/` 下的回放、图表和逐局数据仅在本地取回结果后可用。

**[自主科研工作流](reports/reference/RESEARCH_WORKFLOW.md)**　[项目审计与 V0.5.5 回归](reports/v0.5.5/V055_workflow.md)覆盖 1,200 局、136,800 个动作包，含断点与故障演练。新实验从 `deploy.ps1 -Stage research` 进入。

**[V0.6 规划闭环](reports/v0.6/V06_control.md)**　200 局。H-JEPA 经目标适配器进入五步动作链。正式阶段 H0 配 I11 为 30/40，H-JEPA 配 I11 为 26/40，规划增益未证实。

**[V0.6 三任务联合学习](reports/v0.6/V06_joint.md)**　积木和按钮的离线误差下降，150 局直接跨域闭环均未成功。四锚点开度映射只完成离线复核。

**[V0.6 先导 · 四时距预测与候选排序](reports/v0.6/V06_pilot.md)**　回顾留出 10 个布局，预测组首块 45/50、整局 21/50，对照 44/50、22/50。未证实收益，子目标尚未在线驱动低层。

**[V0.5.7 · 三色积木纯规则迭代](reports/v0.5.7/V057.md)**　20 个新布局中，初版整局通过 4/20，两轮改写后通过 15/20，配对新增 11 局、丢失 0 局。仅限延长观察的 Isaac Sim，该批次只比较规则版本。[逐局画面与评分，取回结果后可用](results/v057/index.html)

[最终版 C 的单局逐帧录像与核验](reports/v0.5.7/V057_movie.md) · [本地播放完整抓放过程](results/v057/play_full.html)

[同一布局下的启发式 C 与神经策略 R12](reports/v0.5.7/V057_compare.md) · [本地同步播放两侧录像](results/v057/play_compare.html)

[伸手时把红块移开 3 厘米，C 和 R12 能跟上吗？](reports/v0.5.7/V057_shift.md) · [本地同步播放扰动过程](results/v057/play_shift.html)

[复查结束后，第 50 帧再移开红块](reports/v0.5.7/V057_shift50.md) · [本地同步慢放](results/v057/play_shift50.html)

[新版 C 每五帧复查与对准后闭爪](reports/v0.5.7/V057_follow.md) · [控制器](experiments/v0.5.7/hl_c.py) · [本地同步播放两局新录像](results/v057/play_follow.html)

**[V0.5.6 补充（八）· 黄块抓空与动力学](reports/v0.5.6/V056_spatial.md)**　400 局。正式阶段 I11 黄块搬运 31/40，整局 25/40，BC 整局 28/40。七项检验均未证实动力学独立增益。

**[V0.5.6 补充（七）· 840 局反馈与动力学对照](reports/v0.5.6/V056_feedback.md)**　20 个新布局、两个种子。Robust 为 30/40，参考从 12.5% 降至 6.25% 后为 15/40。从头训练仅前向组为 3/40，双损失与 BC 均为 0/40，尚未证实动力学的独立整局收益。

**[V0.5.6 补充（七）· 手位反馈预实验](reports/v0.5.6/V056_feedback_preflight.md)**　A10 重放 10 条开发示范。给手位加入 ±6 毫米偏移后，R12 的第五步水平指令响应从固定反馈头时的 4.209 降至 3.328 毫米。结果仅限单包 CPU 诊断。

**[V0.5.6 补充（六）· 物体相对动作与双手间距](reports/v0.5.6/V056_relative.md)**　560 局完成。20 个新布局、两个种子下，直接把 G6 参考从 25% 降到 12.5% 为 0/40，匹配残差训练反馈头 T12 和相对坐标 R12 均为 28/40，零参考 D0 为 7/40。未证实单独重算尺度、相对坐标或间距损失带来整局增益。

**[V0.5.6 补充（五）· 保留 C101 的目标生成和参考消融](reports/v0.5.6/V056_adapter.md)**　新布局配对中，保留 25% 参考的 G6 完成 28/40 局，C101 完成 15/40 局。相同 G6 权重降到 12.5% 和零参考均为 0/40。组合有收益，各监督项的独立增益仍待验证。

**[V0.5.6 补充（四）· 无目标图像的可执行目标诊断](reports/v0.5.6/V056_goal.md)**　六份已有权重离线复验。C101 使用预测目标时位置误差为 3.513 毫米，零意图为 5.725 毫米。改变抓点时主要由参考轨迹响应。新目标接口已接通梯度，尚未训练或做新闭环。

**[V0.5.6 补充（三）· 前段误差、三色抓取与动力学消融](reports/v0.5.6/V056_switch.md)**　900 局已完成。30 个新布局、三个训练种子，Stable 整局 33/90，C101 为 36/90。局部逆向已切断后继跟踪误差路径，七项 Holm 检验均未确认独立增益。

**[V0.5.6 补充（二）· 红块抓取与动力学消融](reports/v0.5.6/V056_grasp.md)**　400 局已完成。主对照 Full 红块抓起 38/40，三色整局 17/40，Split 19/40、I00 21/40、BC 22/40。四项抓取指标达标，前向和局部逆向的独立收益尚未证实。

**[V0.5.6 补充（一）· 原始 INTACT 机制与双臂适配](reports/v0.5.6/V056_original.md)**　原域小批训练与核心计算复核通过。20 个新布局、480 局中，三色完整事件 Hand 0/40、Split 16/40、I00 17/40、BC 13/40。Hand 首块接近和下降偏差明显，尚未证实动力学独立收益。

**[V0.5.6 · 前向监督复验、参考与时钟依赖、三任务遗忘](reports/v0.5.6/V056.md)**　在 70 个新根布局、1,050 局主对照中，固定进度和 25% 参考下 Fwd 交接成绩较 I00 提高 7.1 个百分点，较 BC 提高 9.4 个百分点。连续事件两项未过校正。无参考且学习进度的三组均为 0/10。另见[跨任务迁移与遗忘](reports/v0.5.6/V056_transfer.svg)。

**[V0.5.5 补充（三）· 实测反馈与动力学归因](reports/v0.5.5/V055_feedback.md)**　[50 个新布局、5 个训练种子](reports/v0.5.5/V055_feedback_seeds.svg)上，前向隐状态与物体联合监督从 114/250 提升到 145/250。[12 项主比较](reports/v0.5.5/V055_feedback_pairs.svg)中仅这一项通过校正。学习式技能切换退化，水果和按钮仅验证了离线迁移。

**[V0.5.5 补充（二）· 参考轨迹、技能时钟与动力学消融](reports/v0.5.5/V055_dynamics.md)**　参考系数降到一半后，[40 个新布局、四个种子](reports/v0.5.5/V055_dynamics_layouts.svg)上 Split 通过 106/160，BC 97/160，I00 91/160。[八项配对比较](reports/v0.5.5/V055_dynamics_pairs.svg)经校正均未达显著。20 步失手预测漏掉全部 30 个正窗口。

**[V0.5.5 补充（一）· 从双臂示范到三色分拣闭环](reports/v0.5.5/V055_closed_loop.md)**　固定分臂与技能时序，按 [20 个布局、三个种子](reports/v0.5.5/V055_closed_loop_pairs.svg) 验证完整 5×14 动作。仅动作监督的 INTACT 结构通过 45/60，分头版 43/60，BC 39/60。[配对检验](reports/v0.5.5/V055_closed_loop_results.svg)尚未确认动力学的独立收益。[关节余量调整](reports/v0.5.5/V055_closed_loop_dip.svg)修复一个下探现场，未稳定提高整局成绩。

**[V0.5.5 首轮 · 双臂五步动作生成与三任务联合训练](reports/v0.5.5/V055.md)**　[积木仿真逐布局对照](reports/v0.5.5/V055_layouts.svg)检查旧控制器把右腕交还给网络后会发生什么。[积木、水果、按钮联合训练](reports/v0.5.5/V055_effects.svg)已输出完整双臂动作包。36 条验证轨上，完整 INTACT 比同结构直接监督组的位置误差高 0.057 毫米，尚未证实联合机制的独立收益。

**[V0.5.4 补充实验（四）· 从失手现场跑到双臂收回](reports/v0.5.4/V054_full_recovery.md)**　100 个新布局中，首次继续通过 73 局，固定恢复和加入 INTACT 特征的恢复头各通过 81 局，去特征平均 80 局。新增成功全部来自绿块，尚未证明 Actor 特征的独立贡献。[九组配对表，取回后可用](results/runs/v054e_report/paired.html)

**[V0.5.4 补充实验（三）· 闭爪滑落、双臂避让与自主恢复](reports/v0.5.4/V054_recovery.md)**　在 12 个新失手现场实跑 36 条动作分支，4 个现场只有重抓成功，8 个现场三种动作都失败。40 个新布局、240 局 Isaac Sim 延长回合中，无干预 22/40，固定恢复加让行 26/40，带和不带 Actor 特征的学习式恢复均为 25/40。尚未证实自主恢复的独立整局增益。新布局无干预组的两次闭爪滑落均被检出，其中一次误判为抓空，双臂指令限位减少，仍有实测间距过小的情况。[六组逐局对照，取回后可用](results/runs/v054d_report/paired.html)

**[V0.5.4 补充实验（二）· 自然失手、自主重抓与五组配对](reports/v0.5.4/V054_regrasp.md)**　40 个新布局、3 个训练种子，520 局 Isaac Sim 延长回合。几何 28/40、末点插值 48/120、BC 49/120、冻结 INTACT 69/120、微调 INTACT 66/120。微调相对 BC 和末点插值有提升，仍落后几何，未证实解冻带来额外收益。自然滑落仅 8/34 触发重抓，微调 601 开关恢复均过 23/40。下一步优先补闭爪滑落识别和重抓时双臂避让。[逐局对照，取回后可用](results/runs/v054c_report/paired.html)

**[V0.5.4 补充实验 · 绿块下探、双臂交接与五组配对](reports/v0.5.4/V054_supplement.md)**　关节接近限位后，实测手位先下降，持有阶段用这个低位继续生成动作。新布局中，微调 INTACT 采用原控制通过 9/20，稳腕稳高后 13/20，再加先抬后撤 16/20，间距保护降到零。使用相同错峰时序和控制权限的五组对照中，几何、末点插值、BC、冻结与微调 INTACT 分别通过 13、10、10、14、14 局，尚未证明微调的独立增益。以上均为 Isaac Sim 延长回合。[下探诊断图](reports/v0.5.4/V054_supplement_diagnosis.svg) · [逐局复核，取回后可用](results/runs/v054s2_report/pairs.html)

**[V0.5.4 首轮实验 · 完整抓放、三色分拣与跨任务基线](reports/v0.5.4/V054.md)**　指定红、绿单块放置并撤臂，几何与混合各通过 32/40。三色新布局延长回合完整通过 **11/20 与 10/20**，恢复相同参考位姿后为 **9/20 与 7/20**。原版提前终止复核各 7/10。混合组有 4 次主判据通过但绿块随手下探，尚未证明 INTACT 独立增益。单苹果入篮、给定顺序按钮接触已建立仿真基线。新夹持验证器在旧分支旁路复核中未超过原版。下一步先排查拾取转搬运时的下探命令和双臂干涉，再做同权限动作消融。未提交真机，45 条盲测仍封存。

[三色逐局对照](results/runs/v054_report/sort.html) · [绿块高度诊断](results/runs/v054_report/continuity.svg) · [三任务实测图](results/runs/v054_report/montage.png) · [复核指南](reports/v0.5.4/V054_guide.md) · [观测接口](reports/v0.5.4/V054_interface.md) · [离线回放](reports/v0.5.4/V054_replay.md) · [夹持验证器](reports/v0.5.4/V054_vobs.md)

**[V0.5.3 同状态恢复实验 · 边缘抓取、恢复动作价值与独立贡献](reports/v0.5.3/V053_recovery.md)**　A10 官方仿真右臂单块搬运。120 个新布局、两档接近速度，位置反馈把首抓从 120/240 提至 164/240。新恢复头与去掉 INTACT 隐特征组均为 **234/240**，旧头加验证器统一放行为 **237/240**。行程预测平均绝对误差降低 10.06 毫米，未证明成功率增加。另做 40 个布局的连续执行复核，78/80 对 77/80。额外 40 个独立边缘布局，三组首抓 62、75、79 / 80。下一步处理手部下降时的误干预、扩充两种重抓成败不同的状态，推进完整放置与撤臂。45 条真机盲测继续封存。

[逐局查看](results/runs/v53d_report/viewer.html) · [三分支实测图](results/runs/v53d_report/cases.png) · [训练和复核指南](reports/v0.5.3/V053_recovery_guide.md) · [V0.5.4 起的三任务优先级](reports/v0.5.4/V054_priorities.md)

**[V0.5.3 前轮补充报告 · 搬运失手、恢复策略与多种子消融](reports/v0.5.3/V053_supplement.md)**　原有两例漏重抓在旧布局复跑时均已修复。20 个新布局 × 两档速度 × 三个训练种子，六组配对共 720 局。完整组由首抓 **82/120** 恢复到 **118/120**，去掉恢复头中的 INTACT 特征同样为 **118/120**。均值模板 117，BC 116，固定重抓 115，冻结 Actor 110。各项主比较均未证实独立增益。额外 160 局弱夹持挑战单列。37 条开发分离事件中有 27 条严格滑落，训练与验证分开归档。下一步优先处理验证器与决策头冲突、边缘抓取及失手后的动作选择。范围为官方仿真中的右臂单块搬运。45 条真机盲测轨迹仍封存。

[逐局交互复核](results/runs/v53b_report/viewer.html) · [六组对照](results/runs/v53b_report/ablation.png) · [自主恢复实例](results/runs/v53c_report/example.png) · [开发回放](results/runs/v53b_dev_report/cases.mp4) · [失手样本索引](results/runs/v53b_dev_report/bank.csv) · [复核指南](reports/v0.5.3/V053_supplement_guide.md)

**[V0.5.3 实验报告 · 独立夹持验证、目标移动与重抓消融](reports/v0.5.3/V053.md)**　A10 官方 `sort_blocks` 仿真中，指定红块或绿块，右臂首次抓取后最多重试一次。40 个新布局四组配对。联合微调从 **21/40** 提高到 **38/40**，均值模板 **39/40**，冻结 Actor **36/40**，BC **34/40**。重试挽回 17 次失败，两次误判持有导致漏重试。未证实本轮更新 Actor 独立改善成功率。首抓验证器判对 149/160，新增判对全部来自人为松爪。两次未主动松爪的重抓分离均被误判为抓空。下一步优先补闭爪前复查和搬运中自然滑落样本。未测三色整局，45 条真机测试轨迹继续封存。

[交互复核 40 个布局](results/runs/v053_report/viewer.html) · [四路同步回放](results/runs/v053_report/cases.mp4) · [主试验对照图](results/runs/v053_report/ablation.png) · [红块失手复查](results/runs/v53aux_report/case.png) · [实验与复核](reports/v0.5.3/V053_guide.md)

**[V0.5.2 补充报告 · 成对示范、目标相对动作和 INTACT 消融](reports/v0.5.2/V052_supplement.md)**　A10 官方 `sort_blocks` 仿真新增 200 次示范、720 次评测。固定右臂、前视定位和阶段节奏，联合微调组在两批各 20 个新布局上分别稳定抓对 **40/40、38/40**，末 25 步连续持有 **37/40、36/40**。两批均无提前闭爪和稳定错色。比直接行为克隆多抓对 10 次、5 次，只有主试验的差异通过校正检验。平均模板也抓对 39/40，尚不能确认预训练或解冻 Actor 独立提高了抓取成功率。下一步区分抓空、手部下降与积木脱离，验证扰动后的持有与重抓。尚未验证三色整局和真机，45 条真机测试轨迹继续封存。

[逐布局对照](results/runs/v052p_diagnostics/matrix.png) · [成对示范](results/runs/v052p_report/demonstrations.mp4) · [主试验交互复核](results/runs/v052p_report/viewer.html) · [六路回放](results/runs/v052p_report/comparison.mp4) · [失效对比](results/runs/v052p_diagnostics/loss.png) · [数据与复现](reports/v0.5.2/V052_pair_guide.md)

**[V0.5.1 与 V0.5.2 首轮实验报告 · 指定颜色抓取、INTACT Actor 解冻与消融](reports/v0.5.1/V051_V052.md)**　A10 已接通任务条件网络，完成 96 局分拣、720 次指定抓取。相比只调条件头，联合微调使仿真离线误差下降 20.4%，完整动作抓对从 1/40 到 2/40，未证明稳定增益。几何参考为 37/40。仅让模型控制夹爪时，联合微调抓对 18/20，末次仍持有 12/20。当时的后续任务是补同起点红绿成对示范，统一开度标定，解决对准、提前闭爪和持有。未上真机，45 条测试轨迹继续封存。

[交互复核与曲线](results/runs/v051_report/viewer.html) · [抓取消融图](results/runs/v051_report/ablation.png) · [六路回放](results/runs/v051_report/comparison.mp4) · [错色案例](results/runs/v051_report/case5052962.png) · [每次抓取](results/runs/v051_report/picks.csv)

**[V0.5 实验报告 · 阶段历史、原子技能、独立验证与 INTACT 消融](reports/v0.5/V05.md)**　A10 官方 `sort_blocks` 仿真共 656 局。按两处均关闭、仅改五步轨迹、仅辅助恢复、两处均开启的顺序，预先固定的 100 个布局分别通过 **76、72、77、73** 个。补齐第 20 步积木位姿一致的 100 个布局后分别通过 **83、77、83、79** 个。两份分析共享 75 个布局。连续历史改善离线阶段判断，当前 INTACT 的两种用法仍未显示稳定的整局增益。建议以末点插值、36 维恢复头和夹持保护作为后续仿真基线，优先解决黄纸定位、抓取对准和翻转误判。尚未实机验证，45 条测试轨迹继续封存。

[主试验四组对照](results/runs/v050_report/paired100.png) · [位姿匹配后对照](results/runs/v050_report/settled100.png) · [逐布局明细](results/runs/v050_report/factorial.csv) · [落稳筛选](results/runs/v050_report/settle.csv) · [错放与重抓](results/runs/v050_report/retry.mp4) · [翻转误判](results/runs/v050_report/height.png) · [离线消融](results/runs/v050_report/offline.png)

**[V0.4 实验报告 · 自动换臂、失手恢复与五轮随机对照](reports/v0.4/V04_recovery.md)**　布局 49270 换向直抓、先清障、桌面中转分别用 406、408、596 步完成。58570、69676 共 8 次指定复测全部通过，未复现历史侧翻。用 743 个仿真检查点训练恢复头，保持 INTACT 主干冻结。五轮共 20 个新布局，几何控制和固定等待各完成 17 个，原 INTACT 恢复头完成 13 个。加入夹持保护后，在最后两轮新布局完成 8/8，与几何和固定等待打平。当前保留几何控制作为仿真基线，下一步重点处理双块同抓、侧翻漏报和重抓前的双臂可达性。

[三条抓取路线](results/runs/v045_report/routes.mp4) · [滑落与重抓](results/runs/v045_report/contact.mp4) · [弱夹持](results/runs/v045_report/weak.mp4) · [夹持保护对比](results/runs/v045_report/paired.png) · [前三轮](results/runs/v045_report/random.csv) · [后两轮](results/runs/v045_report/confirm.csv)

**[上一轮实验报告 · 随机布局泛化、异常恢复与 INTACT 对照](reports/v0.4/V04_generalization.md)**　使用 12 个布局开发，再取 12 个新布局评估。规则和 INTACT 双模块都通过 9/12，成功布局相同。错色与初始前视遮挡均能恢复。布局 731 的一次补充试验在绿块自然滑落后第 589 步完成。13 次模型恢复建议都选择等待，尚未观察到额外成功率收益。这一轮使用的布局、控制器和模型参与方式与本轮不同。

[自然滑落恢复](results/runs/v044_report/transfer.mp4) · [错色与遮挡恢复](results/runs/v044_report/recovery.mp4) · [实测高度与报警](results/runs/v044_report/recovery.png) · [新布局统计](results/runs/v044_report/generalization.csv)

**[早期实验报告 · 布局 43](reports/v0.4/V04_layout43.md)**　已在 A10 的官方 `sort_blocks` 环境完成跨侧分拣。倾斜抓取首次用 552 步，双臂经桌面中转首次达标用 577 步。故意偏抓 80 毫米后，机器人重新定位并重抓，用 589 步完成分拣。INTACT 已用于五步轨迹的中间动作修正，尚未显示优于几何控制或末点插值。

[布局 43 四段回放](results/runs/cross43_20261227_tilt1/layout43.mp4) · [实测高度曲线](results/runs/cross43_20261227_tilt1/evidence.png)

**[前期完整实验报告](reports/v0.4/V04_trajectory.md)**　默认布局下，视觉几何控制器两次均完成三色分拣，各用 495 步。单独的物理回放补完松爪和撤臂，三块仍在对应色纸上。此前 INTACT 直接控制同一布局的成绩为 0/2。

[官方成功回放](results/runs/sort04_20261227_201558/observations.mp4) · [抬升与撤臂曲线](reports/v0.4/V04_release.svg) · [识别、阶段与目标模型首轮报告](reports/v0.4/V04.md)

**前期跨布局诊断**　用官方环境构建器指定布局时，46 号布局通过。43 号布局原先垂直抓取时左臂距黄块抓取指令仍有 97.92 毫米，本轮改为 52° 俯角后降至约 0.16 毫米。绿纸在 11 个复位布局的 33 张检查图中均检出，定位误差中位数为 4.45 毫米。尚未实机验证。

首轮离线首选是使用两次实测状态的视觉行为克隆，45 条验证轨迹的归一化动作 MAE 为 **0.04987**，同条件的五步目标 INTACT 为 **0.05203**。离线误差与上述仿真分拣结果分开统计。

首轮记录　[数据检查和回放](reports/v0.1/V01.md) · [联合训练对照](reports/v0.2/V02_V04.md) · [历史动作与误差](reports/v0.3/V03_history.md) · [重新观测](reports/v0.4/V04_observe.md)
