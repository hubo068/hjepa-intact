# H-JEPA + INTACT 日常科研工作流

适用范围为主项目的离线训练、MuJoCo、Isaac Sim 研究任务和 CPU 工程演练。由助手按[项目规范](../../AGENTS.md)和[项目技能](../../.agents/skills/hjepa-research/SKILL.md)实施。首次审计及可查实例见[实测报告](../v0.5.5/V055_workflow.md)。严禁用示例统计代替机器人任务成绩。

## 1　每次接手先恢复现场

1. 在项目根目录检查 Git 分支、未提交修改、上轮报告、旧版分卡回执和任务授权。新运行先执行 `./deploy.ps1 -Stage research -Action inventory`。返回 A10 主项目中每个运行目录、冻结摘要、活动节点、锁、存活状态、尝试数、验收数、最近事件与剩余额度。活动日志存在时还显示大小和距上次写入的秒数。旧版直接启动的作业需要另外检查进程、日志和分片。不要为观察状态启动第二份实验。
2. 用 `./status.ps1 -ResearchId <运行标识>` 查看某个 A10 任务，或用 `./deploy.ps1 -Stage research -Action status -ResearchId <运行标识>` 查看本地。执行标识只能用小写字母开头的 3 至 61 位小写字母、数字或下划线。重复接续沿用同一标识和首次冻结的摘要。不要换名绕过锁或预算。
3. 用原始划分和历史证据确认研究目标。将假设、对照、主指标、拒绝标准、样本单位、原始来源、适用域、资源授权、失败处理和下一步写进计划。明确任务成功和工程验收的区别。重大路线变更、预算扩大或开放新权限交用户决定。

| 读到的状态 | 处理方式 |
|---|---|
| frozen | 核对计划文件及授权。只允许使用此次生成的完整 SHA-256 |
| running 或 detached | 检查双锁、进程和日志变化。后者表示调度器已退出且工作进程仍持锁。等工作进程退出，不能根据日志时间强制解除锁 |
| interrupted | 确认两把锁已释放，使用相同摘要接续，先核对原回执 |
| blocked 或 inspect | 查失败节点、原因、日志、版本和预算。保留现场，修复有证据的工程问题。损坏原件没有可信副本时阻断相关分支 |
| done | 已有运行端验收。还要完成本地交付检查。复用前复查完整性，不因分数低补跑 |
| accepted | 本地历史回归已通过。按版本目录查看 gate.json、故障案例和统计 |

## 2　日常入口与权限

入口是 [deploy.ps1](../../deploy.ps1) 和 [PowerShell 桥接](../../experiments/shared/research/science_bridge.ps1)。Python 3.11 及以上，本机需要 NumPy、Node 与 sharp，个人技能从用户目录 `.codex/skills` 或 `HJEPA_SKILLS` 定位。可用 `HJEPA_PYTHON` 指定解释器。A10 沿用项目连接配置和 Python 环境。所有入口从本项目根目录执行。原始示范只读。连接信息、数据、日志、回执和模型均不入公开 Git。

以下是可独立运行的本机 CPU 演练。仅在这个示例标识从未用过时生成清单。它训练两个微型解析模型，故意保留失败。实际实验由助手在对应版本目录提供技能、训练、评分和验证代码及计划。

```powershell
$id = 'demo_new_cycle'
python -B -m experiments science_example.py --id $id --out "tmp/$id.json"
$freeze = ./deploy.ps1 -Stage research -Action freeze -Plan "tmp/$id.json" -ResearchId $id | ConvertFrom-Json
$sha = $freeze.plan_sha256
./deploy.ps1 -Stage research -Action run -ResearchId $id -Approve $sha
```

A10 的第一步是检查 inventory 及旧任务。只在确实有版本更新且没有未完成任务时，运行 `./deploy.ps1 -Stage research -Action install`，校验白名单内的工作流模块并备份被替换的旧文件。实验脚本和依赖必须事先部署至项目 src 并核对，install 不上传新模型或其他版本源码。下列示例使用独立的远端 CPU 演练标识。实际训练运行前必须用获准的方案和预算替换示例。

```powershell
$id = 'demo_remote_cycle'
python -B -m experiments science_example.py --id $id --out "tmp/$id.json" --flat
$freeze = ./deploy.ps1 -Stage research -Action freeze -Remote -Plan "tmp/$id.json" -ResearchId $id | ConvertFrom-Json
$sha = $freeze.plan_sha256
./deploy.ps1 -Stage research -Action run -Remote -ResearchId $id -Approve $sha
./status.ps1 -ResearchId $id
```

运行端确认 done 后执行 `./fetch.ps1 -ResearchId $id -Approve $sha`。它核对运行状态、三份证据及进度摘要，取回六个白名单文件并自动执行个人技能检查。重新连接时从首次冻结记录恢复变量，核对摘要再调用 run 或 fetch。收到 PID 只说明提交了命令。上面两段的摘要是版本绑定，不授予额外权限。

**会话断开后**，A10 已启动的 nohup 调度器可继续执行冻结依赖链、收集退出状态、有限重试、运行端评分核对和记账。工作进程独立持锁。调度器本身崩溃、机器重启或确定性代码错误需要下次接续。没有安装系统服务或后台常驻 Codex。本地取回、个人技能、代码修复、研究解释、报告审阅与 GitHub 发布要有可用的本机执行环境和助手会话。

## 3　新实验如何接入

以 [science_example.py](../../experiments/shared/research/science_example.py) 的 plan 和 execute 作为可执行样板。新版本代码放在对应实验目录，不改旧版锁定的脚本。依赖、模块与数据都必须列入输入清单，数据量大时使用带逐文件摘要且由任务再次校验的索引。根目录与版本路径见[代码索引](../../experiments/README.md)。

- 计划的顶层有 run_id、inputs、budget、tasks、research。tasks 按依赖顺序声明 id、needs、script、args、outputs、cost、attempts、derived。可信前台 Python 脚本须同步等待训练或评测完成，核对预实验标准，写出真实可查的成果后退出。禁止只启动后台子任务就申报成功。
- 五个阶段是 unit、pilot、fit、evaluate、verify，后者必须依赖前者。可把独立布局批、训练种子、权重和评测分片拆成更小的有预算节点，并用聚合节点绑定各阶段。接续粒度是任务节点。大模型在节点内部另存优化器、采样器、随机状态和迭代位置，脚本自行校验和恢复。未提供这些信息时不声称能精确恢复到某一步。
- 运行端设置 HJ_TASK_DIR、HJ_NEEDS、HJ_RUN_ID、HJ_TASK_ID、HJ_PLAN_SHA256。只写入本次输出目录，依赖目录经校验后只读使用。所有成果逐个列入 outputs。训练产物 fit.json 的 fits，评测产物 evaluate.json 的 episodes，均须与独立复核 observations.json 中同名字段一致，顶层 domain 与 stage 也要匹配。
- 真实训练在 fit 节点登记实际权重文件 weight_file 和 weight 摘要。小型 CPU 示例才用 parameters 内联参数。评测包只存必要的可部署特征、数值或可追溯标识。禁止在交付 JSON 内嵌原始摄像数据、密钥或模型。verify 要从物理反馈和封存评分程序独立复算，不能直接复制评测结论。
- 固定相同分母，完整枚举任务、组、布局和训练种子。通用验收器目前支持等长的五步包、二值成功、分任务全配对和一组 Holm 检验族。可变长度、连续评分、缺失物理观测或不同配对结构需要先定义独立适配器和测试，不能补造动作或从分母剔除失败。
- 个人技能由 [science_delivery.py](../../experiments/shared/research/science_delivery.py) 调用。research-replay 对分片、摘要、期望 ID 和结果对账。workflow-recheck 校验实际事件及汇总验收回执。deliverable-check 检查文本和渲染后图片。生成的报告、统计、图和计划一起保留。技术报告按[报告模板](REPORT_TEMPLATE.md)补齐解释、反例和结论。机器回执不能单独支持论文主张。

## 4　每轮均须回答的十四个问题

按[科学检查器](../../experiments/shared/research/science_checks.py)和任务专用核验程序准备下表。每项填写实测证据或未测原因。与主张直接相关的证据缺失时撤回该主张。历史 V0.5.5 专用逻辑见 [A10 物理回放](../../experiments/shared/research/isaac_evidence.py)及[独立重算](../../experiments/shared/research/replay055.py)。

| 序号与问题 | 自动检查及仍需补充的证据 |
|---|---|
| 1　样本隔离 | 根布局、整轨和同起点分支不可跨区。训练归一化。涉及真机积木必须登记 real_blocks、split_sha256 和 v01 文件，检查 361/45/45 标识。严格零样本另查预训练、归一化、验证器和调参来源 |
| 2　信息泄漏 | 核对输入白名单、实际字段、观察时间不晚于决策和单调时序。额外检查特征构造与相机同步，标签和物理真值仅用于监督或独立评分 |
| 3　真实参与 | 逐组登记可训练、仅监督及在线模块，留梯度和旁路干预证据，重验实际权重。损失降低不代表改变了实发动作 |
| 4　独立消融 | new_modules 对应 ablations 成对登记，只撤指定模块。损失消融须重新训练 |
| 5　公平对照 | 核对 BC、I00、Fwd、Inv、Split、Blind 的损失组合和 Actor 类型。控制共同起点、权限、评分、预算、恢复及安全措施 |
| 6　预算与初始化 | 核对共享初始化、样本抽取、数据、归一化、种子、更新步数。另记 GPU 时、设备、显存和延迟。预留额度只约束调度次数，不能替代资源实测 |
| 7　独立贡献 | H0 与 H-JEPA 分别交叉 BC 和 INTACT。D−C、D−B 分测二者，另报 B−A、C−A 和交互 D−B−C+A。新模块单独比较，不能用删恢复头特征替代动作消融 |
| 8　参考与时钟 | 固定组间参考来源和时钟，另开对照分别改变尺度、参考系数和阶段来源。记录无参考与无固定时钟结果，未做时不得宣称自主 |
| 9　规则覆盖 | 对比 decoded、rule、safe、sent，记录原因与幅度。严格自主组拦截任务规则改写，安全限制另计。合成动作前的人工先验仍要专门披露 |
| 10　双臂动作 | 从 raw、decoded、rule、safe、sent 到 feedback 六份有限 5×14 数组，含另一臂和第五步。复核变换、双臂姿态单位、开度、反馈与物理记录 |
| 11　离线与闭环 | 每种子留离线误差，闭环逐任务列通过数、阶段失败和实发干预。分清离线、MuJoCo、原版 Isaac、扩展环境和真机 |
| 12　泛化与遗忘 | retention 登记旧任务同口径基线，分任务计算差异。另测留出物体、任务和示范量，记录最差任务与负迁移。没有参照时标未测 |
| 13　统计 | 训练种子在根布局内聚合。报告配对新增与损失、布局自助区间、双侧符号置换、多重比较及交互。事先冻结主要检验族，不把未显著写成等效 |
| 14　主张一致性 | 把每个数字、图和结论映射到分片、评分代码及版本。复算后核对正文、分母及图，审阅适用范围。自动文本检查不能辨别全部语义错误 |

## 5　修复、复验与沉淀

A10 记录在 `runs/research/<id>/`，本地在 `tmp/research/<id>/`。保存 plan.json、state.json、events.json、每次尝试的日志、PID、启动记录、输出和 receipt.json。服务器传回的文件在 `results/research/<id>/`，本地试验导入及复验在 `tmp/research_import/<id>/<包摘要>/`。发布检查保留 release.json 和按次分开的报告。跨会话交接记录运行标识、摘要、剩余预算、失败证据、未测项与下一步。项目 Git 只收代码、规范和去敏报告。

1. [执行器](../../experiments/shared/research/science_runner.py)先预扣每次声明成本，验证同一个冻结版本。每节点最多两次且总预算优先。仅明确暂时错误的退出码 75、无回执中断，或声明为派生物的损坏与上游内容变化，在有余量时才可能重试。不要把训练、原始 Isaac 轨迹标为派生物。
2. 对损坏原件只从可信摘要对应的原副本恢复。丢失分片无可信副本时，先定位真实进程及上游，补跑需在已授权额度和冻结方案内，仅处理受影响分片。缺证时停下，不允许隐式重训。恢复后按原标准复验并运行关联测试，保存原报错。已经确认过的正常科学失败必须计入。
3. 改源码、输入、评分或预算会使原冻结失效。工程修复须另存变更、前后关联、回归记录和受影响集合，创建新清单时把已通过且可复用的结果作为只读输入。科学指标变化属于新实验。复盘后将共性约束写入项目规范、技能和单测。
   重放安全投影时，追溯在线缓冲区、传入指令和归档数组各自的数据类型。若预热与策略动作合并后发生类型提升，应复现在线赋值，再按原标准检查指令、干预和原生动作。参见 [V0.5.7 单局复核](../v0.5.7/V057_compare.md)和[精度回归测试](../../experiments/v0.5.7/test_net_verify.py)。
   仿真中移动物体时，分别记录写入前的位姿、向仿真器请求的位姿、物理更新后同一参考点的实测位姿，并核对控制器何时收到新图像。指令与步末位移分开验收。若原容差未通过，保留失败判定，另用只读复核描述实测条件。参见[红块移位记录](../v0.5.7/V057_shift.md)与[两种位移的回归测试](../../experiments/v0.5.7/test_shift_audit.py)。
4. 项目级回归命令为 `./deploy.ps1 -Stage research -Action review055 -ResearchId v055_research71 -Inject`。需要已取回的历史 CPU 回执及原始归档。不要重复启动已完成的 audit055。检查通过后沿 latest.json、review_state.json 查 gate.json、faults/cases.json 和 evidence/replay.json。同一输入、检查器和产物复验无变化时复用。
