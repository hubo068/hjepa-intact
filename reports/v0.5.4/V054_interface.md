# V0.5.4　三任务观测与独立计分

## 要回答的问题

机器人这一拍能看到什么？回合结束后，有哪些独立证据能证明它完成了任务？

[interface57.py](../../experiments/v0.5.4/01_interface/interface57.py) 将两者分开。策略侧只用 `History` 和 `check_packet`。评分侧另读物体轨迹、速度、篮内标志、接触力、触发开关和答案，按局对齐。**每键均接触过、实际按对顺序、看懂卡片是三个不同指标。** 同样，水果靠近篮子仍可能停在篮缘。

本页描述接口和合成反例，不报告策略成绩。当前安装版终止条件取自[本地源码摘要](../../results/logs/v53d_scope.json)，核对口径见[研发优先级](V054_priorities.md)。正式报告保留模拟器逐步输出的原生终止项。这里的 `official` 是从记录重算的条件，用于交叉检查。原版环境、延长回合的实验分支、旧示范与真机分别计分。

## 一　策略可以看到什么

每个仿真槽单独创建实例，换局先复位。传入同一时钟下的实测秒数。首拍输入只占最右一格，左边五格为空。

```python
import interface57 as I

h = I.History("buttons_contact")
h.reset(episode, start=reset_time)
obs = h.push(t, state14, dict(zip(I.VIEWS, rgb_frames)),
             episode=episode, remaining_steps=budget,
             state_time=t_robot, view_times=dict(zip(I.VIEWS, t_cameras)),
             objects=[dict(t=t_front, id=0, kind="button", color="green", xy=[u, v])],
             relations=[dict(t=t_front, subject="R", predicate="near", object=0)],
             events=[])
frame = obs["frames"][-1]
cmd = I.check_packet(prediction, observed_at=t, issued_at=t_send)
```

| 字段 | 约定 |
|---|---|
| 任务 | `sort_blocks`、`fruits_to_basket`、`buttons_contact` 或对应数据集目录名。仅返回任务级 `instruction`，不回传任务编号、局号、脚本阶段号、按钮答案或种子。旧按钮示范中带顺序的指令不得直接传入。 |
| 观测窗口 | `frames` 是当前加前五拍，共六格，按时间递增。`timestamps` 存实际时间，`valid` 存整拍有效位，`reset` 指示首拍。五拍消融显式用最后五格。单拍用最后一格。比较时保留同一有效位。 |
| 时间和缺失 | 每格另有 `dt`、`state_time`、`view_times`、`state_valid` 和 `view_valid`。空格用 `None`。已知丢拍时按实际接收时刻传 `valid=False`，单传感器缺失用 `None`。重复或早于复位的传感器时间戳会使该通道失效，未来帧、控制时钟倒退或局号不符会报错。 |
| 时钟来源 | 相机键为 `front/left/right`，也接受 `camera_` 前缀。RGB 为 H×W×3 的 uint8。只有同步采样时才能省略传感器时间并共享 `t`。无法获得采集时刻时，应标记缺失，另记接收时刻。示范的 20 Hz、物理步与策略拍各自计时。 |
| 双臂与动作 | 实测状态为 14 维，左右各 7 维。按项目控制接口依次为 XYZ 米、欧拉角弧度和夹爪原始量。上包实发命令可传 `executed` 和 `executed_at`，五步时间须在上一拍之后且不晚于本拍。首拍没有上包。原始 28 或 56 维向量须先按元数据解码。 |
| 事件 | 物体至少给 `t,id,kind`，关系给 `t,subject,predicate`，事件给 `t,subject,event`。局内对象用非负槽号，手用 L 或 R。允许代码见 `VOCAB`。可附 `confidence` 与 `valid`。每帧只列新事件，顶层 `events` 保留本局观测事件记忆，按时间、主体、事件、客体与手去重。禁用记忆时一并屏蔽各帧事件和顶层事件。 |
| 预算和包检查 | `remaining_steps` 是公开控制预算，不能用实际终局倒计时。动作须为有限值 5×14。可传 `bounds=[low14,high14]` 检查范围。记录下发时刻减观测时刻得到延迟。接口不会截断、补齐、插值或自动保证无碰撞。 |

上游负责确认图像所属回合与传感器时间基准。只有从当前及历史画面、实测本体和已执行命令得到的局部估计可以写进观测。结构与时间校验无法识别伪造时间戳或把真值伪装成感知结果的输入。评分记录须另表保存，按局在执行后合并。

## 二　接触顺序怎么判

```python
import numpy as np
from interface57 import score_buttons

# state.npz 中 force 的轴为物理步、槽、传感器列。每次只取单局。
f = data["force"][:, slot, :]
result = score_buttons(f, names=(0, 1, 2), timestamps=physics_times)
```

没有标定传感器列与按钮颜色的对应关系时，使用整数列号。标定后按**传感器列的顺序**给 `names`，另向评分侧传入 `expected` 的颜色排列。禁止将答案排列直接设为列名。流式评分可用 `edges=I.ContactEdges(names)`，每步调用 `edges.step(t, f_t)`，最后取 `edges.result(expected)`。每次换局调用 `edges.reset()`。

| 指标 | 条件 |
|---|---|
| `official` | 力可为 [T,3] 三键幅值或 [T,3,3] 每键三轴力。每列至少一次严格大于 1.0。顺序、持续时间与释放不影响此值。 |
| `contact_events`、`contact_order` | 从复位时各键释放开始。大于 1.0 记接触沿，降到 0.5 或以下记释放沿。两阈值之间保持原状态。释放阈值仅用于代理去重，可显式配置。持续接触只记一次，释放后重按保留第二次。 |
| `missing`、`wrong_order`、`repeats` | 分别列出未接触键、已接触不同键之间是否有逆序、重复触碰的键。漏掉中间键而另外两键相对顺序正确时只报漏按。三者在默认字段下描述力代理。 |
| `trigger_*` | 独立开关状态 `triggers[T,3]` 以 0→1 和 1→0 确认按下和释放。另记 `trigger_order_ok`、`trigger_wrong_order`、`trigger_missing`、`trigger_repeats` 等，不由力反推。 |
| `card_ok` 与 `success` | `card_read` 是独立画面读卡输出，与评分端 `expected` 比较。完整扩展判据还要求每键有力接触、触发顺序完全一致、开关按压不重叠、末拍全部释放、双臂撤回。缺卡、缺答案、缺力、缺开关或缺撤回时，`success=None`，原因见 `unknown_reasons`。 |

同拍多键上升不能确定先后，事件仍按传感器列列出，顺序判定留空。缺失物理步需保留空行，以 NaN 表示。已观测到三键均接触时，即便另有丢帧，仍能证明原版累计条件，但不能证明顺序。省略时间戳只返回序号，`clock="index"`，不能换算真实延迟。若原版提前终止，未执行的撤回记未知。禁止跨自动复位累计。

## 三　放置与撤回怎么判

```python
retreat = I.withdrawal(measured_arm14, home14, tolerance=retreat_tolerance_m)
result = I.score_placement("fruits_to_basket", positions, basket_position, velocities,
                           targets=fruit_mask, released=release_flags,
                           inside=containment_flags, retracted=retreat, stable_steps=5)
```

位置、线速度分别为 [T,N,3] 米和米每秒。目标可为共享 [3]、按物体 [N,3]、动态 [T,N,3] 或 [T,1,3]。积木列按颜色与色纸位置一一对应。水果用布尔 `targets[N]` 指定目标，同时保留所有非目标列。传入范围决定重算范围，只有提供全场景目标才能比较整局终止。

- 积木的绝对 XYZ 差分别严格小于 80、120、40 毫米，水果分别严格小于 140、140、120 毫米，速度模长严格小于 0.5 米每秒。`official` 看末步，`official_ever` 看全局是否曾同时满足。缺少速度时不能凭静态位置证明成功。
- `released[T,N]` 应来自独立的目标脱手证据。水果还需 `inside[T,N]` 的真实篮内几何证据。已释放且位置与速度合格，水果还在篮内，最后连续五个采样点都成立，才记稳定。窗口长度是可调的扩展判据，跨采样率比较时须先固定对应物理时长。若中途曾达标又失去该条件，`lost_after_stable` 单列。
- `non_target_entered` 检查整个轨迹中是否有非目标入篮，后来移出仍记入。扩展成功要求所有目标稳定、无非目标误入且已撤回。`retracted` 可给末拍布尔值、两臂末拍状态或 [T,2]。示例的 `withdrawal` 仅比较双臂实测末端位置与各自初始位置，容差需预先固定，不证明所有关节和姿态归位。
- 单项缺证据用 `None`，已知失败可直接判失败。另查 `per_target_position_ok`、`per_target_speed_ok`、`per_target_released`、`per_target_inside` 和 `per_target_stable` 定位原因。报告同时给出可判数、未知数与成功数。

## 四　反例检查

本地运行 `python -B -m experiments test test_interface57`，A10 工程根目录运行 `python -B src/test_interface57.py -v`。仅需 NumPy。16 个合成测试覆盖缺拍与跨局、未来观测和未执行的动作包、非法上下文、颜色错配、速度边界、未张爪、未撤回、篮缘与非目标、稳定后丢失、持续接触与重复按、错序与漏按、同拍歧义和读卡证据不足。测试不读取任何真实轨迹，也不验证相机标定、实际接触传感器语义和真实机械臂表现。
