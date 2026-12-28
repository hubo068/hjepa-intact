# 训练数据集

本项目后续训练使用的数据集位于 A10 服务器的 `/data/hubo/maniparena` 目录。

项目部署在 A10 的 `/data/hubo/H-JEPA+INTACT`。原始数据只读使用，项目 data 是指向上述数据集的链接。代码、权重、缓存、回放和运行记录分别在 src、weights、cache、artifacts 和 runs / logs，勿与旁边的 INTACT 项目混用。

当前从真机积木颜色匹配任务开始。复用 `artifacts/v01/split.json` 的整轨划分和仅训练集估计的归一化参数。45 条 test 保留至最终盲测。首轮记录见 README.md，最新进展见 V04.md。离线误差、独立 MuJoCo 闭环、官方 Isaac Sim 闭环和真机表现分开报告。官方 WebSocket 客户端已联调，官方场景尚未启动。末点插值使用视觉规划与独立短程控制头提供的参考目标。

## GitHub 同步

项目仓库为 [hubo068/hjepa-intact](https://github.com/hubo068/hjepa-intact)，默认分支为 `main`。用户已授权本项目后续代码更新同步提交并推送至该仓库。

- 每次完成代码更新后，运行相关检查，核对变更范围，将本次任务的源码、测试、必要配置和文档一起提交并推送。若在 A10 上直接改了代码，先核对并同步到本地项目。只读检查和无变更的任务不创建空提交。
- 仓库公开。遵守 `.gitignore`，不提交密钥、凭据、私有连接配置、训练数据、模型权重、缓存、日志、回放或原始实验输出。不夹带其他正在进行的修改。
- 推送前检查远端更新，保留已有历史，不强制推送。推送后核对远端提交，向用户报告提交链接和检查结果。若因冲突、权限或网络问题无法同步，保留本地修改并说明未同步内容。

部署和取回脚本可传入 `-Key` 与 `-Server`，或设置环境变量 `HJEPA_KEY` 与 `HJEPA_SERVER`。本机默认值可保存在 Git 已忽略的 `.server_automation/server.psd1` 中，字段名为 `Key` 与 `Server`。
