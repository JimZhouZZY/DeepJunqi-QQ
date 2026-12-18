# DeepJunqi-QQ

用 [DeepJunqi](https://github.com/jimzhouzzy/deepjunqi) 引擎在 QQ 游戏「四国军棋（四暗）」桌面客户端里自动对局的工具：
读屏识别棋盘与大厅、跟踪完整棋谱、由神经网络加搜索决定走法，再用鼠标在游戏窗口里摆阵、准备和走子。
两个 QQ 号组成一队，由一台决策服务端统一指挥。

- 引擎与搜索：GitHub 上的 DeepJunqi 代码仓库
- 模型权重：Hugging Face 上的 DeepJunqi 模型仓库
- 本仓库：把引擎接到 QQ 游戏客户端的桥接、服务端、客户端、控制台和运维脚本

> **使用前请先读「使用须知」。** 本项目与腾讯公司及 QQ 游戏无任何关联。

## 使用须知

- 在线平台通常不允许用程序代打，使用前请自行阅读并遵守 QQ 游戏的用户协议和房间规则。由此产生的封号等后果由使用者自负。
- 对手是真人。请不要用它刷分、骚扰或影响他人的正常对局；推荐用于研究、评测，或在与对手事先说明的场合使用。
- 程序只读取屏幕并模拟鼠标点击，不修改、不注入游戏进程，也不读写游戏内存或网络数据。
- 仓库中的界面截图和界面元素模板（`deepjunqi_qq/assets`、`tests/fixtures`）仅用于识别和测试，相关版权归原权利人所有；截图中其他玩家的头像、昵称和聊天内容已做打码处理。

## 工作方式

```
┌─────────────── 主机（Windows / Linux，带 CUDA 更好） ───────────────┐
│  决策服务端  python -m deepjunqi_qq.remote serve                    │
│    · 两个号共享同一份局面：棋谱跟踪、规则裁判、对家视角互相印证      │
│    · 行棋网络 + 信念网络 + 搜索，给出走法；求和、认输、换桌等决策     │
│  控制台      python -m deepjunqi_qq.dashboard   （本机页 + 局域网只读页）│
│  运维脚本    tools/   看门狗、局间重启、换模型、换房、健康报告         │
└──────────────────────────────▲──────────────────────────────────────┘
                               │ HTTP（每个成员一把密钥）
        ┌──────────────────────┴──────────────────────┐
┌───────┴────────── 客户端 a ──────────┐  ┌──────── 客户端 b ────────┐
│ Windows 桌面会话里运行 QQ 游戏        │  │ 同左，登录队友的 QQ 号    │
│ python -m deepjunqi_qq.remote client │  │                           │
│ · 截取棋盘与大厅窗口、识别画面        │  │                           │
│ · 执行服务端下发的点击指令            │  │                           │
└──────────────────────────────────────┘  └───────────────────────────┘
```

客户端只负责「看」和「点」，所有判断都在服务端。客户端可以是虚拟机，也可以是实体机；一个客户端对应一个已登录的 QQ 号，两个号坐在同一桌的对家位置。

主要模块（`deepjunqi_qq/`）：

| 模块 | 作用 |
| --- | --- |
| `vision.py`、`dialog.py`、`lobby_vision.py`、`visual_lobby.py` | 识别棋盘、棋子、按钮、对话框和大厅 |
| `tracker.py` | 从连续画面还原每一步，交给规则裁判验证，维护完整棋谱 |
| `formation.py`、`rank_layouts.py` | 选择并摆出开局布阵 |
| `inference.py` | 加载网络，调用 DeepJunqi 的搜索 |
| `remote_session.py`、`remote.py`、`remote_protocol.py`、`remote_transport.py` | 服务端状态机与通信协议 |
| `remote_client.py`、`windows.py`、`window_capture.py` | 客户端：截屏、鼠标输入、指令执行 |
| `dashboard.py`、`dashboard.html`、`board.js` | 控制台 |

## 环境要求

- Python 3.10 及以上
- 主机：DeepJunqi（需要编译其原生引擎），PyTorch；用搜索时需要 CUDA 显卡
- 客户端：Windows 10/11，QQ 游戏「四国军棋」，游戏窗口保持默认大小（约 932×699）
- 两个 QQ 号，以及它们在同一房间里的座位

## 安装

先按 DeepJunqi 仓库的说明安装引擎（主机和客户端都需要），再安装本仓库。
本仓库在 DeepJunqi 提交 `d41e221` 上测试通过；之后的 dev 提交改动了 `junqi.agent` 的内部接口，暂不兼容。

```bash
git clone https://github.com/jimzhouzzy/deepjunqi && git -C deepjunqi checkout d41e221 && pip install ./deepjunqi
git clone <本仓库地址> DeepJunqi-QQ && cd DeepJunqi-QQ

pip install -e ".[server,tools]"   # 主机
pip install -e ".[client]"         # 每台客户端
```

## 准备模型

从 Hugging Face 的 DeepJunqi 模型仓库下载以下文件，放到主机的 `models/` 下（或在配置里写实际路径）：

- 行棋网络（`*.pt`）
- 信念网络（`*.pt`，用于搜索时采样对手暗子；不用搜索可以不配）
- 开局布阵库 `training-layouts.json`（服务端从中挑选布阵，至少两套）

模型、密钥、账号和日志都已写进 `.gitignore`，不要提交到仓库。

## 配置

1. 生成密钥（主机上执行一次）：

   ```bash
   python -m deepjunqi_qq.remote init-keys keys
   ```

   会生成 `keys/a.key`、`keys/b.key`（分别复制到两台客户端）和 `keys/admin.key`（只留在主机）。

2. 服务端配置：复制 `examples/remote-server.example.json` 为 `remote-server.json`，填写两个 QQ 号、房间名和模型路径。`search` 一节是搜索参数，可省略。

3. 客户端配置：在每台客户端上复制 `examples/client-a.example.json`，填写本机 QQ 号（`own_id`）、队友 QQ 号（`peer_id`）和房间名。

4. 大厅模板：客户端识别大厅（房间路径、自己的 QQ 号、座位卡片、各类提示框）需要一份按账号制作的模板文件
   `%LOCALAPPDATA%\DeepJunqi\lobby-<QQ号>.npz`。它包含本账号的号码和昵称截图，因此不随仓库发布，需要在自己的机器上制作；
   制作工具尚未整理进本仓库（见「已知限制」）。

## 运行

主机：

```bash
python -m deepjunqi_qq.remote serve --config remote-server.json --keys keys \
    --listen 0.0.0.0 --device cuda --search
python -m deepjunqi_qq.dashboard --url http://127.0.0.1:18768 --key-file keys/admin.key \
    --viewer-address <主机局域网地址>
```

每台客户端（在登录了 QQ 游戏的桌面会话里运行，不能是 SSH 会话）：

```bash
python -m deepjunqi_qq.remote client --url http://<主机地址>:18768 --member a \
    --key-file a.key --config client-a.json
```

常用管理命令：

```bash
python -m deepjunqi_qq.remote control --url http://127.0.0.1:18768 --key-file keys/admin.key status
python -m deepjunqi_qq.remote control ... --member all hold-ready     # 打完这局后不再准备
python -m deepjunqi_qq.remote control ... --member all allow-ready
python -m deepjunqi_qq.remote control ... --member all pause|resume
python -m deepjunqi_qq.remote control ... --member all --room 华山论剑3 room
```

控制台默认在主机的 18769 端口，局域网只读页在 18770 端口。

## 运维脚本（`tools/`）

这些脚本读取同一份主机配置 `host.json`（参照 `examples/host.example.json`），用 `--host-config` 指定，
或设置环境变量 `DEEPJUNQI_QQ_HOST`。所有会重启服务端或客户端的操作都会先挂起准备、等到两个号都不在对局中再动手，
绝不打断正在进行的对局。

| 脚本 | 作用 |
| --- | --- |
| `watchdog.py` | 每几分钟运行一次：服务端没在监听或不再响应就重启；控制台打不开就重启 |
| `restart_server_between_matches.py` | 局间重启服务端（例如更新代码后） |
| `set_models.py` | 局间切换到指定的模型文件，先在备用端口试加载，失败自动回滚 |
| `update_model.py` | 每天运行一次：从 Hugging Face 拉取推荐模型，有变化就局间切换 |
| `deploy_client_between_matches.py` | 局间把指定模块更新到所有客户端并重启客户端 |
| `move_room.py`、`room_tab_click.py` | 局间把两个号换到另一个房间 |
| `move_health.py` | 汇总一段时间内的走子成功率、事故记录和客户端日志 |

远程操作客户端依赖 SSH（Windows 自带 OpenSSH 服务端即可）和客户端上的两个计划任务：一个启动客户端（`task`），
一个在桌面会话里运行 `room_tab_click.py`（`gui_task`）。

## 测试

测试不需要 QQ 游戏，也不需要显卡，但需要已安装 DeepJunqi 引擎：

```bash
pip install -e ".[dev]"
pytest
```

## 已知限制

- **大厅模板制作工具未收录。** 模板目前需要手工从大厅截图中裁取。
- **只对 DeepJunqi `d41e221` 测试过。** 跟进新版引擎需要适配 `deepjunqi_qq/inference.py` 等处对 `junqi.agent` 的调用。
- **CUDA 推演。** 配置里的 `cuda_search_library` 需要带原生 CUDA 推演接口的 DeepJunqi 版本，`d41e221` 还没有这个接口；不配置时使用 DeepJunqi 自带的搜索实现。
- 客户端只支持 Windows，且依赖 QQ 游戏当前的界面；界面改版后识别模板需要更新。
- 只支持四国军棋四暗模式，两个自家号必须坐对家。

## 许可证

[Apache License 2.0](LICENSE)。
