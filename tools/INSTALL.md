# 安装 / Installation

## 一句话让 AI 安装 / Ask your assistant

把下面这句话发给支持本地文件和命令执行的 AI 助手即可启动安装流程：
Send this request to an assistant that can access local files and run commands:

```text
请从 https://github.com/BensonZeng00/automated-3d-model-splitting 的 main 分支安装 automated-3d-model-splitting Skill 和所需依赖。
```

助手负责获取仓库、选择环境、调用脚本及验证安装。用户不需要提供脚本路径、系统盘符或命令参数；仍需在安装前阅读统一提示并明确确认。下面的命令供助手执行或手动安装使用。

The assistant obtains the repository, selects the environment, runs the installer, and verifies installation. The user need not supply script paths or command arguments, but must still read the notice and explicitly confirm before installation. The commands below are for the assistant or a manual installation.

## 命令行安装 / Command-line installation

首次安装时，先准备 Git 和 Python 3.10–3.12，在终端运行以下命令。无需把风险提示写进命令，安装器会显示提示并询问。
For a first installation, have Git and Python 3.10–3.12 available and run these commands. The installer displays the usage notice and asks for consent.

```bash
git clone --depth 1 --branch main --single-branch https://github.com/BensonZeng00/automated-3d-model-splitting.git
cd automated-3d-model-splitting
python tools/install_skill.py
```

已有仓库时，先确认当前分支是 `main`，运行 `git pull --ff-only origin main` 更新后，再从仓库根目录运行最后一行。也可以下载 [main 分支 ZIP](https://github.com/BensonZeng00/automated-3d-model-splitting/archive/refs/heads/main.zip) 或解压完整发布包。若系统的 Python 命令是 `python3`，将最后一行的 `python` 换为 `python3`；Windows 也可使用 `py -3.12`。所选解释器须满足版本要求，不依赖某台电脑上的固定路径。

For an existing checkout on `main`, run `git pull --ff-only origin main` first. You can also download the [main branch ZIP](https://github.com/BensonZeng00/automated-3d-model-splitting/archive/refs/heads/main.zip). Run the final command from the checkout or extracted archive root. Use `python3` if that is your system's Python command, or `py -3.12` on Windows. The selected interpreter must meet the version requirement; no machine-specific path is needed.

使用已有的 Python 3.10–3.12 环境；`python` 应替换为你选择的解释器。默认使用启动脚本的解释器安装依赖，不创建额外环境、不自动升级 pip。可用 `--python` 明确指定另一个解释器。安装目标默认是 `$CODEX_HOME/skills/automated-3d-model-splitting`；未设置 `CODEX_HOME` 时使用用户目录内 `.codex/skills/automated-3d-model-splitting`。其他助手可通过 `--target` 指定自己的技能目录。

Use an existing Python 3.10–3.12 environment. The launching interpreter is used for dependencies unless `--python` selects another one. Use `--target` to override the destination Skill directory and `--source` to select a complete local Skill payload. Run `--help` for all options.

升级前请关闭正在使用该技能的任务，另存自定义文件。安装器会替换整个旧技能目录，不留备份。验证时在仓库外运行安装目录中的 `scripts/split_painted_3mf.py --version`，本次发布应显示 `4.0.0`。

Close active tasks and save any custom files before upgrading. The installer replaces the entire old Skill directory without a backup. Run the installed CLI with `--version` from outside the checkout to verify `4.0.0`.

## 安装确认 / Consent

安装前统一显示以下原句，安装成功后再次显示同一句：

> 拆件可能消耗较多 token，复杂模型有可能失败；如果没有 Coding Plan，请谨慎使用，并对 token 消耗做好预期。明确确认后才安装

交互终端显示 `[同意 / yes] >` 等待明确同意，其他输入取消。不再询问套餐情况。首次安装请求、空输入和含糊回答不视为同意。成功后的提示仅为提醒，不会再次等待确认。

Display the exact notice above before installation and again after success. Wait for explicit acceptance before installation; do not ask about plan status. The post-installation notice does not request confirmation again.

## AI 助手调用 / Assistant invocation

收到普通安装请求时，按以下步骤完成，不要求用户重新发送带脚本名的长指令：

1. 读取仓库 `AGENTS.md` 与本说明；通过可用的 Git 或 ZIP 获取完整仓库。已有对应仓库时复用，避免覆盖用户改动。用户未指定版本时使用所获取仓库的版本。
2. 只读检查可用 Python，遵守用户已有环境配置，选择 3.10–3.12；自动判断当前助手的技能目标目录。Codex 使用脚本默认值，其他助手通过 `--target` 指定已知目录。仅在缺少必要环境或无法确定目录时询问用户。
3. 展示上述原句并获得明确同意；同一会话已有完整确认则复用。
4. 使用所选解释器和安装脚本的绝对路径执行，参数由助手根据实际回答组装。普通后台执行通常没有交互终端，应先在对话中问用户，再使用 `--accept-usage`，不要启动一个等待终端输入的安装进程。不得自行填写确认参数，也不得手动复制技能或单独执行 pip 绕过安装器。
5. 检查退出码。成功后，从仓库以外的工作目录运行安装目标内 `scripts/split_painted_3mf.py` 的 `--version` 和 `--help`；均成功后才报告安装目录、解释器及验证结果，并再次显示统一提示原句。失败时按错误定位原因，未完整确认前不重试安装；不得把下载成功或单独复制文件称为安装成功。
6. 安装完成后询问是否试用 `cathead.3mf`，等用户选择后再运行模型。

For a plain installation request, obtain the complete repository, read its instructions, select an available Python 3.10–3.12 and the current assistant's Skill destination, and collect consent. Use absolute paths and pass the actual consent answers for non-interactive execution. Check the exit code, then run the installed CLI's `--version` and `--help` from outside the checkout before reporting success. Ask separately before running the example. Do not require the user to restate the request with implementation details.

没有交互终端时，助手先在对话中显示统一原句，获得明确同意后才使用 `--accept-usage`。缺少同意时脚本以退出码 2 停止。同一会话已有明确同意则复用，不得替用户确认，也不得保存确认供以后安装使用。已移除旧 `--plan` 参数。

Without an interactive terminal, show the exact notice in chat and obtain explicit consent before passing `--accept-usage`. Missing consent exits with code 2. Reuse consent only within the current session; never invent or persist it. Plan status is no longer collected.

## 安装行为与失败处理 / Installation and failures

- 校验完整源目录与 Python 版本；源与目标不能重叠，目标不能是链接或非技能目录。
- 完整复制技能文件（包含许可、工具和参考资料），排除缓存与日志；在临时目录安装并验证依赖与 CLI 版本入口。
- 验证通过后完整删除目标中的旧 Skill，再安装新版，避免旧脚本与新版本混用；不保留备份或恢复旧版。安装期间请关闭正在使用该技能的任务。删除失败会停止，不在残留文件上覆盖安装；删除后若新版写入失败，需要重新安装。
- pip 或验证失败时保留原技能目录。**Python 环境中的依赖改动无法自动回滚**；脚本会报告错误，需检查环境后再重试。共享环境应先确认依赖兼容；存在明确冲突时选择独立环境。
- 不运行拆件示例；安装完成后另行选择是否运行 `cathead.3mf`。

The installer validates the source and Python version, stages the complete payload, installs requirements with the selected interpreter, and verifies imports and the CLI version. After validation, it deletes the old Skill completely and installs the new version without retaining a backup or restoring the old version. Removal failure stops installation; failure to place the new version after deletion requires reinstallation. Dependency or validation failure before deletion leaves the old Skill files in place. **Changes made by pip cannot be automatically rolled back.** No sample model is processed. Close tasks using the Skill before updating it.

退出码 / Exit codes: `0` 成功 / success；`1` 安装失败 / install failure；`2` 参数或确认不完整 / missing input or consent；`130` 用户中断 / interrupted。
