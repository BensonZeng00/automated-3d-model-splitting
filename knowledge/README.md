# 开发知识库

按 [仓库约定](../AGENTS.md) 更新可复用的设计规则。具体运行范围见 [测试记录](../TEST_RESULTS.md)。

- [涂色 3MF 拆件开发指南](splitting-development-guide.md) 涵盖材料、环绕色界、误切面积检查、嵌件闭合、定位与回装。
- [输入与输出边界](strict-execution.md) 涵盖选件、失败处理与交付。
- [安装确认与替换边界](installation.md) 说明安装来源、授权和失败处理。

## 版本与验证记录

1. 更新 `scripts/split3mf/common.py` 和 `tools/validate_release.py` 的目标版本。同步 Skill、命令参考、安装说明、各语言 README 与更新记录。分支名不决定 CLI 版本。发布检查比对入口与文档，合成测试还会检查 3MF 内生成器和装配元数据。
2. 完成 Skill 目录的所有改动后再运行 `python -B tools/validate_release.py`，将 `skill_sha256` 写入根目录测试记录。只修改版本也会改变 3MF 字节。复用既往切片记录前，应排除版本字段后比对解压内容，明确区分本次运行和已有证据。
3. 用 `git archive` 打包已验证的提交，并从解压目录复测。保留公开源模型，通过 `.gitattributes` 排除历史拆件和审核产物。README 试跑指定独立输出路径，避免与旧文件同名。
