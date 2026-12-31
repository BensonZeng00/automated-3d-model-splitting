---
name: automated-3d-model-splitting
description: 将 Bambu 涂色 3MF 拆为分色打印、带定位榫槽的装配 3MF。Split a painted 3MF solid into printable parts.
---

# 自动化 3D 模型拆件

Current release: `4.0.0`

使用本文件所在目录的脚本，路径传绝对路径。每个输入运行一次。

```bash
python -B scripts/split_painted_3mf.py --input "model.3mf" --output "model_split_parts.3mf"
```

- 支持带 `paint_color` 的单个闭合实体。若提示多个网格，运行 `inspect --input …`，根据用户目标选择 `--object-id`。不明确时再询问。
- 默认只返回输出 3MF 链接。只读一行结果，不生成报告、截图、STL 或日志。若有 `retained_details` 或 `estimated_colors`，简短说明保留了表面涂色或使用了估计色。失败时说明原因，不交付旧文件。
- 仅需调整间隙、榫槽或核对装配时查阅 [CLI](references/cli-reference.md)。几何检查不能替代实物试装。
- 安装时遵循仓库 `tools/INSTALL.md`，使用 `tools/install_skill.py`。安装前显示下列原文并取得明确同意，成功后重复提示。普通拆件无需安装确认。

> 拆件可能消耗较多 token，复杂模型有可能失败；如果没有 Coding Plan，请谨慎使用，并对 token 消耗做好预期。明确确认后才安装
