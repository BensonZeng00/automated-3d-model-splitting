# 参与贡献

感谢你改进“自动化3d模型拆件”。提交修改前，请确认改动属于通用涂色 3MF 拆件能力，不包含任何未经授权的模型、截图、用户目录或厂商私有数据。

## 开发环境

- Windows、macOS 或 Linux
- Python 3.10、3.11 或 3.12
- Git

在仓库根目录的开发环境安装测试依赖。

```sh
python -m pip install -r requirements-dev.txt
```

开发依赖文件包含运行依赖和 pytest；普通 Skill 安装仍只需技能目录内的 `requirements.txt`。使用 pytest 同时收集 unittest 类和 pytest 函数测试，避免遗漏函数测试。

## 提交前检查

在仓库根目录运行。

```sh
python -X utf8 -B -m pytest -p no:cacheprovider -q
python -X utf8 -B tools/validate_release.py
python -X utf8 -B tools/run_synthetic_e2e.py
RUN_MODEL_TESTS=1 python -B -m pytest skills/automated-3d-model-splitting/tests/test_models.py -v
```

最后一条命令在 Bash 下重建全部公开样例。可用 `SPLIT_EXTRA_MODELS` 指向额外源文件目录。PowerShell 下先设置 `$env:RUN_MODEL_TESTS="1"`。所有模型使用默认命令，不按文件名分派算法。测试输出保存在临时目录，禁止提交用户模型。

## Pull Request 要求

- 说明要解决的通用问题、预期行为和验证结果。
- 对算法修复增加最小化的自动回归测试。
- 发布前按[版本与验证记录](knowledge/README.md#版本与验证记录)更新版本、文档与内容指纹。仅在色表格式变动时调整对应 Schema。
- 不降低装配结构、颜色覆盖、封闭性、法线或 Bambu 项目元数据校验。
- 如果仍需切片器人工确认，请让测试者提供截图；不要用 Computer Use 控制切片器。

安全漏洞请按 [SECURITY.md](SECURITY.md) 私下报告，不要先创建公开 Issue。
