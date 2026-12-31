# 自动化 3D 模型拆件 4.0

[简体中文（默认）](README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

**把涂好颜色的一体模型拆成可单独打印的零件，交付一个保留配色和装配位置的 3MF。**

以猫头为例，原文件里的眼睛和脸连成一体。4.0 将猫头拆成 **13 个零件**，在合适的位置加了 **3 组矩形榫槽**。打开结果时，零件仍在原位。下图为方便观察将它们移开。

| [涂色原件](example/cathead.3mf) | 4.0 拆件展开图 |
| :---: | :---: |
| ![涂色猫头](example/cathead.png) | ![猫头各零件和定位槽](example/cathead-split.png) |

## 4.0 有哪些变化

- **一次完成拆件。** 选定一个闭合实体后，自动沿接缝分组，再在组内按颜色拆分。默认只生成一个装配 3MF，里面包含耗材槽和拆装顺序。
- **每处接触面分别定位。** 比如一个人偶双脚和一只手撑在底座上，程序会分别为三处接触区域计算榫槽的尺寸和角度，让它们沿同一方向插入。壁厚不足时留作胶合面。
- **浅浮雕嵌入主体。** 徽标等浅浮雕可以拆成平底嵌件，主体同步留槽。很小的色斑可能合并，难以独立成件的细纹可能保留为表面涂色。

[六个模型的测试记录](TEST_RESULTS.md)涵盖 82 个零件、40 组矩形榫槽和 76 步回装路径。全部零件都生成了切片路径。尚未实物试装。

## 让 AI 助手拆件

使用能安装 Skill、读取文件并运行 Python 3.10–3.12 的助手。发送以下安装请求。

```text
请从 https://github.com/BensonZeng00/automated-3d-model-splitting 的 4.0 分支安装 automated-3d-model-splitting Skill 和所需依赖。
```

助手会按[安装说明](tools/INSTALL.md)操作。安装前需明确同意，成功后会再次显示相同提示。

> 拆件可能消耗较多 token，复杂模型有可能失败；如果没有 Coding Plan，请谨慎使用，并对 token 消耗做好预期。明确确认后才安装

**从 3.0 升级**　安装器会替换整个旧技能目录，请先另存自定义文件。请用原始涂色项目重新拆件，旧版分阶段审核、续跑和报告参数已移除。详见[更新记录](CHANGELOG.md)。

上传 [猫头示例](example/cathead.3mf) 或自己的 Bambu 涂色项目，再发送下面这句话。

```text
用 $automated-3d-model-splitting 拆分这个模型，只给我装配版 3MF。
```

## 支持哪些模型

- **输入**　Bambu 3MF 中带三角面 `paint_color` 的单个闭合实体，至少有两个可拆色区。多个网格时先选一个。仅有材料颜色的普通 3MF、单色模型和破损网格不适用。
- **打印**　在切片器中拆为对象，分别摆盘并检查支撑。切面默认总间隙 0.2 mm，榫槽每侧留 0.2 mm，槽底留 0.3 mm。先试打一个接口。保留的表面涂色仍需多色打印或手工上色。

## 命令行示例

已安装依赖时，在仓库根目录运行。结果写到 `outputs/`，避开示例目录中的历史文件。

```sh
python skills/automated-3d-model-splitting/scripts/split_painted_3mf.py --input example/cathead.3mf --output outputs/cathead_split_parts.3mf
```

省略 `--output` 时，结果保存在输入文件旁，名称为 `原文件名_split_parts.3mf`。已有输出默认不会覆盖。多网格选择、间隙调整和关闭榫槽见[命令参考](skills/automated-3d-model-splitting/references/cli-reference.md)。

## 使用许可

本项目采用 [PolyForm Noncommercial 1.0.0](LICENSE)。符合协议的非商业用途及协议明确允许的机构用途可免费使用。其他商业使用需取得[单独书面商业授权](COMMERCIAL_LICENSE.md)，费用另行约定。分发时须保留许可及规定声明。

---

当前版本：`4.0.0` · [测试结果与已验证范围](TEST_RESULTS.md) · [参与贡献](CONTRIBUTING.md) · [PolyForm Noncommercial 1.0.0](LICENSE)
