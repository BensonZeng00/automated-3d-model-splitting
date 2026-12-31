# 3MF 拆件命令

Current release: `3.0.0`

在技能目录执行，支持 Python 3.10–3.12。

```bash
python -B scripts/split_painted_3mf.py --input "source.3mf"
```

默认输出同目录的 `source_split_parts.3mf` 和一行终端摘要。旧命令 `split`、`solid` 与省略子命令执行同一个函数。已移除分阶段确认、续跑、审核图和报告参数。

| 参数 | 用途 |
| --- | --- |
| `--output PATH` | 指定另一个 3MF 文件。替换已有输出需 `--overwrite`，禁止覆盖输入 |
| `inspect --input PATH` | 只列出网格，再用 `--object-id "3D/Objects/a.model#1"` 选一个 |
| `--interface-clearance-mm 0.2` | 切面总间隙和榫槽单边余量，槽底另加 0.1 mm |
| `--solid-joints plain` | 关闭默认的矩形定位榫 |
| `--micro-defect-area-mm2 1` | 微小色斑的基础面积阈值，置零关闭筛除 |
| `--color-map-json PATH` | 根据[色表格式](color-map.schema.json)覆盖颜色 |
| `--output-layout separate-items` | 保持原坐标，改为多个构建对象。默认一个装配体 |
| `--preflight-only` | 只检查输入路径和依赖 |

按原三角形面积占比最大的涂色识别区域。细小色斑可能合并，切割会产生碎块的小细节尽量保留在宿主表面，打印这些细节仍需多色或后期上色。结构件无法安全切开时停止。缺少耗材元数据时摘要提示估计色。

3MF 内 `3D/3dmodel.model` 的 `split3mf:disassembly` 元数据记录拆卸步骤。逆序遍历 `cuts`，沿 `-outward` 将 `moving` 组插入 `fixed` 组。同一步的各组 `joints` 共用插入轴。薄壁或空间不足时保留胶合面。打印前分别摆盘并检查支撑。
