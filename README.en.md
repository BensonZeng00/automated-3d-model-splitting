# Automated 3D Model Splitting 4.0

[简体中文（Default）](README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

**Turn a painted model into separate parts, print them by color, then put them back together.**

You want to print the whites of a cat’s eyes in white, its pupils in black and its cheeks in pink. You click an eye in the slicer and the whole head lights up. The paint tells the slicer which color goes where, but the eyes and face still share one mesh.

If you have a single-color printer and little modeling experience, give this Skill a supported painted Bambu 3MF. It separates suitable color regions into parts and makes room for them in the body, saving you the work of drawing cuts, modeling sockets and setting clearances by hand.

| [Painted source](example/cathead.3mf) | 4.0 exploded view |
| :---: | :---: |
| ![Painted cat head](example/cathead.png) | ![Separate pieces and locating sockets](example/cathead-split.png) |

Version 4.0 split this cat head into **13 parts with 3 pairs of rectangular pegs and sockets**. The exploded view shows how the eyes and cheeks fit. The output 3MF opens fully assembled.

## What can you do with the parts?

| Printing challenge | How the Skill helps |
| --- | --- |
| You want several colors from a single-color printer | Print parts of the same color together, then change spools for the next batch. You can paint any remaining fine details by hand. |
| Small pieces slip out of position when you glue them | Seat the decorations in matching recesses. Where the model has locating pegs, slide them into their sockets to align the parts. |
| It’s hard to keep track of a dozen similar pieces | Check colors, AMS filament slots and assembly positions in one 3MF before separating the objects and arranging them on the build plate. |

## What's new in 4.0

- **One run, one assembly.** Select one closed solid. The splitter groups regions along seams, separates colors within each group and stores the disassembly sequence in the 3MF.
- **A key for each suitable contact area.** The splitter adjusts peg size and angle to the available material. All pegs in a step share an insertion direction. Thin walls may need glue.
- **Recesses for shallow relief.** A raised badge can become a flat-backed insert with a matching pocket. Tiny spots may merge. Fine details may stay painted.

[Tests on seven models](TEST_RESULTS.md) covered 105 parts, 56 keyed joints and 98 assembly steps. All parts produced slicer paths. Physical fit is untested.

## Use with an AI assistant

You need an assistant that can install Skills, read files and run Python 3.10–3.12. Send this request.

```text
Install the automated-3d-model-splitting Skill and its dependencies from the main branch of https://github.com/BensonZeng00/automated-3d-model-splitting
```

Follow the [installation guide](tools/INSTALL.md). Installation requires explicit consent. The assistant shows this notice before installation and again on success.

> 拆件可能消耗较多 token，复杂模型有可能失败；如果没有 Coding Plan，请谨慎使用，并对 token 消耗做好预期。明确确认后才安装

**Upgrading from 3.0** — Save custom files first. The installer replaces the entire old Skill directory. Start from the original painted project. Staged review, resume and report options have been removed. See the [changelog](CHANGELOG.md).

Upload [the example](example/cathead.3mf) or your own project and ask the assistant to split it.

```text
Use $automated-3d-model-splitting to split this model and return only the assembled 3MF.
```

## Input and printing

- Select a single closed mesh with per-triangle `paint_color` and at least two usable paint regions. Single-color meshes, broken geometry and files with only standard material assignments are unsupported.
- Split the assembly into objects in your slicer, orient each part and check supports. Defaults are 0.2 mm total cut clearance, 0.2 mm per peg side and 0.3 mm at the tip. Test one joint first. Retained paint needs multicolor printing or hand finishing.

## CLI example

With dependencies installed, run this from the repository root.

```sh
python skills/automated-3d-model-splitting/scripts/split_painted_3mf.py --input example/cathead.3mf --output outputs/cathead_split_parts.3mf
```

Without `--output`, the CLI writes `<name>_split_parts.3mf` next to the input. Existing files are protected by default. See the [CLI reference](skills/automated-3d-model-splitting/references/cli-reference.md) for mesh selection, clearance and disabling pegs.

## License

This project uses [PolyForm Noncommercial 1.0.0](LICENSE). Permitted noncommercial and expressly permitted organizational uses are free. Other commercial uses require a [separate written commercial license](COMMERCIAL_LICENSE.md), with fees agreed separately. Preserve the required license terms and notices when distributing.

---

Current version: `4.0.0` · [Test results and verified scope](TEST_RESULTS.md) · [Contributing](CONTRIBUTING.md) · [PolyForm Noncommercial 1.0.0](LICENSE)
