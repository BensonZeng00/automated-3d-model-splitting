# Automated 3D Model Splitting

[简体中文（Default）](README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

**Turn a painted, one-piece model into parts you can print in separate colors and assemble.**

You find a cat model you love and want to print its eyes, nose, and ears separately. Then you open the file: the colors are separate, but the parts aren't. Splitting them yourself means learning to model, cut, and make matching sockets.

This tool helps you get past that step. Give your AI assistant a supported painted 3MF, and it separates suitable color regions into parts with matching assembly features. You receive a 3MF that keeps the original color assignments and assembly layout, ready for you to review in a slicer and prepare for printing.

It's for 3D printing hobbyists who want to make multicolor pieces without first learning part modeling. Printing a little cat shouldn't require enrolling in a modeling course.

## When it helps

| What gets in your way | How it helps |
| --- | --- |
| The model is painted, but you can't select its eyes, mouth, or decorations for separate printing | Turns suitable color regions into independent parts so you can plan their colors and prints separately |
| You want to print parts separately and assemble them, but don't know how to make mounting features | Adds matching inserts and sockets, with room for assembly |
| You're worried about losing colors or figuring out where each part belongs | Keeps the original color assignments, AMS filament slots, and assembly positions together in one model |

## See an example

The same cat head before and after splitting: a painted, one-piece model becomes an assembly where the ears, forehead marking, eyes, nose, and cheeks can be separate parts.

| Before: painted, but still one piece | After: print parts separately, then assemble |
| :---: | :---: |
| ![Original cat head model](example/cathead.png) | ![Automatically split cat head model](example/cathead-split.png) |

Left: before splitting. Right: an exploded view of the split parts.

[Download the cathead.3mf example](example/cathead.3mf)

## Will my model work?

The current focus is **Bambu painted-project 3MF files** containing paint information the tool can read. A `.3mf` extension or a colorful appearance alone doesn't guarantee compatibility. Ask your assistant to check the file first.

Automatic splitting of single-color models is not supported yet. Very thin features, damaged models, or complicated part relationships may need repair or your input on how to split them.

## Get started

This is a Skill for an AI assistant. Use an assistant environment that supports installing Skills, accessing model files, and running Python.

### 1. Ask your assistant to install it

Copy and send this prompt:

```text
Install the automated-3d-model-splitting Skill and its required dependencies from https://github.com/BensonZeng00/automated-3d-model-splitting.
```

The same notice is shown before installation and after success:

> 拆件可能消耗较多 token，复杂模型有可能失败；如果没有 Coding Plan，请谨慎使用，并对 token 消耗做好预期。明确确认后才安装

Your assistant obtains the repository, selects Python and the destination, runs the installer, and verifies the result using the [installation guide](tools/INSTALL.md). Read the notice and explicitly confirm before installation. Trying the cathead example is a separate choice afterward.

Start with the example to get familiar with the process, or provide your own model.

### 2. Provide a model and say what matters to you

Upload a painted 3MF or give your assistant its file location, then say:

```text
Use $automated-3d-model-splitting to split this model and return only the assembled 3MF.
```

### 3. Open the result and prepare your print

Select one closed mesh with triangle paint. The splitter groups connected regions and adds rectangular keys where there is enough material. Small markings may remain painted. The 3MF preserves assembly coordinates. Arrange the parts separately in your slicer, check supports and test the fit. Default clearance is 0.2 mm per key side and 0.3 mm at the end.

## License

This project uses [PolyForm Noncommercial 1.0.0](LICENSE). Permitted noncommercial and expressly permitted organizational uses are free. Other commercial uses require a [separate written commercial license](COMMERCIAL_LICENSE.md), with fees agreed separately. Preserve the required license terms and notices when distributing.

---

Current version: `3.0.0` · [Test results and verified scope](TEST_RESULTS.md) · [Contributing](CONTRIBUTING.md) · [PolyForm Noncommercial 1.0.0](LICENSE)
