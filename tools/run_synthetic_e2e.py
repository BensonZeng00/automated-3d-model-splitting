"""Smoke test the actual standalone entry point in an isolated directory."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET
import zipfile

from synthetic_fixture import CORE_NS, write_fixture

ENTRY = Path(__file__).resolve().parents[1] / "skills/automated-3d-model-splitting/scripts/split_painted_3mf.py"


def main(entry_script=ENTRY, working_directory=None):
    with tempfile.TemporaryDirectory() as tmp:
        source = write_fixture(Path(tmp) / "synthetic.3mf")
        result = subprocess.run([sys.executable, "-B", str(entry_script), "--input", str(source)],
                                cwd=working_directory or tmp, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        output = source.with_name("synthetic_split_parts.3mf")
        assert set(Path(tmp).iterdir()) == {source, output}
        assert json.loads(result.stdout)["part_count"] == 2
        with zipfile.ZipFile(output) as archive:
            model = ET.fromstring(archive.read("3D/3dmodel.model"))
        version = subprocess.check_output([sys.executable, "-B", str(entry_script), "--version"],
                                          cwd=working_directory or tmp, text=True).strip()
        metadata = f"{{{CORE_NS}}}metadata"
        generator = model.findtext(f"{metadata}[@name='automated-3d-model-splitting:Generator']")
        assembly = model.findtext(f".//{metadata}[@name='automated-3d-model-splitting:assembly']")
        assert generator == f"automated-3d-model-splitting {version}"
        assert json.loads(assembly)["generator_version"] == version
        assert len(model.findall(f".//{{{CORE_NS}}}mesh")) == 2
        assert len(model.findall(f".//{{{CORE_NS}}}component")) == 2
        assert len(model.findall(f".//{{{CORE_NS}}}item")) == 1
    print(json.dumps({"status": "passed"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
