import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

def load_model(xml, meshdir=None):
    import mujoco
    if not xml.is_file():
        raise FileNotFoundError(f"MJCF not found: {xml}\nPlace the script in the repo root or use --xml.")
    try:
        if meshdir is None:
            return mujoco.MjModel.from_xml_path(str(xml))
    except ValueError as error:
        # Only repair asset lookup. Other model compilation failures must surface.
        if not any(word in str(error).lower() for word in ("opening file", "not found", "could not open")):
            raise
        print(f"Native asset lookup failed; resolving mesh paths: {error}")
    tree = ET.parse(xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("strippath", "false").lower() == "true":
        raise ValueError("Resolve mesh paths in the MJCF first: compiler strippath=true is unsupported here.")
    directories = [meshdir.resolve()] if meshdir else []
    if compiler is not None:
        directory = compiler.get("meshdir", compiler.get("assetdir", ""))
        directories.append((xml.parent / directory).resolve())
    directories.extend([xml.parent, xml.parent.parent / "meshes"])
    for mesh in root.findall(".//asset/mesh"):
        filename = mesh.get("file")
        if not filename:
            continue
        original = Path(filename)
        exact = {((d / original).resolve()) for d in directories if (d / original).is_file()}
        if original.is_absolute() and original.is_file():
            exact = {original.resolve()}
        if not exact:
            exact = {(d / original.name).resolve() for d in directories if (d / original.name).is_file()}
        if len(exact) != 1:
            raise FileNotFoundError(f"Cannot uniquely resolve mesh {filename!r}. Use --meshdir /actual/mesh/folder.")
        mesh.set("file", str(exact.pop()))
    # Keep includes and non-mesh assets relative to the ORIGINAL XML folder.
    # Only file paths are changed; bodies, joint frames, axes and meshes are not.
    fd, temporary = tempfile.mkstemp(prefix=".tuner_model_", suffix=".xml", dir=xml.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(ET.tostring(root, encoding="unicode"))
        return mujoco.MjModel.from_xml_path(temporary)
    finally:
        os.unlink(temporary)

