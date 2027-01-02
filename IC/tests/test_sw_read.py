"""SolidWorks file reader (tools/cad/sw_read.py) and the corner measurement (tools/cad/brake_corner.py)."""
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "cad"))

import sw_read as SW          # noqa: E402

CORNER = ROOT / "data" / "cad" / "Rotor_Corner_Assembly.SLDASM"
NOOD = ROOT / "data" / "cad" / "633-01-17IC Nood.SLDPRT"


def _record(name, payload):
    comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    body = comp.compress(payload) + comp.flush()
    nm = bytes(((b << 4) & 0xF0) | (b >> 4) for b in name.encode())
    return b"\x14\x00\x06\x00\x08\x00" + struct.pack("<5I", 0, 0, len(body), len(payload), len(nm)) + nm + body


def _face(points, normals, strips):
    f32 = lambda a: np.asarray(a, "<f4").tobytes()
    return (struct.pack("<4I", 4, 8, 2, len(strips)) + np.asarray(strips, "<u4").tobytes()
            + struct.pack("<4I", 12, 100, 2, len(points)) + f32(points)
            + struct.pack("<4I", 12, 100, 2, len(points)) + f32(normals))


def test_reads_streams_strips_and_dimensions(tmp_path):
    """A hand-built file: a 20 x 10 mm rectangle as one 4-point strip plus a 3-point strip."""
    pts = [[0, 0, 0], [0.02, 0, 0], [0, 0.01, 0], [0.02, 0.01, 0], [0, 0, 0.005], [0.02, 0, 0.005], [0, 0.01, 0.005]]
    nrm = [[0, 0, 1]] * 4 + [[0, 0, -1]] * 3
    xml = ('<?xml version="1.0"?><Keywords Name="demo"><Configuration Name="Default" Material="AISI 1020"/>'
           '<Feature Name="NoseEnd" Type="Plane"><Dimension Name="D1">16.2</Dimension></Feature></Keywords>')
    path = tmp_path / "demo.SLDPRT"
    path.write_bytes(b"\x00" * 16 + _record("Contents/DisplayLists", b"junk" + _face(pts, nrm, [4, 3]) + b"tail")
                     + _record("swXmlContents/KeyWords", xml.encode()) + _record("PreviewPNG", b"\x89PNG"))
    f = SW.SwFile(path)
    assert not f.is_assembly and f.material() == "AISI 1020"
    assert f.dimensions() == {"NoseEnd": {"D1": "16.2"}}
    assert f.preview_png() == b"\x89PNG"
    m = f.meshes()["demo"]
    assert len(m.tris) == 3 and len(m.faces) == 1
    assert m.area() == pytest.approx(0.02 * 0.01 + 0.5 * 0.02 * 0.01, rel=1e-6)
    n = np.cross(m.tris[:, 1] - m.tris[:, 0], m.tris[:, 2] - m.tris[:, 0])
    assert np.all(n[:2, 2] > 0) and n[2, 2] < 0                         # wound to the stored normals
    m.write_stl(tmp_path / "demo.STL")                                  # mm, binary
    raw = (tmp_path / "demo.STL").read_bytes()
    assert struct.unpack("<I", raw[80:84])[0] == 3 and len(raw) == 84 + 50 * 3
    with pytest.raises(ValueError):
        (tmp_path / "x.SLDPRT").write_bytes(b"not a solidworks file")
        SW.SwFile(tmp_path / "x.SLDPRT")


def test_component_places_points():
    M = np.eye(4)
    M[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    M[3, :3] = [0.1, 0.2, 0.3]
    c = SW.Component("p", "p.SLDPRT", M)
    assert c.place([[1.0, 0.0, 0.0]])[0] == pytest.approx([0.1, 1.2, 0.3])


@pytest.mark.skipif(not CORNER.exists(), reason="corner assembly not present")
def test_corner_assembly_measurements():
    import brake_corner as BC
    f = SW.SwFile(CORNER)
    names = [c.name for c in f.components()]
    assert names.count("542-04-16IC Rotor Button") == 6 and "542-01-17IC Brake Rotor" in names
    meshes = f.meshes()
    rotor = meshes["542-01-17IC Brake Rotor"]
    assert len(rotor.faces) == 91                                       # every CAD face decoded
    # a closed solid: volume by the divergence theorem is the same from any origin
    shifted = SW.Mesh("r", rotor.tris + [0.3, -0.2, 0.5])
    assert shifted.volume() == pytest.approx(rotor.volume(), rel=1e-6)

    m = BC.measure_corner(CORNER, piston_diameter=0.028448)
    r, p, c = m["rotor"], m["pads"], m["caliper"]
    assert 2 * r["outer_radius"] == pytest.approx(0.19423, abs=2e-5)
    assert r["thickness"] == pytest.approx(0.00475, abs=1e-5)
    assert r["volume"] < math.pi * r["outer_radius"] ** 2 * r["thickness"]
    assert r["mass"] == pytest.approx(7850 * r["volume"]) and 0.5 < r["mass"] < 0.8
    assert r["buttons"] == {"count": 6, "pitch_radius": pytest.approx(0.05461, abs=1e-5)}
    assert "Recessed Slots Only" in r["alternates"]
    assert p["count"] == 2 and p["area"] == pytest.approx(12.10e-4, rel=5e-3)
    assert p["r_inner"] < p["r_uniform_wear"] < p["r_mean"] < p["r_outer"] <= r["outer_radius"] + 1e-9
    assert p["lining_thickness"] == pytest.approx(0.00419, abs=2e-5)
    assert c["part"] == "Brake Calipers New" and c["hidden_alternates"] == ["542-02-16IC Brake Caliper (Original)"]
    assert p["r_inner"] < c["piston_axis_radius"] < p["r_outer"]
    assert m["effective_radius"] == pytest.approx(0.0822, abs=2e-4)
    assert m["piston"]["fits_housing"] and m["piston"]["torque_per_bar_per_mu"] == pytest.approx(
        2 * math.pi * 0.028448 ** 2 / 4 * m["effective_radius"] * 1e5)
    assert "rotor_mass_front" in BC.config_block(m)


@pytest.mark.skipif(not CORNER.exists(), reason="corner assembly not present")
def test_config_brakes_match_the_corner_cad():
    import brake_corner as BC
    from fsae_vd import load_config
    b = load_config(ROOT / "configs" / "ct17_baseline.yaml").brakes
    m = BC.measure_corner(CORNER)
    assert b.rotor_radius_front == pytest.approx(m["effective_radius"], abs=1e-4)
    assert b.rotor_mass_front == pytest.approx(m["rotor"]["mass"], abs=1e-3)
    assert b.rotor_area_front == pytest.approx(m["rotor"]["area_total"], rel=1e-3)
    assert b.pad_area_front == pytest.approx(m["pads"]["area"], rel=1e-3)
    assert b.rotor_outer_radius_front == pytest.approx(m["rotor"]["outer_radius"], abs=1e-5)


@pytest.mark.skipif(not NOOD.exists(), reason="nood part not present")
def test_nood_part():
    f = SW.SwFile(NOOD)
    assert f.dimensions()["NoseEnd"]["D1"] == "16.2" and f.components() == []
    m = f.meshes()[NOOD.stem]
    lo, hi = m.bounds()
    assert hi - lo == pytest.approx([0.4817, 0.6258, 1.1561], abs=1e-3)   # width, height, length [m]
    assert lo[0] == pytest.approx(-hi[0], abs=1e-6)                       # symmetric about the centerline


def _tree(tmp_path):
    """Top assembly -> sub-assembly (moved +1 m in x) -> part (moved +0.5 m in z); one hidden copy."""
    ns = 'xmlns="http://www.solidworks.com/sw2003/schema"'
    T = lambda x, y, z: " ".join(map(str, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]))
    xml = (f'<?xml version="1.0"?><swSolidWorks {ns}><swModelList>'
           f'<swModel id="1" swName="Top"><swReference swComponentName="Sub" swModelRef="2" swTransform="{T(1, 0, 0)}"/>'
           f'<swReference swComponentName="Sub" swModelRef="2" swHidden="YES" swTransform="{T(5, 0, 0)}"/></swModel>'
           f'<swModel id="2" swName="Sub" swFileRef="f2"><swReference swComponentName="Block" swModelRef="3" swTransform="{T(0, 0, 0.5)}"/></swModel>'
           f'<swModel id="3" swName="Block" swFileRef="f3"/></swModelList>'
           f'<swConfigurationList><swConfiguration swName="Default" swModelRef="1"/></swConfigurationList></swSolidWorks>')
    path = tmp_path / "top.SLDASM"
    path.write_bytes(b"\x00" * 16 + _record("swXmlContents/COMPINSTANCETREE", xml.encode()))
    return SW.SwFile(path)


def test_instances_walk_sub_assemblies(tmp_path):
    f = _tree(tmp_path)
    inst = f.instances()
    assert [c.name for c in inst] == ["Block", "Block"]
    assert inst[0].place([[0.0, 0.0, 0.0]])[0] == pytest.approx([1.0, 0.0, 0.5])   # part matrix times the sub-assembly's
    assert not inst[0].hidden and inst[1].hidden                                        # hidden above it: hidden
    assert len(f.instances(visible_only=True)) == 1


def test_directory_long_and_nested_names(tmp_path):
    """A record name over 254 characters uses a 2-byte length; a nested part is named by its last path segment."""
    sub = "S" * 200
    nm = f"{sub}-1@Top/Block-1@{sub}"
    rec = lambda name, tail: (b"\xff\xfe\xff" + (bytes([len(name)]) if len(name) < 255 else b"\xff" + len(name).to_bytes(2, "little"))
                              + name.encode("utf-16le") + tail)
    key = b"ABCDEFGH"
    d = rec(nm, b"\x00" * 20 + key) + rec("blk", b"\x01\x00\x00\x00")
    f = SW.SwFile.__new__(SW.SwFile)
    f.streams = {"FaceTessellations/Directory": d}
    assert f._tess_directory() == {"Block": key}


def test_side_profile_draws_a_box():
    pytest.importorskip("PIL")
    # a 2 x 1 x 0.5 m box (x long, y up), as 12 outward triangles
    v = np.array([[x, y, z] for x in (0, 2) for y in (0, 1) for z in (0, 0.5)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = np.array([[v[a], v[b], v[c]] for a, b, c, d in q] + [[v[a], v[c], v[d]] for a, b, c, d in q])
    E = SW.profile_edges(tris, render_width=400, length_axis=0)
    assert E.any() and not E[E.shape[0] // 2, E.shape[1] // 2]                # an outline, empty inside
    img = SW.side_profile(tris, color="#2dd4bf", width=300, render_width=400, length_axis=0)
    a = np.asarray(img)
    assert img.size[0] == 300 and img.mode == "RGBA"
    assert a[..., 3].max() > 200 and a[a.shape[0] // 2, a.shape[1] // 2, 3] == 0
    assert tuple(a[a[..., 3] > 200][0, :3]) == (0x2D, 0xD4, 0xBF)
