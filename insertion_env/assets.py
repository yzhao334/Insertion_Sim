"""Generate YAM Pro URDF (preserving all collision primitives) and realistic connector CAD meshes."""

from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from insertion_env.config import CONNECTOR_SPECS, ConnectorSpec

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_YAM_XML = (
    REPO_ROOT / "reference" / "mujoco_menagerie" / "i2rt_yam" / "yam_linear_4310.xml"
)
UPSTREAM_ASSETS_DIR = (
    REPO_ROOT / "reference" / "mujoco_menagerie" / "i2rt_yam" / "assets"
)
ASSETS_DIR = REPO_ROOT / "assets"


def _parse_vec(s: str | None, default: Tuple[float, ...]) -> np.ndarray:
    if not s:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in s.split()], dtype=np.float64)


def _mj_quat_to_rot(q_wxyz: np.ndarray) -> Rotation:
    """Convert MuJoCo quaternion (w, x, y, z) to scipy Rotation."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return Rotation.identity()
    q = q / n
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def _compose_tf(
    p_a: np.ndarray, R_a: Rotation, p_b: np.ndarray, R_b: Rotation
) -> Tuple[np.ndarray, Rotation]:
    return p_a + R_a.apply(p_b), R_a * R_b


def _rot_to_urdf_rpy(R: Rotation) -> Tuple[float, float, float]:
    # URDF <origin rpy="r p y"/> is extrinsic XYZ = intrinsic ZYX.
    r, p, y = R.as_euler("xyz", degrees=False)
    return float(r), float(p), float(y)


def _fmt(vals: Tuple[float, ...] | List[float] | np.ndarray) -> str:
    return " ".join(f"{float(v):.6g}" for v in vals)


def _indent_xml(elem: ET.Element, level: int = 0) -> None:
    indent = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "  "
        for child in elem:
            _indent_xml(child, level + 1)
        if not child.tail or not child.tail.strip():  # type: ignore[undefined-variable]
            child.tail = indent
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = indent


def build_yam_pro_urdf(out_dir: Path | None = None, include_visuals: bool = True) -> Path:
    """Convert official i2rt_yam MJCF into a self-contained URDF preserving all collisions."""
    if not UPSTREAM_YAM_XML.exists():
        raise FileNotFoundError(
            f"Upstream YAM MJCF missing at {UPSTREAM_YAM_XML}. "
            "Run sparse checkout of mujoco_menagerie/i2rt_yam first."
        )

    out_root = out_dir or (ASSETS_DIR / "yam_pro")
    mesh_out = out_root / "meshes"
    mesh_out.mkdir(parents=True, exist_ok=True)

    mj_tree = ET.parse(UPSTREAM_YAM_XML)
    mj_root = mj_tree.getroot()

    # Map mesh asset names -> copied STL relative paths.
    mesh_map: Dict[str, str] = {}
    asset_elem = mj_root.find("asset")
    assert asset_elem is not None
    for m_elem in asset_elem.findall("mesh"):
        rel_file = m_elem.get("file", "")
        stem = m_elem.get("name") or Path(rel_file).stem
        src = UPSTREAM_ASSETS_DIR / rel_file
        dst_name = Path(rel_file).name
        if src.exists():
            shutil.copy2(src, mesh_out / dst_name)
        mesh_map[stem] = f"meshes/{dst_name}"

    urdf = ET.Element("robot", {"name": "yam_pro_linear_4310"})
    for mat_name, rgba in (
        ("yam_dark", "0.22 0.23 0.25 1.0"),
        ("yam_white", "0.86 0.87 0.89 1.0"),
        ("yam_col", "0.35 0.50 0.78 0.65"),
    ):
        m = ET.SubElement(urdf, "material", {"name": mat_name})
        ET.SubElement(m, "color", {"rgba": rgba})

    worldbody = mj_root.find("worldbody")
    assert worldbody is not None
    arm_body = worldbody.find("body[@name='arm']")
    assert arm_body is not None

    def _add_inertial(link_elem: ET.Element, inertial_elem: ET.Element | None) -> None:
        if inertial_elem is None:
            iner = ET.SubElement(link_elem, "inertial")
            ET.SubElement(iner, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            ET.SubElement(iner, "mass", {"value": "0.05"})
            ET.SubElement(iner, "inertia", {"ixx": "1e-5", "ixy": "0", "ixz": "0", "iyy": "1e-5", "iyz": "0", "izz": "1e-5"})
            return
        pos = _parse_vec(inertial_elem.get("pos"), (0, 0, 0))
        R = _mj_quat_to_rot(_parse_vec(inertial_elem.get("quat"), (1, 0, 0, 0)))
        mass = float(inertial_elem.get("mass", "0.1"))
        diag = _parse_vec(inertial_elem.get("diaginertia"), (1e-4, 1e-4, 1e-4))
        I_mat = R.as_matrix() @ np.diag(diag) @ R.as_matrix().T
        iner = ET.SubElement(link_elem, "inertial")
        ET.SubElement(iner, "origin", {"xyz": _fmt(pos), "rpy": "0 0 0"})
        ET.SubElement(iner, "mass", {"value": f"{mass:.6g}"})
        ET.SubElement(
            iner,
            "inertia",
            {
                "ixx": f"{I_mat[0, 0]:.6g}",
                "ixy": f"{I_mat[0, 1]:.6g}",
                "ixz": f"{I_mat[0, 2]:.6g}",
                "iyy": f"{I_mat[1, 1]:.6g}",
                "iyz": f"{I_mat[1, 2]:.6g}",
                "izz": f"{I_mat[2, 2]:.6g}",
            },
        )

    def _emit_geom(link_elem: ET.Element, geom_elem: ET.Element, p_acc: np.ndarray, R_acc: Rotation) -> None:
        g_class = geom_elem.get("class", "")
        g_pos = _parse_vec(geom_elem.get("pos"), (0, 0, 0))
        g_R = _mj_quat_to_rot(_parse_vec(geom_elem.get("quat"), (1, 0, 0, 0)))
        pos, R = _compose_tf(p_acc, R_acc, g_pos, g_R)
        rpy = _rot_to_urdf_rpy(R)

        if g_class == "visual":
            if not include_visuals:
                return
            mesh_key = geom_elem.get("mesh", "")
            if mesh_key not in mesh_map:
                return
            if mesh_key == "model2":
                pos = pos.copy()
                pos[2] = max(float(pos[2]), 0.0002)
            vis = ET.SubElement(link_elem, "visual")
            ET.SubElement(vis, "origin", {"xyz": _fmt(pos), "rpy": _fmt(rpy)})
            geo = ET.SubElement(vis, "geometry")
            ET.SubElement(geo, "mesh", {"filename": mesh_map[mesh_key]})
            mat_name = "yam_white" if geom_elem.get("material") == "white" else "yam_dark"
            ET.SubElement(vis, "material", {"name": mat_name})
            return

        # Collision geom (either box or capsule).
        g_type = geom_elem.get("type")
        if not g_type:
            # Default in class="collision" is capsule, in finger_*_collision is box.
            g_type = "box" if "finger" in g_class else "capsule"
        sz = _parse_vec(geom_elem.get("size"), (0.01, 0.01, 0.01))

        if g_type == "box":
            col = ET.SubElement(link_elem, "collision")
            ET.SubElement(col, "origin", {"xyz": _fmt(pos), "rpy": _fmt(rpy)})
            geo = ET.SubElement(col, "geometry")
            ET.SubElement(geo, "box", {"size": _fmt(2.0 * sz[:3])})
        elif g_type == "capsule":
            r = float(sz[0])
            half_len = float(sz[1]) if len(sz) > 1 else 0.01
            # Represent capsule as exact cylinder + 2 end spheres for 100% URDF/PhysX fidelity.
            col = ET.SubElement(link_elem, "collision")
            ET.SubElement(col, "origin", {"xyz": _fmt(pos), "rpy": _fmt(rpy)})
            geo = ET.SubElement(col, "geometry")
            ET.SubElement(geo, "cylinder", {"radius": f"{r:.6g}", "length": f"{2.0 * half_len:.6g}"})
            for sign in (-1.0, 1.0):
                cap_pos = pos + R.apply(np.array([0.0, 0.0, sign * half_len]))
                col_s = ET.SubElement(link_elem, "collision")
                ET.SubElement(col_s, "origin", {"xyz": _fmt(cap_pos), "rpy": "0 0 0"})
                geo_s = ET.SubElement(col_s, "geometry")
                ET.SubElement(geo_s, "sphere", {"radius": f"{r:.6g}"})

    def _walk_body(
        body_elem: ET.Element,
        parent_link: str | None,
        p_in_parent: np.ndarray,
        R_in_parent: Rotation,
    ) -> None:
        b_name = body_elem.get("name", "unnamed")
        b_pos = _parse_vec(body_elem.get("pos"), (0, 0, 0))
        b_R = _mj_quat_to_rot(_parse_vec(body_elem.get("quat"), (1, 0, 0, 0)))
        j_pos, j_R = _compose_tf(p_in_parent, R_in_parent, b_pos, b_R)

        link_elem = ET.SubElement(urdf, "link", {"name": b_name})
        _add_inertial(link_elem, body_elem.find("inertial"))

        if parent_link is not None:
            mj_jnt = body_elem.find("joint")
            if mj_jnt is None:
                jnt_elem = ET.SubElement(
                    urdf, "joint", {"name": f"{parent_link}_to_{b_name}", "type": "fixed"}
                )
                ET.SubElement(jnt_elem, "parent", {"link": parent_link})
                ET.SubElement(jnt_elem, "child", {"link": b_name})
                ET.SubElement(jnt_elem, "origin", {"xyz": _fmt(j_pos), "rpy": _fmt(_rot_to_urdf_rpy(j_R))})
            else:
                j_name = mj_jnt.get("name", b_name)
                j_cls = mj_jnt.get("class", "")
                if j_cls == "finger":
                    mj_type = mj_jnt.get("type", "slide")
                    rng = _parse_vec(mj_jnt.get("range"), (-0.005, 0.0475))
                    axis_str = mj_jnt.get("axis", "0 0 -1")
                    eff, vel = "100.0", "1.0"
                else:
                    mj_type = mj_jnt.get("type", "hinge")
                    rng = _parse_vec(mj_jnt.get("range"), (-3.14, 3.14))
                    axis_str = mj_jnt.get("axis", "0 0 1")
                    eff = "28.0" if j_cls == "dm4340" else "10.0"
                    vel = "6.0"
                urdf_type = "prismatic" if mj_type == "slide" else "revolute"
                jnt_elem = ET.SubElement(urdf, "joint", {"name": j_name, "type": urdf_type})
                ET.SubElement(jnt_elem, "parent", {"link": parent_link})
                ET.SubElement(jnt_elem, "child", {"link": b_name})
                ET.SubElement(jnt_elem, "origin", {"xyz": _fmt(j_pos), "rpy": _fmt(_rot_to_urdf_rpy(j_R))})
                ET.SubElement(jnt_elem, "axis", {"xyz": axis_str})
                ET.SubElement(
                    jnt_elem,
                    "limit",
                    {
                        "lower": f"{rng[0]:.6g}",
                        "upper": f"{rng[1]:.6g}",
                        "effort": eff,
                        "velocity": vel,
                    },
                )
                ET.SubElement(jnt_elem, "dynamics", {"damping": "0.05", "friction": "0.1"})

        def _walk_children(container: ET.Element, p_acc: np.ndarray, R_acc: Rotation) -> None:
            for ch in container:
                if ch.tag == "geom":
                    _emit_geom(link_elem, ch, p_acc, R_acc)
                elif ch.tag == "frame":
                    fp = _parse_vec(ch.get("pos"), (0, 0, 0))
                    fR = _mj_quat_to_rot(_parse_vec(ch.get("quat"), (1, 0, 0, 0)))
                    np_acc, nR_acc = _compose_tf(p_acc, R_acc, fp, fR)
                    _walk_children(ch, np_acc, nR_acc)
                elif ch.tag == "body":
                    _walk_body(ch, b_name, p_acc, R_acc)

        _walk_children(body_elem, np.zeros(3), Rotation.identity())

    _walk_body(arm_body, None, np.zeros(3), Rotation.identity())

    # Add explicit pinch_site link on link_6 at exact grasp_site offset [0, 0, 0.1347].
    pinch_link = ET.SubElement(urdf, "link", {"name": "pinch_site"})
    _add_inertial(pinch_link, None)
    pinch_jnt = ET.SubElement(urdf, "joint", {"name": "link_6_to_pinch_site", "type": "fixed"})
    ET.SubElement(pinch_jnt, "parent", {"link": "link_6"})
    ET.SubElement(pinch_jnt, "child", {"link": "pinch_site"})
    ET.SubElement(pinch_jnt, "origin", {"xyz": "0 0 0.1347", "rpy": "0 0 0"})

    # Add exact pad-center site links on left_pad / right_pad so pad_gap reflects fingertip pad distance.
    for side in ("left", "right"):
        pad_link_el = urdf.find(f"./link[@name='{side}_pad']")
        assert pad_link_el is not None
        col_orig = pad_link_el.find("collision/origin")
        assert col_orig is not None
        site_link = ET.SubElement(urdf, "link", {"name": f"{side}_pad_site"})
        _add_inertial(site_link, None)
        sj = ET.SubElement(urdf, "joint", {"name": f"{side}_pad_to_site", "type": "fixed"})
        ET.SubElement(sj, "parent", {"link": f"{side}_pad"})
        ET.SubElement(sj, "child", {"link": f"{side}_pad_site"})
        ET.SubElement(sj, "origin", {"xyz": col_orig.get("xyz", "0 0 0"), "rpy": col_orig.get("rpy", "0 0 0")})

    _indent_xml(urdf)
    fname = "yam_linear_4310.urdf" if include_visuals else "yam_linear_4310_phys.urdf"
    urdf_path = out_root / fname
    ET.ElementTree(urdf).write(urdf_path, encoding="utf-8", xml_declaration=True)
    return urdf_path


def _box_mesh(size_xyz: Tuple[float, float, float], center_xyz: Tuple[float, float, float]) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=size_xyz)
    m.apply_translation(center_xyz)
    return m


def _beveled_nose_mesh(
    wx: float, dy: float, h: float, bevel: float, center_xy: Tuple[float, float] = (0.0, 0.0)
) -> trimesh.Trimesh:
    """Create a watertight beveled mating nose (45-deg bottom chamfer) via convex hull."""
    hx, hy = 0.5 * wx, 0.5 * dy
    b = min(bevel, 0.45 * min(wx, dy), 0.35 * h)
    hx_b, hy_b = max(1e-4, hx - b), max(1e-4, hy - b)
    verts = np.array(
        [
            [-hx_b, -hy_b, 0.0],
            [hx_b, -hy_b, 0.0],
            [hx_b, hy_b, 0.0],
            [-hx_b, hy_b, 0.0],
            [-hx, -hy, b],
            [hx, -hy, b],
            [hx, hy, b],
            [-hx, hy, b],
            [-hx, -hy, h],
            [hx, -hy, h],
            [hx, hy, h],
            [-hx, hy, h],
        ],
        dtype=np.float64,
    )
    verts[:, 0] += center_xy[0]
    verts[:, 1] += center_xy[1]
    hull = trimesh.Trimesh(vertices=verts, process=True).convex_hull
    return hull


def _entry_chamfer_wall(
    span_len: float,
    wall_t: float,
    chamfer_h: float,
    inward_sign: float,
    axis: str,
    inner_coord: float,
    z_top: float,
    center_ortho: float = 0.0,
) -> trimesh.Trimesh:
    """Build a watertight prism wall segment whose bottom inner edge starts flush at inner_coord."""
    # Vertices in 2D profile (coord along normal axis, z), extruded along tangent axis.
    # At z = z_top, inner face is at inner_coord; flares outward by chamfer_h at z = z_top + chamfer_h.
    # Note: inward_sign = +1 means wall sits on the + side of cavity (outer > inner).
    s = inward_sign
    c_in = inner_coord
    c_flare = inner_coord + s * chamfer_h
    c_out = inner_coord + s * wall_t
    # Ensure c_out >= c_flare (or wall thick enough)
    if s > 0:
        c_out = max(c_out, c_flare + 0.0008)
    else:
        c_out = min(c_out, c_flare - 0.0008)

    # Build 8 vertices of a trapezoidal wedge prism.
    half_s = 0.5 * span_len
    if axis == "y":
        # Normal along Y, extruded along X.
        pts = np.array(
            [
                [center_ortho - half_s, c_in, z_top],
                [center_ortho + half_s, c_in, z_top],
                [center_ortho + half_s, c_out, z_top],
                [center_ortho - half_s, c_out, z_top],
                [center_ortho - half_s, c_flare, z_top + chamfer_h],
                [center_ortho + half_s, c_flare, z_top + chamfer_h],
                [center_ortho + half_s, c_out, z_top + chamfer_h],
                [center_ortho - half_s, c_out, z_top + chamfer_h],
            ]
        )
    else:
        # Normal along X, extruded along Y.
        pts = np.array(
            [
                [c_in, center_ortho - half_s, z_top],
                [c_in, center_ortho + half_s, z_top],
                [c_out, center_ortho + half_s, z_top],
                [c_out, center_ortho - half_s, z_top],
                [c_flare, center_ortho - half_s, z_top + chamfer_h],
                [c_flare, center_ortho + half_s, z_top + chamfer_h],
                [c_out, center_ortho + half_s, z_top + chamfer_h],
                [c_out, center_ortho - half_s, z_top + chamfer_h],
            ]
        )
    return trimesh.Trimesh(vertices=pts, process=True).convex_hull


def _make_pbr_part(
    mesh: trimesh.Trimesh,
    rgba_u8: Tuple[int, int, int, int],
    metallic: float = 0.05,
    roughness: float = 0.55,
) -> trimesh.Trimesh:
    m = mesh.copy()
    m.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=list(rgba_u8),
            metallicFactor=float(metallic),
            roughnessFactor=float(roughness),
        )
    )
    return m


def build_connector_assets(
    connector_type: str,
    clearance_mm: float | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Build realistic visual + matched convex collision CAD meshes for a connector & PCB socket."""
    if connector_type not in CONNECTOR_SPECS:
        raise ValueError(f"Unknown connector_type={connector_type}. Expected one of {list(CONNECTOR_SPECS)}")
    spec: ConnectorSpec = CONNECTOR_SPECS[connector_type]
    c = (spec.default_clearance_mm if clearance_mm is None else float(clearance_mm)) * 1e-3

    cdir = out_dir or (ASSETS_DIR / "connectors" / connector_type)
    plug_col_dir = cdir / "plug_collision"
    sock_col_dir = cdir / "socket_collision"
    for d in (cdir, plug_col_dir, sock_col_dir):
        if d.exists() and d != cdir:
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    for stale_obj in (cdir / "plug_visual.obj", cdir / "socket_visual.obj"):
        if stale_obj.exists():
            stale_obj.unlink()

    # --- 1. Connector Plug ---
    plug_col_parts: List[trimesh.Trimesh] = []
    plug_vis_scene = trimesh.Scene()
    p_idx = 0

    def _add_plug_vis(m: trimesh.Trimesh, rgba_u8: Tuple[int, int, int, int], met: float, rough: float) -> None:
        nonlocal p_idx
        plug_vis_scene.add_geometry(_make_pbr_part(m, rgba_u8, met, rough), node_name=f"plug_{p_idx:02d}")
        p_idx += 1

    if connector_type == "rj45":
        nose_col, nose_met, nose_rough = (155, 166, 180, 230), 0.05, 0.18   # smoke polycarbonate
        key_col, key_met, key_rough = (155, 166, 180, 230), 0.05, 0.18
        collar_col, collar_met, collar_rough = (34, 36, 40, 255), 0.05, 0.72
        handle_col, handle_met, handle_rough = (34, 36, 40, 255), 0.05, 0.72
        pin_col, pin_met, pin_rough = (222, 180, 52, 255), 0.92, 0.22       # 24k gold pins
    elif connector_type == "molex":
        nose_col, nose_met, nose_rough = (232, 226, 210, 255), 0.0, 0.42    # warm ivory nylon
        key_col, key_met, key_rough = (232, 226, 210, 255), 0.0, 0.42
        collar_col, collar_met, collar_rough = (42, 44, 48, 255), 0.05, 0.68
        handle_col, handle_met, handle_rough = (42, 44, 48, 255), 0.05, 0.68
        pin_col, pin_met, pin_rough = (200, 204, 208, 255), 0.88, 0.25      # tinned brass pins
    else:  # usbc
        nose_col, nose_met, nose_rough = (195, 200, 208, 255), 0.92, 0.22   # brushed stainless shell
        key_col, key_met, key_rough = (195, 200, 208, 255), 0.92, 0.22
        collar_col, collar_met, collar_rough = (30, 32, 36, 255), 0.05, 0.75
        handle_col, handle_met, handle_rough = (30, 32, 36, 255), 0.05, 0.75
        pin_col, pin_met, pin_rough = (222, 180, 52, 255), 0.92, 0.22

    nose_mesh = _beveled_nose_mesh(
        spec.nose_width_x, spec.nose_depth_y, spec.nose_height, spec.tip_bevel
    )
    plug_col_parts.append(nose_mesh)
    _add_plug_vis(nose_mesh, nose_col, nose_met, nose_rough)

    # Keying features on +Y side of mating nose (recessed slightly above bottom bevel).
    key_z0 = spec.tip_bevel + 0.0012
    key_h = spec.nose_height - key_z0
    if spec.key_mode == "center_latch":
        k_mesh = _beveled_nose_mesh(
            spec.key_width_x,
            spec.key_protrusion_y,
            key_h,
            0.0005,
            center_xy=(0.0, 0.5 * spec.nose_depth_y + 0.5 * spec.key_protrusion_y - 0.0001),
        )
        k_mesh.apply_translation((0.0, 0.0, key_z0))
        plug_col_parts.append(k_mesh)
        _add_plug_vis(k_mesh, key_col, key_met, key_rough)
    elif spec.key_mode == "twin_ribs":
        for sign in (-1.0, 1.0):
            r_mesh = _beveled_nose_mesh(
                spec.key_width_x,
                spec.key_protrusion_y,
                key_h,
                0.0004,
                center_xy=(
                    sign * spec.key_offset_x,
                    0.5 * spec.nose_depth_y + 0.5 * spec.key_protrusion_y - 0.0001,
                ),
            )
            r_mesh.apply_translation((0.0, 0.0, key_z0))
            plug_col_parts.append(r_mesh)
            _add_plug_vis(r_mesh, key_col, key_met, key_rough)

    collar_mesh = _box_mesh(
        (spec.collar_x, spec.collar_y, spec.collar_h),
        (0.0, 0.0, spec.nose_height + 0.5 * spec.collar_h),
    )
    plug_col_parts.append(collar_mesh)
    _add_plug_vis(collar_mesh, collar_col, collar_met, collar_rough)

    handle_mesh = _box_mesh(
        (spec.handle_x, spec.handle_y, spec.handle_h),
        (0.0, 0.0, spec.nose_height + spec.collar_h + 0.5 * spec.handle_h),
    )
    plug_col_parts.append(handle_mesh)
    _add_plug_vis(handle_mesh, handle_col, handle_met, handle_rough)

    # Realistic recessed gold/tinned pin visual strip inside nose (visual only).
    if connector_type in ("rj45", "molex"):
        n_pins = 8 if connector_type == "rj45" else 4
        pitch = (spec.nose_width_x - 0.003) / max(1, n_pins)
        for i in range(n_pins):
            px = (i - 0.5 * (n_pins - 1)) * pitch
            pin_m = _box_mesh(
                (0.45 * pitch, 0.0004, 0.0035),
                (px, -0.5 * spec.nose_depth_y - 0.0001, 0.0035),
            )
            _add_plug_vis(pin_m, pin_col, pin_met, pin_rough)

    for i, part in enumerate(plug_col_parts):
        part.export(plug_col_dir / f"part_{i:02d}.stl")
    plug_vis_scene.export(cdir / "plug_visual.glb")

    # --- 2. Realistic PCB-Mounted Socket ---
    sock_col_parts: List[trimesh.Trimesh] = []
    sock_vis_scene = trimesh.Scene()
    s_idx = 0

    def _add_sock_vis(m: trimesh.Trimesh, rgba_u8: Tuple[int, int, int, int], met: float, rough: float) -> None:
        nonlocal s_idx
        sock_vis_scene.add_geometry(_make_pbr_part(m, rgba_u8, met, rough), node_name=f"sock_{s_idx:02d}")
        s_idx += 1

    pcb_col, pcb_met, pcb_rough = (22, 84, 44, 255), 0.05, 0.45  # FR-4 solder-mask green
    if connector_type == "molex":
        shell_col, shell_met, shell_rough = (232, 226, 210, 255), 0.0, 0.42
        inner_col, inner_met, inner_rough = (195, 190, 178, 255), 0.0, 0.55
    elif connector_type == "usbc":
        shell_col, shell_met, shell_rough = (195, 200, 208, 255), 0.92, 0.22
        inner_col, inner_met, inner_rough = (28, 30, 34, 255), 0.05, 0.75
    else:  # rj45
        shell_col, shell_met, shell_rough = (180, 186, 194, 255), 0.82, 0.28  # brushed nickel-steel EMI shield
        inner_col, inner_met, inner_rough = (28, 30, 34, 255), 0.05, 0.75

    hx_in = 0.5 * spec.nose_width_x + c
    hy_in = 0.5 * spec.nose_depth_y + c
    wt = spec.socket_wall_t
    zf = spec.socket_floor_z
    hc = spec.cavity_depth
    z_top = zf + hc
    ch = spec.socket_chamfer

    # Account for keying recess on +Y side.
    key_y_extra = (spec.key_protrusion_y + c) if spec.key_mode != "none" else 0.0
    pcb_h = 0.0024
    pcb_w = max(0.040, 2.0 * (hx_in + wt) + 0.014)
    pcb_d = max(0.036, 2.0 * (hy_in + wt) + key_y_extra + 0.014)
    pcb_mesh = _box_mesh((pcb_w, pcb_d, pcb_h), (0.0, 0.5 * key_y_extra, 0.5 * pcb_h))
    sock_col_parts.append(pcb_mesh)
    _add_sock_vis(pcb_mesh, pcb_col, pcb_met, pcb_rough)

    # Solid cavity floor from pcb_h up to zf.
    outer_hx = hx_in + wt
    outer_hy_neg = hy_in + wt
    outer_hy_pos = hy_in + key_y_extra + wt
    floor_cy = 0.5 * (outer_hy_pos - outer_hy_neg)
    floor_hy = 0.5 * (outer_hy_pos + outer_hy_neg)
    floor_h = zf - pcb_h
    if floor_h > 1e-4:
        fl_m = _box_mesh((2.0 * outer_hx, 2.0 * floor_hy, floor_h), (0.0, floor_cy, pcb_h + 0.5 * floor_h))
        sock_col_parts.append(fl_m)
        _add_sock_vis(fl_m, inner_col, inner_met, inner_rough)

    # Left (-X) & Right (+X) cavity walls + flush 45-deg entry bevels.
    wall_y_span = 2.0 * floor_hy
    for sign in (-1.0, 1.0):
        w_m = _box_mesh((wt, wall_y_span, hc), (sign * (hx_in + 0.5 * wt), floor_cy, zf + 0.5 * hc))
        c_m = _entry_chamfer_wall(wall_y_span, wt, ch, sign, "x", sign * hx_in, z_top, center_ortho=floor_cy)
        sock_col_parts.extend([w_m, c_m])
        _add_sock_vis(w_m, shell_col, shell_met, shell_rough)
        _add_sock_vis(c_m, shell_col, shell_met, shell_rough)

    # Back (-Y) cavity wall + flush entry bevel.
    back_m = _box_mesh((2.0 * hx_in, wt, hc), (0.0, -(hy_in + 0.5 * wt), zf + 0.5 * hc))
    back_c = _entry_chamfer_wall(2.0 * hx_in, wt, ch, -1.0, "y", -hy_in, z_top, center_ortho=0.0)
    sock_col_parts.extend([back_m, back_c])
    _add_sock_vis(back_m, shell_col, shell_met, shell_rough)
    _add_sock_vis(back_c, shell_col, shell_met, shell_rough)

    # Front (+Y) wall with exact keyway slots!
    if spec.key_mode == "none":
        front_m = _box_mesh((2.0 * hx_in, wt, hc), (0.0, hy_in + 0.5 * wt, zf + 0.5 * hc))
        front_c = _entry_chamfer_wall(2.0 * hx_in, wt, ch, 1.0, "y", hy_in, z_top, center_ortho=0.0)
        sock_col_parts.extend([front_m, front_c])
        _add_sock_vis(front_m, shell_col, shell_met, shell_rough)
        _add_sock_vis(front_c, shell_col, shell_met, shell_rough)
    elif spec.key_mode == "center_latch":
        slot_hx = 0.5 * spec.key_width_x + c
        sh_w = hx_in - slot_hx
        if sh_w > 1e-4:
            for sign in (-1.0, 1.0):
                cx = sign * (slot_hx + 0.5 * sh_w)
                sh_m = _box_mesh((sh_w, key_y_extra + wt, hc), (cx, hy_in + 0.5 * (key_y_extra + wt), zf + 0.5 * hc))
                sh_c = _entry_chamfer_wall(sh_w, key_y_extra + wt, ch, 1.0, "y", hy_in, z_top, center_ortho=cx)
                sock_col_parts.extend([sh_m, sh_c])
                _add_sock_vis(sh_m, shell_col, shell_met, shell_rough)
                _add_sock_vis(sh_c, shell_col, shell_met, shell_rough)
        backstop_m = _box_mesh((2.0 * slot_hx + 0.001, wt, hc), (0.0, hy_in + key_y_extra + 0.5 * wt, zf + 0.5 * hc))
        backstop_c = _entry_chamfer_wall(2.0 * slot_hx + 0.001, wt, ch, 1.0, "y", hy_in + key_y_extra, z_top, center_ortho=0.0)
        sock_col_parts.extend([backstop_m, backstop_c])
        _add_sock_vis(backstop_m, shell_col, shell_met, shell_rough)
        _add_sock_vis(backstop_c, shell_col, shell_met, shell_rough)
    elif spec.key_mode == "twin_ribs":
        # Two key slots at x = ±key_offset_x -> three front shoulders + outer backstop.
        r_hx = 0.5 * spec.key_width_x + c
        s1 = spec.key_offset_x - r_hx
        s2 = spec.key_offset_x + r_hx
        segments = [
            (-hx_in, -s2),
            (-s1, s1),
            (s2, hx_in),
        ]
        for x0, x1 in segments:
            if x1 - x0 > 1e-4:
                cx = 0.5 * (x0 + x1)
                w_seg = x1 - x0
                sh_m = _box_mesh((w_seg, key_y_extra + wt, hc), (cx, hy_in + 0.5 * (key_y_extra + wt), zf + 0.5 * hc))
                sh_c = _entry_chamfer_wall(w_seg, key_y_extra + wt, ch, 1.0, "y", hy_in, z_top, center_ortho=cx)
                sock_col_parts.extend([sh_m, sh_c])
                _add_sock_vis(sh_m, shell_col, shell_met, shell_rough)
                _add_sock_vis(sh_c, shell_col, shell_met, shell_rough)
        backstop_m = _box_mesh((2.0 * hx_in, wt, hc), (0.0, hy_in + key_y_extra + 0.5 * wt, zf + 0.5 * hc))
        backstop_c = _entry_chamfer_wall(2.0 * hx_in, wt, ch, 1.0, "y", hy_in + key_y_extra, z_top, center_ortho=0.0)
        sock_col_parts.extend([backstop_m, backstop_c])
        _add_sock_vis(backstop_m, shell_col, shell_met, shell_rough)
        _add_sock_vis(backstop_c, shell_col, shell_met, shell_rough)

    # Add realistic PCB surface mount pins / solder pads (visual only).
    for px_s in (-0.5 * pcb_w + 0.005, 0.5 * pcb_w - 0.005):
        for py_s in (-0.5 * pcb_d + 0.005, 0.5 * pcb_d - 0.005):
            pad_m = _box_mesh((0.003, 0.003, 0.0004), (px_s, py_s + 0.5 * key_y_extra, pcb_h + 0.0002))
            _add_sock_vis(pad_m, (205, 208, 212, 255), 0.85, 0.25)

    for i, part in enumerate(sock_col_parts):
        part.export(sock_col_dir / f"part_{i:02d}.stl")
    sock_vis_scene.export(cdir / "socket_visual.glb")
    trimesh.util.concatenate(sock_col_parts).export(cdir / "socket_nonconvex.stl")

    meta = {
        "connector_type": connector_type,
        "clearance_mm": round(c * 1000.0, 4),
        "plug_col_parts": len(plug_col_parts),
        "socket_col_parts": len(sock_col_parts),
    }
    (cdir / "meta.json").write_text(json.dumps(meta, indent=2))
    return cdir
