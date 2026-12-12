"""Audit and visualize YAM Pro and connector visual-vs-collision geometry without Vulkan."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from insertion_env.config import CONNECTOR_SPECS, GRIPPER_OPEN, Q_ARM_HOME

YAM_URDF = REPO_ROOT / "assets" / "yam_pro" / "yam_linear_4310.urdf"
DOCS_DIR = REPO_ROOT / "docs"


def _parse_vec(s: str | None, default: Tuple[float, ...]) -> np.ndarray:
    if not s:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in s.split()], dtype=np.float64)


def _urdf_tf(origin_elem: ET.Element | None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if origin_elem is None:
        return T
    xyz = _parse_vec(origin_elem.get("xyz"), (0, 0, 0))
    rpy = _parse_vec(origin_elem.get("rpy"), (0, 0, 0))
    T[:3, :3] = Rotation.from_euler("xyz", rpy, degrees=False).as_matrix()
    T[:3, 3] = xyz
    return T


def _load_urdf_world_meshes(
    urdf_path: Path, q_map: Dict[str, float]
) -> Tuple[List[Tuple[str, trimesh.Trimesh]], List[Tuple[str, trimesh.Trimesh]]]:
    """Compute world-space visual and collision meshes for all links in a URDF."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    base_dir = urdf_path.parent

    links = {lk.get("name"): lk for lk in root.findall("link")}
    child_to_joint = {}
    children_map: Dict[str, List[str]] = {name: [] for name in links}
    for jnt in root.findall("joint"):
        p_name = jnt.find("parent").get("link")
        c_name = jnt.find("child").get("link")
        child_to_joint[c_name] = jnt
        children_map[p_name].append(c_name)

    root_links = [n for n in links if n not in child_to_joint]
    assert len(root_links) == 1
    link_tfs: Dict[str, np.ndarray] = {}

    def _fk(link_name: str, T_world: np.ndarray) -> None:
        link_tfs[link_name] = T_world
        for ch in children_map[link_name]:
            jnt = child_to_joint[ch]
            T_j = _urdf_tf(jnt.find("origin"))
            jtype = jnt.get("type", "fixed")
            jname = jnt.get("name", "")
            T_q = np.eye(4, dtype=np.float64)
            if jtype == "revolute":
                ang = q_map.get(jname, 0.0)
                axis = _parse_vec(jnt.find("axis").get("xyz") if jnt.find("axis") is not None else "0 0 1", (0, 0, 1))
                T_q[:3, :3] = Rotation.from_rotvec(ang * axis).as_matrix()
            elif jtype == "prismatic":
                disp = q_map.get(jname, 0.0)
                axis = _parse_vec(jnt.find("axis").get("xyz") if jnt.find("axis") is not None else "0 0 1", (0, 0, 1))
                T_q[:3, 3] = disp * axis
            _fk(ch, T_world @ T_j @ T_q)

    _fk(root_links[0], np.eye(4, dtype=np.float64))

    vis_meshes: List[Tuple[str, trimesh.Trimesh]] = []
    col_meshes: List[Tuple[str, trimesh.Trimesh]] = []

    for lname, lk in links.items():
        T_l = link_tfs[lname]
        for vis in lk.findall("visual"):
            T_g = T_l @ _urdf_tf(vis.find("origin"))
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is not None:
                m = trimesh.load(base_dir / mesh_el.get("filename"), force="mesh")
                m.apply_transform(T_g)
                vis_meshes.append((lname, m))

        for col in lk.findall("collision"):
            T_g = T_l @ _urdf_tf(col.find("origin"))
            geo = col.find("geometry")
            m = None
            if geo.find("box") is not None:
                sz = _parse_vec(geo.find("box").get("size"), (0.01, 0.01, 0.01))
                m = trimesh.creation.box(extents=sz)
            elif geo.find("cylinder") is not None:
                cyl = geo.find("cylinder")
                m = trimesh.creation.cylinder(
                    radius=float(cyl.get("radius")), height=float(cyl.get("length")), sections=12
                )
            elif geo.find("sphere") is not None:
                sph = geo.find("sphere")
                m = trimesh.creation.icosphere(radius=float(sph.get("radius")), subdivisions=1)
            if m is not None:
                m.apply_transform(T_g)
                col_meshes.append((lname, m))

    return vis_meshes, col_meshes


def _plot_meshes(
    ax,
    meshes: List[trimesh.Trimesh],
    facecolor,
    edgecolor="none",
    alpha: float = 0.85,
    lw: float = 0.2,
    downsample: int = 1,
) -> None:
    polys = []
    for m in meshes:
        faces = m.faces[::downsample] if downsample > 1 and len(m.faces) > 200 else m.faces
        polys.extend(m.vertices[faces])
    coll = Poly3DCollection(
        polys, facecolors=facecolor, edgecolors=edgecolor, alpha=alpha, linewidths=lw
    )
    ax.add_collection3d(coll)


def _set_equal_3d(ax, pts: np.ndarray, pad: float = 0.02) -> None:
    lo = pts.min(axis=0) - pad
    hi = pts.max(axis=0) + pad
    center = 0.5 * (lo + hi)
    half = 0.5 * np.max(hi - lo)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)


def audit_yam_urdf() -> None:
    q_map = {f"joint{i+1}": float(Q_ARM_HOME[i]) for i in range(6)}
    q_map["left_finger"] = float(GRIPPER_OPEN)
    q_map["right_finger"] = float(GRIPPER_OPEN)

    vis_list, col_list = _load_urdf_world_meshes(YAM_URDF, q_map)

    col_counts: Dict[str, int] = {}
    for lname, _ in col_list:
        col_counts[lname] = col_counts.get(lname, 0) + 1
    for required in (
        "arm",
        "link_2",
        "link_3",
        "link_4",
        "link_5",
        "link_6",
        "left_finger",
        "right_finger",
        "left_pad",
        "right_pad",
        "wrist_camera",
    ):
        assert col_counts.get(required, 0) > 0, f"Missing collision geometry on {required}"
    print(f"[PASS] YAM URDF collision audit: {len(vis_list)} visual meshes, {len(col_list)} collision primitives")
    print(f"       Finger/pad/cam collision counts: left_finger={col_counts['left_finger']}, "
          f"right_finger={col_counts['right_finger']}, left_pad={col_counts['left_pad']}, "
          f"right_pad={col_counts['right_pad']}, wrist_camera={col_counts['wrist_camera']}")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 5), dpi=160)

    vis_all = [m for _, m in vis_list]
    col_all = [m for _, m in col_list]
    all_pts = np.vstack([m.vertices for m in col_all])

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    _plot_meshes(ax1, vis_all, facecolor=(0.35, 0.37, 0.42), alpha=0.9, downsample=4)
    _set_equal_3d(ax1, all_pts, pad=0.03)
    ax1.view_init(elev=22, azim=42)
    ax1.set_title("YAM Pro Visual STLs")

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    _plot_meshes(ax2, col_all, facecolor=(0.20, 0.55, 0.88), edgecolor=(0.08, 0.25, 0.45), alpha=0.75, lw=0.25)
    _set_equal_3d(ax2, all_pts, pad=0.03)
    ax2.view_init(elev=22, azim=42)
    ax2.set_title(f"YAM Pro Collision Primitives ({len(col_all)} shapes)")

    # Zoomed wrist + gripper + D405 overlay
    wrist_links = {"link_6", "left_finger", "right_finger", "left_pad", "right_pad", "wrist_camera"}
    w_vis = [m for ln, m in vis_list if ln in wrist_links]
    w_col = [m for ln, m in col_list if ln in wrist_links]
    w_pts = np.vstack([m.vertices for m in w_col])

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    _plot_meshes(ax3, w_vis, facecolor=(0.55, 0.55, 0.58), alpha=0.25, downsample=3)
    _plot_meshes(ax3, w_col, facecolor=(0.18, 0.62, 0.95), edgecolor=(0.05, 0.20, 0.45), alpha=0.65, lw=0.3)
    _set_equal_3d(ax3, w_pts, pad=0.015)
    ax3.view_init(elev=18, azim=35)
    ax3.set_title("Wrist D405 + linear_4310 Overlay")

    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

    plt.tight_layout()
    out_png = DOCS_DIR / "collision_audit_yam.png"
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[PASS] Saved {out_png.relative_to(REPO_ROOT)}")


def _min_euclid_dist_to_mesh(mesh: trimesh.Trimesh, pts: np.ndarray) -> float:
    """Exact minimum Euclidean distance from pts (P, 3) to a convex mesh (negative if inside)."""
    normals = mesh.face_normals
    offsets = np.einsum("ij,ij->i", normals, mesh.vertices[mesh.faces[:, 0]])
    sd_planes = pts @ normals.T - offsets[None, :]
    if np.any(sd_planes.max(axis=1) < -1e-6):
        return float(sd_planes.max(axis=1).min())

    # Exact closest distance to triangles (each convex part has only 12-20 triangles).
    tris = mesh.vertices[mesh.faces]  # (F, 3, 3)
    a, b, c = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    ab = b - a
    ac = c - a
    n_len2 = np.sum(np.cross(ab, ac) ** 2, axis=1) + 1e-18
    # Project all points onto all triangle planes, clamp barycentric coords cleanly via edge sampling + vertices.
    # For flat boxes/prisms with small F, densely sampling face interiors + exact vertex/edge distance is exact to <0.005mm;
    # better yet, exact triangle closest-point in NumPy:
    p = pts[:, None, :]  # (P, 1, 3)
    a_ = a[None, :, :]
    ab_ = ab[None, :, :]
    ac_ = ac[None, :, :]
    ap = p - a_
    d1 = np.sum(ab_ * ap, axis=-1)
    d2 = np.sum(ac_ * ap, axis=-1)
    d3 = np.sum(ab_ * (p - b[None, :, :]), axis=-1)
    d4 = np.sum(ac_ * (p - b[None, :, :]), axis=-1)
    d5 = np.sum(ab_ * (p - c[None, :, :]), axis=-1)
    d6 = np.sum(ac_ * (p - c[None, :, :]), axis=-1)

    # Barycentric coordinates
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = 1.0 / (va + vb + vc + 1e-18)
    v = vb * denom
    w = vc * denom
    inside_tri = (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0)
    proj_face = a_ + v[..., None] * ab_ + w[..., None] * ac_

    # Edge / vertex clamp fallback when outside triangle interior
    def _seg(p0, e, e_len2, p_q):
        t = np.clip(np.sum((p_q - p0) * e, axis=-1) / (e_len2 + 1e-18), 0.0, 1.0)
        return p0 + t[..., None] * e

    e_ab = _seg(a_, ab_, np.sum(ab_ ** 2, axis=-1), p)
    e_ac = _seg(a_, ac_, np.sum(ac_ ** 2, axis=-1), p)
    bc_ = (c - b)[None, :, :]
    e_bc = _seg(b[None, :, :], bc_, np.sum(bc_ ** 2, axis=-1), p)

    d_face = np.where(inside_tri, np.linalg.norm(p - proj_face, axis=-1), 1e9)
    d_edges = np.minimum(
        np.linalg.norm(p - e_ab, axis=-1),
        np.minimum(np.linalg.norm(p - e_ac, axis=-1), np.linalg.norm(p - e_bc, axis=-1)),
    )
    return float(np.minimum(d_face, d_edges).min())


def _slice_polys_at_plane(meshes: List[trimesh.Trimesh], plane_origin, plane_normal):
    segs = []
    for m in meshes:
        sec = m.section(plane_origin=plane_origin, plane_normal=plane_normal)
        if sec is not None:
            for entity in sec.entities:
                pts = sec.vertices[entity.points]
                segs.append(pts)
    return segs


def audit_connectors() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    cnames = list(CONNECTOR_SPECS.keys())
    fig = plt.figure(figsize=(15, 8.5), dpi=160)

    for col_idx, cname in enumerate(cnames):
        spec = CONNECTOR_SPECS[cname]
        cdir = REPO_ROOT / "assets" / "connectors" / cname
        meta = json.loads((cdir / "meta.json").read_text())
        clear_mm = float(meta["clearance_mm"])

        plug_cols = [trimesh.load(p, force="mesh") for p in sorted((cdir / "plug_collision").glob("*.stl"))]
        sock_cols = [trimesh.load(p, force="mesh") for p in sorted((cdir / "socket_collision").glob("*.stl"))]

        # Place plug seated flush on socket floor (z = spec.socket_floor_z).
        plug_seated = [m.copy() for m in plug_cols]
        for m in plug_seated:
            m.apply_translation((0.0, 0.0, spec.socket_floor_z))

        # Verify zero penetration between seated plug_cols and socket_cols via ProximityQuery!
        # Lift plug by +0.5 mm above floor so floor contact isn't counted as wall overlap.
        plug_lifted = [m.copy() for m in plug_cols]
        for m in plug_lifted:
            m.apply_translation((0.0, 0.0, spec.socket_floor_z + 0.0005))

        # Sample points on plug nose & key surfaces and compute exact Euclidean distance to socket walls.
        pts_list = [trimesh.sample.sample_surface(m, 800)[0] for m in plug_lifted]
        pts_all = np.vstack(pts_list)
        min_wall_dist = float("inf")
        for sm in sock_cols:
            if sm.bounds[1, 2] <= spec.socket_floor_z + 1e-4:
                continue
            wall_gap = _min_euclid_dist_to_mesh(sm, pts_all)
            min_wall_dist = min(min_wall_dist, wall_gap)
        min_wall_mm = min_wall_dist * 1000.0
        assert min_wall_mm >= 0.85 * clear_mm, (
            f"{cname} lateral wall clearance violation: {min_wall_mm:.3f} mm vs expected {clear_mm:.3f} mm"
        )
        print(
            f"[PASS] {cname:5s}: target_clearance={clear_mm:.2f} mm, verified_min_wall_gap={min_wall_mm:.3f} mm, "
            f"plug_parts={len(plug_cols)}, sock_parts={len(sock_cols)}"
        )

        # Top row: 3D view with plug hovering 12 mm above socket entry
        plug_hover = [m.copy() for m in plug_cols]
        for m in plug_hover:
            m.apply_translation((0.0, 0.0, spec.socket_floor_z + spec.cavity_depth + 0.008))

        ax_top = fig.add_subplot(2, 3, col_idx + 1, projection="3d")
        _plot_meshes(ax_top, sock_cols, facecolor=(0.30, 0.65, 0.45), edgecolor=(0.05, 0.25, 0.15), alpha=0.55, lw=0.4)
        _plot_meshes(ax_top, plug_hover, facecolor=(0.25, 0.55, 0.90), edgecolor=(0.05, 0.15, 0.40), alpha=0.75, lw=0.4)
        pts_3d = np.vstack([m.vertices for m in sock_cols + plug_hover])
        _set_equal_3d(ax_top, pts_3d, pad=0.004)
        ax_top.view_init(elev=25, azim=38)
        ax_top.set_title(f"{cname.upper()} Collision Parts ({clear_mm:.2f} mm clear)")
        ax_top.set_xlabel("X (m)")
        ax_top.set_ylabel("Y (m)")

        # Bottom row: Exact X=0 (Y-Z) cross-section of seated plug inside socket cavity!
        ax_bot = fig.add_subplot(2, 3, 3 + col_idx + 1)
        sock_segs = _slice_polys_at_plane(sock_cols, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        plug_segs = _slice_polys_at_plane(plug_lifted, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])

        for pts in sock_segs:
            ax_bot.plot(pts[:, 1] * 1000.0, pts[:, 2] * 1000.0, color="#1f7a4c", lw=1.6, label="Socket collision")
        for pts in plug_segs:
            ax_bot.plot(pts[:, 1] * 1000.0, pts[:, 2] * 1000.0, color="#1f6feb", lw=1.6, linestyle="--", label="Plug collision")

        ax_bot.set_aspect("equal")
        ax_bot.grid(True, alpha=0.3)
        ax_bot.set_xlabel("Y (mm)")
        ax_bot.set_ylabel("Z (mm)")
        ax_bot.set_title(f"{cname.upper()} X=0 Cross-Section (gap={min_wall_mm:.2f} mm)")
        # De-duplicate legend entries
        handles, labels = ax_bot.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            ax_bot.legend(by_label.values(), by_label.keys(), fontsize=8, loc="upper right")

    plt.tight_layout()
    out_png = DOCS_DIR / "collision_audit_connectors.png"
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[PASS] Saved {out_png.relative_to(REPO_ROOT)}")


def main() -> None:
    audit_yam_urdf()
    audit_connectors()


if __name__ == "__main__":
    main()
