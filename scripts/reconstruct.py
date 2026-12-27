# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow", "pymeshlab==2025.7.post1"]
# ///
"""Surfaces from point clouds, to compare them by eye (sec. 4.2 of the thesis).

    uv run scripts/reconstruct.py OUT.png --view RX RY RZ "Label=cloud.xyz" ...

Screened Poisson of MeshLab with the parameters of the thesis: depth 8, 1.5 samples per node,
interpolation weight 4. The normals come from build/estimate_normals; their sign can fail where a sheet is thin, which
thickens the surface, so --signs can take it from a trusted source. The first cloud is the
reference: the distance of every surface to the surface of the first one is reported.
"""
import argparse
import pathlib
import subprocess
import tempfile

import numpy as np
import pymeshlab
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent


def surface(cloud, k, threads, signs):
    with tempfile.TemporaryDirectory() as folder:
        normals = pathlib.Path(folder) / "normals.xyz"
        subprocess.run([ROOT / "build/estimate_normals", cloud, str(k), normals], check=True)
        points, directions = np.loadtxt(cloud)[:, :3], np.loadtxt(normals)
    if signs is not None:
        directions[(directions * signs).sum(1) < 0] *= -1
    meshes = pymeshlab.MeshSet(verbose=False)
    meshes.add_mesh(pymeshlab.Mesh(vertex_matrix=points, v_normals_matrix=directions))
    meshes.generate_surface_reconstruction_screened_poisson(depth=8, samplespernode=1.5, pointweight=4, threads=threads)
    mesh = meshes.current_mesh()
    return mesh.vertex_matrix(), mesh.face_matrix()


def compare(reference, mesh):
    meshes = pymeshlab.MeshSet(verbose=False)
    meshes.add_mesh(pymeshlab.Mesh(*reference))
    meshes.add_mesh(pymeshlab.Mesh(*mesh))
    distance = meshes.get_hausdorff_distance(sampledmesh=1, targetmesh=0, samplenum=200000, maxdist=pymeshlab.PercentageValue(100))
    shape = meshes.get_topological_measures()
    return distance["mean"], shape["connected_components_number"], shape["boundary_edges"]


def rotation(degrees):
    x, y, z = np.radians(degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rx @ ry @ rz


def draw(mesh, turn, centre, half, size):
    """Depth buffer over points sampled densely on every triangle, seen along -z."""
    v = (mesh[0] - centre) @ turn.T
    f = mesh[1]
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    normals = np.zeros_like(v)
    for corner in range(3):
        np.add.at(normals, f[:, corner], face)
    xy = (v[:, :2] / half + 1) * size / 2
    longest = np.max([np.linalg.norm(xy[f[:, a]] - xy[f[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    depth, shade = np.full(size * size, -np.inf), np.zeros((size * size, 3))
    steps = 2 ** np.ceil(np.log2(np.maximum(longest * 1.5, 1))).astype(int)  # large triangles need more samples
    for n in np.unique(steps):
        t = f[steps == n]
        for i in range(n + 1):
            for j in range(n + 1 - i):
                w = np.array([i, j, n - i - j]) / n
                p = np.floor(sum(w[c] * xy[t[:, c]] for c in range(3))).astype(int)
                z = sum(w[c] * v[t[:, c], 2] for c in range(3))
                inside = ((p >= 0) & (p < size)).all(1)
                at = (size - 1 - p[inside, 1]) * size + p[inside, 0]
                order = np.argsort(z[inside])
                at, z, who = at[order], z[inside][order], t[inside][order]
                last = len(at) - 1 - np.unique(at[::-1], return_index=True)[1]  # the closest one of each pixel
                last = last[z[last] > depth[at[last]]]
                depth[at[last]] = z[last]
                shade[at[last]] = sum(w[c] * normals[who[last, c]] for c in range(3))
    shade /= np.maximum(np.linalg.norm(shade, axis=1, keepdims=True), 1e-30)
    light = np.array([-0.35, 0.45, 0.82])
    grey = 40 + 200 * np.clip(shade @ (light / np.linalg.norm(light)), 0, 1)
    image = np.where(np.isfinite(depth), grey, 255).reshape(size, size)
    return Image.fromarray(image.astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("clouds", nargs="+", help='"Label=cloud.xyz", the reference first')
    parser.add_argument("--view", nargs=3, type=float, default=(0, 0, 0), help="rotation in degrees around x, y, z")
    parser.add_argument("--normals", type=int, default=32)
    parser.add_argument("--signs", help="normals, one per point in the same order, that say which side is outside")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--size", type=int, default=480)
    parser.add_argument("--zoom", nargs=4, type=float, metavar=("X", "Y", "Z", "HALF"), help="centre and half width of the detail")
    args = parser.parse_args()
    labels, paths = zip(*(c.split("=", 1) for c in args.clouds))
    signs = np.loadtxt(args.signs) if args.signs else None
    meshes = [surface(p, args.normals, args.threads, signs) for p in paths]
    low, high = meshes[0][0].min(0), meshes[0][0].max(0)
    centre, half = (low + high) / 2, None
    turn = rotation(args.view)
    half = 1.05 * np.abs((meshes[0][0] - centre) @ turn.T)[:, :2].max()
    if args.zoom:
        centre, half = np.array(args.zoom[:3]), args.zoom[3]
    sheet = Image.new("L", (args.size * len(meshes), args.size + 30), 255)
    font = ImageFont.load_default(18)
    for i, (label, mesh) in enumerate(zip(labels, meshes)):
        mean, parts, open_edges = compare(meshes[0], mesh)
        print(f"{label}: distance to the reference surface {mean * 100 / np.linalg.norm(high - low):.4f} (diagonal 100), {parts} component(s), {open_edges} open edges, {len(mesh[1])} faces", flush=True)
        sheet.paste(draw(mesh, turn, centre, half, args.size), (i * args.size, 0))
        ImageDraw.Draw(sheet).text((i * args.size + 12, args.size + 4), label, fill=0, font=font)
    sheet.save(args.out, optimize=True)


if __name__ == "__main__":
    main()
