"""Turn every solid in the visual meshes outward (description/meshes/<link>__<colour>.stl).

    python cad/orient_meshes.py [--check]

Renderers draw only the front side of a triangle (counter-clockwise seen from outside). A solid whose triangles are
wound the other way shows its inside: the far walls are drawn and the near ones are not, so the part looks hollow and
see-through. The STL files are triangle soups, so the solids are found again by welding identical vertices into
connected pieces; a closed piece with a negative signed volume is inside-out and its triangles are flipped.
cad/export_arm.py does the same per solid when it writes the meshes; this script repairs meshes written before that.
--check only reports.
"""
import glob, os, struct, sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MESH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "description", "meshes")


def read_stl(path):
    d = open(path, "rb").read()
    n = struct.unpack("<I", d[80:84])[0]
    rec = np.frombuffer(d[84:84 + 50 * n], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return d[:80], rec["v"].astype(np.float64)


def write_stl(path, header, P):
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(P), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, P
    with open(path, "wb") as f:
        f.write(header); f.write(struct.pack("<I", len(P))); f.write(rec.tobytes())


def pieces(P, tol=1e-6):
    """Connected piece index of every triangle (vertices closer than tol are the same vertex)."""
    key = np.round(P.reshape(-1, 3) / tol).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    nt = len(P)
    rows = np.repeat(np.arange(nt), 3)                         # triangle -> vertex incidence, then tri-tri via verts
    inc = coo_matrix((np.ones(3 * nt), (rows, vid.ravel())), shape=(nt, vid.max() + 1)).tocsr()
    adj = inc @ inc.T
    return connected_components(adj, directed=False)[1]


def signed_volume(P):
    return np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum() / 6.0


def main():
    check = "--check" in sys.argv
    for path in sorted(glob.glob(os.path.join(MESH_DIR, "*.stl"))):
        if path.endswith("__collision.stl"):
            continue                                           # convex hulls: already oriented outward
        header, P = read_stl(path)
        lab = pieces(P)
        flipped, total = 0, lab.max() + 1
        for k in range(total):
            sel = lab == k
            if signed_volume(P[sel]) < 0:
                P[sel] = P[sel][:, [0, 2, 1]]
                flipped += 1
        print(f"{os.path.basename(path):36s} {total:4d} pieces, {flipped:4d} inside-out"
              f"{'' if check else ' -> flipped'}; volume now {signed_volume(P) * 1e6:9.1f} cm3")
        if not check:
            write_stl(path, header, P.astype(np.float32))


if __name__ == "__main__":
    main()
