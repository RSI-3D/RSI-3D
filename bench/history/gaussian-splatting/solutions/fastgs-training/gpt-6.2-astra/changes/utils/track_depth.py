"""Piecewise planar depth priors from sparse training-view COLMAP tracks."""
from pathlib import Path
import math
import struct

import numpy as np

from scene.colmap_loader import read_extrinsics_binary


class TrackDepth:
    def __init__(self, path, cameras):
        self.anchors = {}
        self.meshes = {}
        sparse = Path(path) / "sparse" / "0"
        if not (sparse / "points3D.bin").is_file() or not (sparse / "images.bin").is_file():
            return
        data = (sparse / "points3D.bin").read_bytes()
        count = struct.unpack_from("<Q", data)[0]
        record = struct.Struct("<QdddBBBdQ")
        ids = np.empty(count, np.int64)
        xyz = np.empty((count,3), np.float32)
        cursor = 8
        for i in range(count):
            entry = record.unpack_from(data, cursor)
            ids[i] = entry[0]
            xyz[i] = entry[1:4]
            cursor += record.size + 8*entry[-1]
        order = np.argsort(ids)
        ids, xyz = ids[order], xyz[order]
        if not len(ids):
            return
        if all(getattr(c,"tracked_ids",None) is not None for c in cameras):
            observations=[(c,c.tracked_ids) for c in cameras]
        else:
            by_name={c.image_name:c for c in cameras}
            observations=[(by_name.get(Path(im.name).stem),im.point3D_ids[im.point3D_ids>=0])
                          for im in read_extrinsics_binary(sparse/"images.bin").values()]
        for cam,observed in observations:
            if cam is None: continue
            positions = np.searchsorted(ids, observed).clip(0,len(ids)-1)
            points = xyz[positions[ids[positions] == observed]]
            view = points @ cam.R + cam.T
            view = view[view[:,2] > 0.2]
            depth = view[:,2]
            focal = np.array([cam.image_width / (2*math.tan(cam.FoVx/2)),
                              cam.image_height / (2*math.tan(cam.FoVy/2))])
            size = np.array([cam.image_width, cam.image_height])
            uv = view[:,:2] / depth[:,None] * focal + (size-1)*0.5
            keep = ((uv >= -1) & (uv < size+1)).all(axis=1)
            if keep.sum() >= 8:
                self.anchors[cam.uid] = (uv[keep], 1.0/depth[keep])

    def interpolate(self, view, u, v):
        from scipy.spatial import cKDTree
        if view.uid not in self.anchors:
            return None
        uv, invz = self.anchors[view.uid]
        if view.uid not in self.meshes:
            self.meshes[view.uid] = cKDTree(uv)
        query = np.column_stack((u,v))
        distance, idx = self.meshes[view.uid].query(query, k=min(10,len(uv)))
        delta = (uv[idx] - query[:,None]).astype(np.float32)
        z = invz[idx].astype(np.float32)
        seed = np.median(z[:,:3], axis=1, keepdims=True)
        # Nearby tracks across occlusion boundaries should support separate planes.
        weight = 1. / (12. + distance.astype(np.float32)**2)
        weight /= (1. + ((z-seed)/(.13*seed))**2)**2
        weight /= np.maximum(weight.sum(1,keepdims=True),1.e-12)
        center = np.einsum("nk,nkj->nj", weight, delta)
        mean_z = (weight*z).sum(1)
        xy = delta-center[:,None,:]
        x, y = xy[:,:,0], xy[:,:,1]
        wx, wy = weight*x, weight*y
        xx, yy, xy2 = (wx*x).sum(1)+.5, (wy*y).sum(1)+.5, (wx*y).sum(1)
        dz = z-mean_z[:,None]
        xz, yz = (wx*dz).sum(1), (wy*dz).sum(1)
        det = np.maximum(xx*yy-xy2*xy2,1.e-4)
        slope = np.column_stack(((yy*xz-xy2*yz)/det, (xx*yz-xy2*xz)/det))
        inverse = mean_z-(slope*center).sum(1)
        err = dz-np.einsum("nki,ni->nk",xy,slope)
        scatter = (weight*err**2).sum(1)
        valid = ((distance[:,0] < .065*min(view.image_width, view.image_height))
                 & (scatter < (.09*mean_z)**2)
                 & ((np.abs(z[:,:4]-seed) < .2*mean_z[:,None]).sum(1) >= 3)
                 & (inverse > .7*mean_z) & (inverse < 1.4*mean_z))
        slope[~valid] = 0
        return (np.where(valid, 1./np.maximum(inverse,1.e-7), 0.).astype(np.float32), slope)
