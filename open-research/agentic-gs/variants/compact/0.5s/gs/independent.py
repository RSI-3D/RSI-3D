"""Self-contained single-rate scene envelope, shared by the host and local viewer."""
import math
import struct
import zlib
from types import SimpleNamespace

# Magic, width, height, f_x, f_y, payload bytes, checksum of fields and payload.
PREFIX = struct.Struct('<4sHHffI')
CHECK = struct.Struct('<I')
SIZE = PREFIX.size + CHECK.size
MAGIC = b'AGS1'
MAX_BYTES = 8_000_000


def wrap(payload, camera):
    w,h = camera.width,camera.height
    prefix = PREFIX.pack(MAGIC,w,h,camera.pose[15],camera.pose[16],len(payload))
    crc = zlib.crc32(payload,zlib.crc32(prefix))
    return prefix + CHECK.pack(crc) + payload


def wrap_device(header,grid,points,camera):
    """Form one contiguous GPU packet before the host asks for delivery."""
    import torch
    from flashsfm.lib import call
    size=len(header)+grid.numel()+points.numel()
    pre=PREFIX.pack(MAGIC,camera.width,camera.height,camera.pose[15],camera.pose[16],size)
    start=torch.frombuffer(bytearray(pre+CHECK.pack(0)+header),dtype=torch.uint8).to(grid.device)
    data=torch.cat((start,grid.view(-1),points.view(-1)))
    scratch=torch.empty(256,device=data.device,dtype=torch.int64)
    call('scene_adler',data,len(data),scratch)
    return data


def unpack(data):
    if not SIZE < len(data) <= MAX_BYTES:
        raise ValueError('Unexpected scene file length')
    tag,w,h,fx,fy,size = PREFIX.unpack_from(data)
    if tag != MAGIC or size != len(data)-SIZE:
        raise ValueError('Unrecognized or incomplete single-rate scene')
    if min(w,h) < 1 or not (fx > 0 and fy > 0 and math.isfinite(fx+fy)):
        raise ValueError('Invalid pinhole intrinsics')
    expected, = CHECK.unpack_from(data,PREFIX.size)
    payload = data[SIZE:]
    check=zlib.adler32 if payload[:4] in (b'DGV2',b'DGS1',b'DGS2',b'QG07',b'QG08',b'QG09',b'QG10') else zlib.crc32
    if check(payload,check(data[:PREFIX.size])) != expected:
        raise ValueError('Scene checksum mismatch')
    return SimpleNamespace(width=w,height=h,fx=fx,fy=fy),payload


def prepare(data):
    import direct
    meta,payload = unpack(data)
    if payload[:4] in (b'QG05',b'QG06',b'QG07',b'QG08',b'QG09',b'QG10'):
        import quickfile
        return meta,quickfile.prepare(payload,meta)
    if payload[:4] in (b'DGS1',b'DGS2',b'DGV2'):
        import dense
        return meta,dense.prepare(payload,meta)
    return meta,direct.prepare(payload,meta)
