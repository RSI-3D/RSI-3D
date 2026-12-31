# LGS1 numeric update format

Each packet contains a header, optional directional weights and a body. All integers and floats are little endian. Float fields use IEEE 754 binary32. Packets contain only numerical model updates and can be decoded without sending code or scene assets. See the [packet helper](sender/lgs_packet.py) and [decoder](player/lgs.py).

## Recording and byte counts

The local `stream.lgs1` recording concatenates `uint32 length` and `length` packet bytes for each frame, with no global header or padding. Start at frame 0. A complete recording has 300 packets. Each packet counts in full toward the budget, including the header, flags, weights and dictionary. The four-byte recording prefix is reported separately in file size. For a 10-second clip the application bitrate in Mbps equals the sum of the packet lengths divided by 1,250,000.

## Header

Python struct format `<4s8I20f`, 116 bytes. Fields in order are magic `b"LGS1"`, t, slot_count, flags, A, D, V, F, C, lo[3], step[3], delta_unit, footprint_scale, color[12].

- t starts at 0, increases by one and is verified by the host. slot_count is fixed in 1–400000. Empty slots are invisible. Seed at least one absolute point at t=0. No residuals on t=0. Deltas target already initialized points.
- A+D+V ≤ slot_count, F ≤ slot_count, C ≤ 256. At most one write to any slot across A, D, V combined and one independent feature write per slot. Slot IDs are zero-based unsigned 24-bit little-endian integers. Dictionary indices are unsigned bytes. Duplicate or out-of-range updates invalidate a run.
- All header floats finite and within ±100000. Each step > 0. delta_unit in [0,10], footprint_scale in [0.1,6]. Positions use the quantizer of the packet that writes them. Choose the scale for rendering the current state. Color is a row-major 4×3 float matrix. The normalized RGB row vector is multiplied by I plus the first three rows, then the fourth row is added and the result clamped.
- Flags bit 0 compresses the entire body as a single zlib stream. Bit 1 adds 91 float32 weights immediately after the header and before that body. Bits 8–15 set a 5×5 box filter mix in units of 1/255. All other bits zero. No trailing bytes. Body after decompression ≤ 12 MiB, complete wire packet ≤ 12 MiB + 480 bytes.

## Body in wire order

| Section | Count | Bytes per entry | Fields |
|---|---:|---:|---|
| Dictionary | C | 7 | Signed int8 residuals dx, dy, dz, dr, dg, db, dlogit |
| Absolute | A | 20 | Slot ID and 17 unsigned bytes as below |
| Delta | D | 10 | Slot ID and 7 signed residuals |
| Vector index | V | 4 | Slot ID and a zero-based byte index into this packet's dictionary |
| Features | F | 7 | Slot ID and four signed int8 latent values |

Each absolute record after the ID carries xyz low bytes, xyz high bytes, three log-scale codes, quaternion wxyz, opacity logit, and three DC codes. The decoder computes xyz = lo + step × (low + 256 × high), log-scale = (code − 156)/12, unit quaternion from code − 128, logit = (code − 128)/8, color = 0.5 + 0.282094792 × (code − 128)/56. Supply a nonzero quaternion. Opacity logits below −5.55 cull the slot. Absolute writes preserve any previously received features.

Delta and dictionary records add delta_unit × dxyz, drgb/255 and dlogit/8. Updated logits are clipped to [−16,16]. Codebooks and MLP weights last only one frame. Features remain until replaced. The sender may simulate these operations to estimate quantization error.

The optional 7→8→3 ReLU network only adds directional RGB. Inputs are four features divided by 127 and the unit world-space camera-to-point direction. The first 64 weights form eight rows of seven coefficients and one bias. The next 24 form a 3×8 matrix and the last three are RGB bias. Every weight must be finite and within ±16. No weight update, recurrence or gradient is possible on the player.

## Resource bounds

The renderer performs one projection, stable depth sort and front-to-back composite for each pose. It uses 16×16 tiles, radius bounded at 72 pixels per axis, at most 2,097,152 tile references and at most 8192 per tile. Exceeding either reference budget fails the render. The receiver has one CUDA allocation of 96 MiB plus the shared display target and driver context.
