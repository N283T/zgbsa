//! zgbsa — clean-room MIT OBC2 Generalized Born + SASA implicit solvent
//! and MM/GBSA binding energy library with self-contained Apple Metal GPU acceleration.

pub const obc2 = @import("obc2.zig");
pub const params = @import("params.zig");
pub const metal = @import("metal.zig");

test {
    _ = obc2;
    _ = params;
    _ = metal;
}
