//! AMBER ff14SB standard protein atom charges, mbondi2 radii/screen factors,
//! and unified structure loader supporting `.pqr`, `.pdb`, `.cif`/`.mmcif`,
//! and `.bcif` (optionally compressed with `.gz`, `.zst`, `.lz4`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");

pub const Error = error{
    UnsupportedFormat,
    NoAtomsFound,
    InvalidPqrRecord,
    InvalidRadius,
} || Allocator.Error || commons.io.compress.Error || commons.io.pdb.Error || commons.io.cif_parser.Error || commons.io.bcif.column.Error;

pub const AtomParam = struct {
    name: []const u8,
    charge: f64,
    parent: []const u8 = "", // non-empty for hydrogens (used when folding missing H charges)
};

pub const ResidueDef = struct {
    name: []const u8,
    formal_charge: f64,
    atoms: []const AtomParam,
};

pub const Mbondi2 = struct {
    radius: f64,
    scale: f64,
};

pub const System = struct {
    allocator: Allocator,
    x: []f64,
    y: []f64,
    z: []f64,
    charges: []f64,
    radii: []f64,
    scales: []f64,
    n_atoms: usize,
    net_charge: f64,
    folded_h_residues: usize,
    unknown_atoms: usize,
    is_pqr: bool,

    pub fn deinit(self: *System) void {
        self.allocator.free(self.x);
        self.allocator.free(self.y);
        self.allocator.free(self.z);
        self.allocator.free(self.charges);
        self.allocator.free(self.radii);
        self.allocator.free(self.scales);
        self.* = undefined;
    }
};

pub const LoadOptions = struct {
    chain: ?[]const u8 = null,
    include_hetatm: bool = false,
    max_bytes: usize = 256 * 1024 * 1024,
    prefer_auth: bool = true,
};

// Standard AMBER ff14SB partial charges (Cornell et al. 1995; Maier et al. 2015),
// cross-checked against MIT-licensed OpenMM amber14/protein.ff14SB.xml.
const ala_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = 0.0337 },
    .{ .name = "HA", .charge = 0.0823, .parent = "CA" },
    .{ .name = "CB", .charge = -0.1825 },
    .{ .name = "HB1", .charge = 0.0603, .parent = "CB" },
    .{ .name = "HB2", .charge = 0.0603, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0603, .parent = "CB" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const arg_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.3479 },
    .{ .name = "H", .charge = 0.2747, .parent = "N" },
    .{ .name = "CA", .charge = -0.2637 },
    .{ .name = "HA", .charge = 0.1560, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0007 },
    .{ .name = "HB2", .charge = 0.0327, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0327, .parent = "CB" },
    .{ .name = "CG", .charge = 0.0390 },
    .{ .name = "HG2", .charge = 0.0285, .parent = "CG" },
    .{ .name = "HG3", .charge = 0.0285, .parent = "CG" },
    .{ .name = "CD", .charge = 0.0486 },
    .{ .name = "HD2", .charge = 0.0687, .parent = "CD" },
    .{ .name = "HD3", .charge = 0.0687, .parent = "CD" },
    .{ .name = "NE", .charge = -0.5295 },
    .{ .name = "HE", .charge = 0.3456, .parent = "NE" },
    .{ .name = "CZ", .charge = 0.8076 },
    .{ .name = "NH1", .charge = -0.8627 },
    .{ .name = "HH11", .charge = 0.4478, .parent = "NH1" },
    .{ .name = "HH12", .charge = 0.4478, .parent = "NH1" },
    .{ .name = "NH2", .charge = -0.8627 },
    .{ .name = "HH21", .charge = 0.4478, .parent = "NH2" },
    .{ .name = "HH22", .charge = 0.4478, .parent = "NH2" },
    .{ .name = "C", .charge = 0.7341 },
    .{ .name = "O", .charge = -0.5894 },
};
const ash_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = 0.0341 },
    .{ .name = "HA", .charge = 0.0864, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0316 },
    .{ .name = "HB2", .charge = 0.0488, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0488, .parent = "CB" },
    .{ .name = "CG", .charge = 0.6462 },
    .{ .name = "OD1", .charge = -0.5554 },
    .{ .name = "OD2", .charge = -0.6376 },
    .{ .name = "HD2", .charge = 0.4747, .parent = "OD2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const asn_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = 0.0143 },
    .{ .name = "HA", .charge = 0.1048, .parent = "CA" },
    .{ .name = "CB", .charge = -0.2041 },
    .{ .name = "HB2", .charge = 0.0797, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0797, .parent = "CB" },
    .{ .name = "CG", .charge = 0.7130 },
    .{ .name = "OD1", .charge = -0.5931 },
    .{ .name = "ND2", .charge = -0.9191 },
    .{ .name = "HD21", .charge = 0.4196, .parent = "ND2" },
    .{ .name = "HD22", .charge = 0.4196, .parent = "ND2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const asp_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.5163 },
    .{ .name = "H", .charge = 0.2936, .parent = "N" },
    .{ .name = "CA", .charge = 0.0381 },
    .{ .name = "HA", .charge = 0.0880, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0303 },
    .{ .name = "HB2", .charge = -0.0122, .parent = "CB" },
    .{ .name = "HB3", .charge = -0.0122, .parent = "CB" },
    .{ .name = "CG", .charge = 0.7994 },
    .{ .name = "OD1", .charge = -0.8014 },
    .{ .name = "OD2", .charge = -0.8014 },
    .{ .name = "C", .charge = 0.5366 },
    .{ .name = "O", .charge = -0.5819 },
};
const cys_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = 0.0213 },
    .{ .name = "HA", .charge = 0.1124, .parent = "CA" },
    .{ .name = "CB", .charge = -0.1231 },
    .{ .name = "HB2", .charge = 0.1112, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.1112, .parent = "CB" },
    .{ .name = "SG", .charge = -0.3119 },
    .{ .name = "HG", .charge = 0.1933, .parent = "SG" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const cyx_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = 0.0429 },
    .{ .name = "HA", .charge = 0.0766, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0790 },
    .{ .name = "HB2", .charge = 0.0910, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0910, .parent = "CB" },
    .{ .name = "SG", .charge = -0.1081 },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const glh_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = 0.0145 },
    .{ .name = "HA", .charge = 0.0779, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0071 },
    .{ .name = "HB2", .charge = 0.0256, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0256, .parent = "CB" },
    .{ .name = "CG", .charge = -0.0174 },
    .{ .name = "HG2", .charge = 0.0430, .parent = "CG" },
    .{ .name = "HG3", .charge = 0.0430, .parent = "CG" },
    .{ .name = "CD", .charge = 0.6801 },
    .{ .name = "OE1", .charge = -0.5838 },
    .{ .name = "OE2", .charge = -0.6511 },
    .{ .name = "HE2", .charge = 0.4641, .parent = "OE2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const gln_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0031 },
    .{ .name = "HA", .charge = 0.0850, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0036 },
    .{ .name = "HB2", .charge = 0.0171, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0171, .parent = "CB" },
    .{ .name = "CG", .charge = -0.0645 },
    .{ .name = "HG2", .charge = 0.0352, .parent = "CG" },
    .{ .name = "HG3", .charge = 0.0352, .parent = "CG" },
    .{ .name = "CD", .charge = 0.6951 },
    .{ .name = "OE1", .charge = -0.6086 },
    .{ .name = "NE2", .charge = -0.9407 },
    .{ .name = "HE21", .charge = 0.4251, .parent = "NE2" },
    .{ .name = "HE22", .charge = 0.4251, .parent = "NE2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const glu_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.5163 },
    .{ .name = "H", .charge = 0.2936, .parent = "N" },
    .{ .name = "CA", .charge = 0.0397 },
    .{ .name = "HA", .charge = 0.1105, .parent = "CA" },
    .{ .name = "CB", .charge = 0.0560 },
    .{ .name = "HB2", .charge = -0.0173, .parent = "CB" },
    .{ .name = "HB3", .charge = -0.0173, .parent = "CB" },
    .{ .name = "CG", .charge = 0.0136 },
    .{ .name = "HG2", .charge = -0.0425, .parent = "CG" },
    .{ .name = "HG3", .charge = -0.0425, .parent = "CG" },
    .{ .name = "CD", .charge = 0.8054 },
    .{ .name = "OE1", .charge = -0.8188 },
    .{ .name = "OE2", .charge = -0.8188 },
    .{ .name = "C", .charge = 0.5366 },
    .{ .name = "O", .charge = -0.5819 },
};
const gly_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0252 },
    .{ .name = "HA2", .charge = 0.0698, .parent = "CA" },
    .{ .name = "HA3", .charge = 0.0698, .parent = "CA" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const hid_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = 0.0188 },
    .{ .name = "HA", .charge = 0.0881, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0462 },
    .{ .name = "HB2", .charge = 0.0402, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0402, .parent = "CB" },
    .{ .name = "CG", .charge = -0.0266 },
    .{ .name = "ND1", .charge = -0.3811 },
    .{ .name = "HD1", .charge = 0.3649, .parent = "ND1" },
    .{ .name = "CE1", .charge = 0.2057 },
    .{ .name = "HE1", .charge = 0.1392, .parent = "CE1" },
    .{ .name = "NE2", .charge = -0.5727 },
    .{ .name = "CD2", .charge = 0.1292 },
    .{ .name = "HD2", .charge = 0.1147, .parent = "CD2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const hie_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0581 },
    .{ .name = "HA", .charge = 0.1360, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0074 },
    .{ .name = "HB2", .charge = 0.0367, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0367, .parent = "CB" },
    .{ .name = "CG", .charge = 0.1868 },
    .{ .name = "ND1", .charge = -0.5432 },
    .{ .name = "CE1", .charge = 0.1635 },
    .{ .name = "HE1", .charge = 0.1435, .parent = "CE1" },
    .{ .name = "NE2", .charge = -0.2795 },
    .{ .name = "HE2", .charge = 0.3339, .parent = "NE2" },
    .{ .name = "CD2", .charge = -0.2207 },
    .{ .name = "HD2", .charge = 0.1862, .parent = "CD2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const hip_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.3479 },
    .{ .name = "H", .charge = 0.2747, .parent = "N" },
    .{ .name = "CA", .charge = -0.1354 },
    .{ .name = "HA", .charge = 0.1212, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0414 },
    .{ .name = "HB2", .charge = 0.0810, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0810, .parent = "CB" },
    .{ .name = "CG", .charge = -0.0012 },
    .{ .name = "ND1", .charge = -0.1513 },
    .{ .name = "HD1", .charge = 0.3866, .parent = "ND1" },
    .{ .name = "CE1", .charge = -0.0170 },
    .{ .name = "HE1", .charge = 0.2681, .parent = "CE1" },
    .{ .name = "NE2", .charge = -0.1718 },
    .{ .name = "HE2", .charge = 0.3911, .parent = "NE2" },
    .{ .name = "CD2", .charge = -0.1141 },
    .{ .name = "HD2", .charge = 0.2317, .parent = "CD2" },
    .{ .name = "C", .charge = 0.7341 },
    .{ .name = "O", .charge = -0.5894 },
};
const ile_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0597 },
    .{ .name = "HA", .charge = 0.0869, .parent = "CA" },
    .{ .name = "CB", .charge = 0.1303 },
    .{ .name = "HB", .charge = 0.0187, .parent = "CB" },
    .{ .name = "CG2", .charge = -0.3204 },
    .{ .name = "HG21", .charge = 0.0882, .parent = "CG2" },
    .{ .name = "HG22", .charge = 0.0882, .parent = "CG2" },
    .{ .name = "HG23", .charge = 0.0882, .parent = "CG2" },
    .{ .name = "CG1", .charge = -0.0430 },
    .{ .name = "HG12", .charge = 0.0236, .parent = "CG1" },
    .{ .name = "HG13", .charge = 0.0236, .parent = "CG1" },
    .{ .name = "CD1", .charge = -0.0660 },
    .{ .name = "HD11", .charge = 0.0186, .parent = "CD1" },
    .{ .name = "HD12", .charge = 0.0186, .parent = "CD1" },
    .{ .name = "HD13", .charge = 0.0186, .parent = "CD1" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const leu_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0518 },
    .{ .name = "HA", .charge = 0.0922, .parent = "CA" },
    .{ .name = "CB", .charge = -0.1102 },
    .{ .name = "HB2", .charge = 0.0457, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0457, .parent = "CB" },
    .{ .name = "CG", .charge = 0.3531 },
    .{ .name = "HG", .charge = -0.0361, .parent = "CG" },
    .{ .name = "CD1", .charge = -0.4121 },
    .{ .name = "HD11", .charge = 0.1000, .parent = "CD1" },
    .{ .name = "HD12", .charge = 0.1000, .parent = "CD1" },
    .{ .name = "HD13", .charge = 0.1000, .parent = "CD1" },
    .{ .name = "CD2", .charge = -0.4121 },
    .{ .name = "HD21", .charge = 0.1000, .parent = "CD2" },
    .{ .name = "HD22", .charge = 0.1000, .parent = "CD2" },
    .{ .name = "HD23", .charge = 0.1000, .parent = "CD2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const lys_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.3479 },
    .{ .name = "H", .charge = 0.2747, .parent = "N" },
    .{ .name = "CA", .charge = -0.2400 },
    .{ .name = "HA", .charge = 0.1426, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0094 },
    .{ .name = "HB2", .charge = 0.0362, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0362, .parent = "CB" },
    .{ .name = "CG", .charge = 0.0187 },
    .{ .name = "HG2", .charge = 0.0103, .parent = "CG" },
    .{ .name = "HG3", .charge = 0.0103, .parent = "CG" },
    .{ .name = "CD", .charge = -0.0479 },
    .{ .name = "HD2", .charge = 0.0621, .parent = "CD" },
    .{ .name = "HD3", .charge = 0.0621, .parent = "CD" },
    .{ .name = "CE", .charge = -0.0143 },
    .{ .name = "HE2", .charge = 0.1135, .parent = "CE" },
    .{ .name = "HE3", .charge = 0.1135, .parent = "CE" },
    .{ .name = "NZ", .charge = -0.3854 },
    .{ .name = "HZ1", .charge = 0.3400, .parent = "NZ" },
    .{ .name = "HZ2", .charge = 0.3400, .parent = "NZ" },
    .{ .name = "HZ3", .charge = 0.3400, .parent = "NZ" },
    .{ .name = "C", .charge = 0.7341 },
    .{ .name = "O", .charge = -0.5894 },
};
const met_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0237 },
    .{ .name = "HA", .charge = 0.0880, .parent = "CA" },
    .{ .name = "CB", .charge = 0.0342 },
    .{ .name = "HB2", .charge = 0.0241, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0241, .parent = "CB" },
    .{ .name = "CG", .charge = 0.0018 },
    .{ .name = "HG2", .charge = 0.0440, .parent = "CG" },
    .{ .name = "HG3", .charge = 0.0440, .parent = "CG" },
    .{ .name = "SD", .charge = -0.2737 },
    .{ .name = "CE", .charge = -0.0536 },
    .{ .name = "HE1", .charge = 0.0684, .parent = "CE" },
    .{ .name = "HE2", .charge = 0.0684, .parent = "CE" },
    .{ .name = "HE3", .charge = 0.0684, .parent = "CE" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const phe_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0024 },
    .{ .name = "HA", .charge = 0.0978, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0343 },
    .{ .name = "HB2", .charge = 0.0295, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0295, .parent = "CB" },
    .{ .name = "CG", .charge = 0.0118 },
    .{ .name = "CD1", .charge = -0.1256 },
    .{ .name = "HD1", .charge = 0.1330, .parent = "CD1" },
    .{ .name = "CE1", .charge = -0.1704 },
    .{ .name = "HE1", .charge = 0.1430, .parent = "CE1" },
    .{ .name = "CZ", .charge = -0.1072 },
    .{ .name = "HZ", .charge = 0.1297, .parent = "CZ" },
    .{ .name = "CE2", .charge = -0.1704 },
    .{ .name = "HE2", .charge = 0.1430, .parent = "CE2" },
    .{ .name = "CD2", .charge = -0.1256 },
    .{ .name = "HD2", .charge = 0.1330, .parent = "CD2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const pro_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.2548 },
    .{ .name = "CD", .charge = 0.0192 },
    .{ .name = "HD2", .charge = 0.0391, .parent = "CD" },
    .{ .name = "HD3", .charge = 0.0391, .parent = "CD" },
    .{ .name = "CG", .charge = 0.0189 },
    .{ .name = "HG2", .charge = 0.0213, .parent = "CG" },
    .{ .name = "HG3", .charge = 0.0213, .parent = "CG" },
    .{ .name = "CB", .charge = -0.0070 },
    .{ .name = "HB2", .charge = 0.0253, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0253, .parent = "CB" },
    .{ .name = "CA", .charge = -0.0266 },
    .{ .name = "HA", .charge = 0.0641, .parent = "CA" },
    .{ .name = "C", .charge = 0.5896 },
    .{ .name = "O", .charge = -0.5748 },
};
const ser_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0249 },
    .{ .name = "HA", .charge = 0.0843, .parent = "CA" },
    .{ .name = "CB", .charge = 0.2117 },
    .{ .name = "HB2", .charge = 0.0352, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0352, .parent = "CB" },
    .{ .name = "OG", .charge = -0.6546 },
    .{ .name = "HG", .charge = 0.4275, .parent = "OG" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const thr_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0389 },
    .{ .name = "HA", .charge = 0.1007, .parent = "CA" },
    .{ .name = "CB", .charge = 0.3654 },
    .{ .name = "HB", .charge = 0.0043, .parent = "CB" },
    .{ .name = "CG2", .charge = -0.2438 },
    .{ .name = "HG21", .charge = 0.0642, .parent = "CG2" },
    .{ .name = "HG22", .charge = 0.0642, .parent = "CG2" },
    .{ .name = "HG23", .charge = 0.0642, .parent = "CG2" },
    .{ .name = "OG1", .charge = -0.6761 },
    .{ .name = "HG1", .charge = 0.4102, .parent = "OG1" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const trp_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0275 },
    .{ .name = "HA", .charge = 0.1123, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0050 },
    .{ .name = "HB2", .charge = 0.0339, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0339, .parent = "CB" },
    .{ .name = "CG", .charge = -0.1415 },
    .{ .name = "CD1", .charge = -0.1638 },
    .{ .name = "HD1", .charge = 0.2062, .parent = "CD1" },
    .{ .name = "NE1", .charge = -0.3418 },
    .{ .name = "HE1", .charge = 0.3412, .parent = "NE1" },
    .{ .name = "CE2", .charge = 0.1380 },
    .{ .name = "CZ2", .charge = -0.2601 },
    .{ .name = "HZ2", .charge = 0.1572, .parent = "CZ2" },
    .{ .name = "CH2", .charge = -0.1134 },
    .{ .name = "HH2", .charge = 0.1417, .parent = "CH2" },
    .{ .name = "CZ3", .charge = -0.1972 },
    .{ .name = "HZ3", .charge = 0.1447, .parent = "CZ3" },
    .{ .name = "CE3", .charge = -0.2387 },
    .{ .name = "HE3", .charge = 0.1700, .parent = "CE3" },
    .{ .name = "CD2", .charge = 0.1243 },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const tyr_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0014 },
    .{ .name = "HA", .charge = 0.0876, .parent = "CA" },
    .{ .name = "CB", .charge = -0.0152 },
    .{ .name = "HB2", .charge = 0.0295, .parent = "CB" },
    .{ .name = "HB3", .charge = 0.0295, .parent = "CB" },
    .{ .name = "CG", .charge = -0.0011 },
    .{ .name = "CD1", .charge = -0.1906 },
    .{ .name = "HD1", .charge = 0.1699, .parent = "CD1" },
    .{ .name = "CE1", .charge = -0.2341 },
    .{ .name = "HE1", .charge = 0.1656, .parent = "CE1" },
    .{ .name = "CZ", .charge = 0.3226 },
    .{ .name = "OH", .charge = -0.5579 },
    .{ .name = "HH", .charge = 0.3992, .parent = "OH" },
    .{ .name = "CE2", .charge = -0.2341 },
    .{ .name = "HE2", .charge = 0.1656, .parent = "CE2" },
    .{ .name = "CD2", .charge = -0.1906 },
    .{ .name = "HD2", .charge = 0.1699, .parent = "CD2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};
const val_atoms = [_]AtomParam{
    .{ .name = "N", .charge = -0.4157 },
    .{ .name = "H", .charge = 0.2719, .parent = "N" },
    .{ .name = "CA", .charge = -0.0875 },
    .{ .name = "HA", .charge = 0.0969, .parent = "CA" },
    .{ .name = "CB", .charge = 0.2985 },
    .{ .name = "HB", .charge = -0.0297, .parent = "CB" },
    .{ .name = "CG1", .charge = -0.3192 },
    .{ .name = "HG11", .charge = 0.0791, .parent = "CG1" },
    .{ .name = "HG12", .charge = 0.0791, .parent = "CG1" },
    .{ .name = "HG13", .charge = 0.0791, .parent = "CG1" },
    .{ .name = "CG2", .charge = -0.3192 },
    .{ .name = "HG21", .charge = 0.0791, .parent = "CG2" },
    .{ .name = "HG22", .charge = 0.0791, .parent = "CG2" },
    .{ .name = "HG23", .charge = 0.0791, .parent = "CG2" },
    .{ .name = "C", .charge = 0.5973 },
    .{ .name = "O", .charge = -0.5679 },
};

pub const residue_table = [_]ResidueDef{
    .{ .name = "ALA", .formal_charge = 0.0, .atoms = &ala_atoms },
    .{ .name = "ARG", .formal_charge = 1.0, .atoms = &arg_atoms },
    .{ .name = "ASH", .formal_charge = 0.0, .atoms = &ash_atoms },
    .{ .name = "ASN", .formal_charge = 0.0, .atoms = &asn_atoms },
    .{ .name = "ASP", .formal_charge = -1.0, .atoms = &asp_atoms },
    .{ .name = "CYS", .formal_charge = 0.0, .atoms = &cys_atoms },
    .{ .name = "CYX", .formal_charge = 0.0, .atoms = &cyx_atoms },
    .{ .name = "GLH", .formal_charge = 0.0, .atoms = &glh_atoms },
    .{ .name = "GLN", .formal_charge = 0.0, .atoms = &gln_atoms },
    .{ .name = "GLU", .formal_charge = -1.0, .atoms = &glu_atoms },
    .{ .name = "GLY", .formal_charge = 0.0, .atoms = &gly_atoms },
    .{ .name = "HID", .formal_charge = 0.0, .atoms = &hid_atoms },
    .{ .name = "HIE", .formal_charge = 0.0, .atoms = &hie_atoms },
    .{ .name = "HIP", .formal_charge = 1.0, .atoms = &hip_atoms },
    .{ .name = "ILE", .formal_charge = 0.0, .atoms = &ile_atoms },
    .{ .name = "LEU", .formal_charge = 0.0, .atoms = &leu_atoms },
    .{ .name = "LYS", .formal_charge = 1.0, .atoms = &lys_atoms },
    .{ .name = "MET", .formal_charge = 0.0, .atoms = &met_atoms },
    .{ .name = "PHE", .formal_charge = 0.0, .atoms = &phe_atoms },
    .{ .name = "PRO", .formal_charge = 0.0, .atoms = &pro_atoms },
    .{ .name = "SER", .formal_charge = 0.0, .atoms = &ser_atoms },
    .{ .name = "THR", .formal_charge = 0.0, .atoms = &thr_atoms },
    .{ .name = "TRP", .formal_charge = 0.0, .atoms = &trp_atoms },
    .{ .name = "TYR", .formal_charge = 0.0, .atoms = &tyr_atoms },
    .{ .name = "VAL", .formal_charge = 0.0, .atoms = &val_atoms },
};

pub fn lookupResidue(res_name: []const u8) ?*const ResidueDef {
    var upper_buf: [8]u8 = undefined;
    if (res_name.len == 0 or res_name.len > upper_buf.len) return null;
    for (res_name, 0..) |c, i| upper_buf[i] = std.ascii.toUpper(c);
    const key = upper_buf[0..res_name.len];
    const canon = if (std.mem.eql(u8, key, "HIS") or std.mem.eql(u8, key, "HSE"))
        "HIE"
    else if (std.mem.eql(u8, key, "HSD"))
        "HID"
    else if (std.mem.eql(u8, key, "HSP"))
        "HIP"
    else
        key;
    for (&residue_table) |*r| {
        if (std.mem.eql(u8, r.name, canon)) return r;
    }
    return null;
}

pub fn lookupAtomCharge(res: *const ResidueDef, atom_name: []const u8) ?f64 {
    for (res.atoms) |a| {
        if (std.mem.eql(u8, a.name, atom_name)) return a.charge;
    }
    // Map common PDB alternate hydrogen names (e.g., OXT -> O).
    if (std.mem.eql(u8, atom_name, "OXT")) return -0.5679;
    return null;
}

/// United-atom charge for a heavy atom when its residue has no explicit hydrogens:
/// adds the ff14SB partial charges of hydrogens bonded to that heavy atom so the
/// residue retains its exact formal integer charge.
pub fn lookupFoldedHeavyCharge(res: *const ResidueDef, atom_name: []const u8) ?f64 {
    var q: f64 = lookupAtomCharge(res, atom_name) orelse return null;
    for (res.atoms) |a| {
        if (a.parent.len > 0 and std.mem.eql(u8, a.parent, atom_name)) {
            q += a.charge;
        }
    }
    return q;
}

fn isHydrogenBondedToN(res_name: []const u8, atom_name: []const u8) bool {
    if (std.mem.eql(u8, atom_name, "H") or
        std.mem.eql(u8, atom_name, "HN") or
        std.mem.eql(u8, atom_name, "H1") or
        std.mem.eql(u8, atom_name, "H2") or
        std.mem.eql(u8, atom_name, "H3"))
    {
        return true;
    }
    if (lookupResidue(res_name)) |res| {
        for (res.atoms) |a| {
            if (std.mem.eql(u8, a.name, atom_name) and a.parent.len > 0) {
                return a.parent[0] == 'N';
            }
        }
    }
    return false;
}

/// Exact mbondi2 intrinsic radius (Angstrom) and OBC2 HCT screen factor.
/// Reference: Onufriev, Bashford & Case (2004), Proteins 55:383-394.
pub fn mbondi2ForAtom(element: []const u8, res_name: []const u8, atom_name: []const u8) Mbondi2 {
    var buf: [4]u8 = undefined;
    const len = @min(element.len, buf.len);
    for (element[0..len], 0..) |c, i| buf[i] = std.ascii.toUpper(c);
    const el = std.mem.trim(u8, buf[0..len], " ");

    if (std.mem.eql(u8, el, "H") or std.mem.eql(u8, el, "D")) {
        return .{
            .radius = if (isHydrogenBondedToN(res_name, atom_name)) 1.30 else 1.20,
            .scale = 0.85,
        };
    }
    if (std.mem.eql(u8, el, "C")) return .{ .radius = 1.70, .scale = 0.72 };
    if (std.mem.eql(u8, el, "N")) return .{ .radius = 1.55, .scale = 0.79 };
    if (std.mem.eql(u8, el, "O")) return .{ .radius = 1.50, .scale = 0.85 };
    if (std.mem.eql(u8, el, "S")) return .{ .radius = 1.80, .scale = 0.96 };
    if (std.mem.eql(u8, el, "P")) return .{ .radius = 1.85, .scale = 0.86 };
    if (std.mem.eql(u8, el, "F")) return .{ .radius = 1.50, .scale = 0.88 };
    if (std.mem.eql(u8, el, "CL")) return .{ .radius = 1.70, .scale = 0.88 };
    if (std.mem.eql(u8, el, "BR")) return .{ .radius = 1.85, .scale = 0.88 };
    if (std.mem.eql(u8, el, "I")) return .{ .radius = 1.98, .scale = 0.88 };
    if (std.mem.eql(u8, el, "ZN")) return .{ .radius = 1.39, .scale = 0.80 };
    if (std.mem.eql(u8, el, "NA") or std.mem.eql(u8, el, "MG") or std.mem.eql(u8, el, "FE")) {
        return .{ .radius = 1.50, .scale = 0.80 };
    }
    // Fallback from first character of atom name when element column is empty.
    if (el.len == 0 and atom_name.len > 0) {
        return switch (std.ascii.toUpper(atom_name[0])) {
            'H', 'D' => .{ .radius = if (isHydrogenBondedToN(res_name, atom_name)) 1.30 else 1.20, .scale = 0.85 },
            'C' => .{ .radius = 1.70, .scale = 0.72 },
            'N' => .{ .radius = 1.55, .scale = 0.79 },
            'O' => .{ .radius = 1.50, .scale = 0.85 },
            'S' => .{ .radius = 1.80, .scale = 0.96 },
            'P' => .{ .radius = 1.85, .scale = 0.86 },
            else => .{ .radius = 1.70, .scale = 0.80 },
        };
    }
    return .{ .radius = 1.70, .scale = 0.80 };
}

fn isHydrogenElement(element: []const u8, atom_name: []const u8) bool {
    if (element.len > 0) {
        return element.len == 1 and (element[0] == 'H' or element[0] == 'h' or element[0] == 'D' or element[0] == 'd');
    }
    return atom_name.len > 0 and (atom_name[0] == 'H' or atom_name[0] == 'h');
}

fn shouldKeepAlt(alt: u8) bool {
    return alt == 0 or alt == ' ' or alt == 'A' or alt == 'a' or alt == '1';
}

const RawAtom = struct {
    chain: [8]u8 = @splat(0),
    chain_len: u8 = 0,
    res_name: [8]u8 = @splat(0),
    res_name_len: u8 = 0,
    atom_name: [8]u8 = @splat(0),
    atom_name_len: u8 = 0,
    element: [4]u8 = @splat(0),
    element_len: u8 = 0,
    res_seq: i32,
    ins_code: u8,
    x: f64,
    y: f64,
    z: f64,
};

fn copyTrunc(comptime N: usize, src: []const u8, out_len: *u8) [N]u8 {
    var buf: [N]u8 = @splat(0);
    const n = @min(src.len, N);
    @memcpy(buf[0..n], src[0..n]);
    out_len.* = @intCast(n);
    return buf;
}

fn sameRes(a: RawAtom, b: RawAtom) bool {
    return a.res_seq == b.res_seq and
        a.ins_code == b.ins_code and
        a.chain_len == b.chain_len and
        std.mem.eql(u8, a.chain[0..a.chain_len], b.chain[0..b.chain_len]);
}

/// Load a molecular system from `.pqr`, `.pdb`, `.cif`/`.mmcif`, or `.bcif`
/// (optionally compressed with `.gz`, `.zst`, or `.lz4`).
pub fn loadSystem(allocator: Allocator, io: std.Io, path: []const u8, opts: LoadOptions) Error!System {
    const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, opts.max_bytes);
    defer allocator.free(raw);

    const det = commons.io.format.fromPath(path);
    const fmt = if (det.format != .unknown) det.format else commons.io.format.fromMagic(raw);

    return switch (fmt) {
        .pqr => parsePqr(allocator, raw, opts),
        .pdb => loadFromPdb(allocator, raw, opts),
        .mmcif => loadFromCif(allocator, raw, opts),
        .bcif => loadFromBcif(allocator, raw, opts),
        else => error.UnsupportedFormat,
    };
}

/// Parse an APBS / PDB2PQR `.pqr` file (whitespace-delimited records).
/// Supports both with-chain (`ATOM serial name res chain resseq x y z q r`)
/// and without-chain (`ATOM serial name res resseq x y z q r`) variants.
pub fn parsePqr(allocator: Allocator, source: []const u8, opts: LoadOptions) Error!System {
    var xs: std.ArrayList(f64) = .empty;
    errdefer xs.deinit(allocator);
    var ys: std.ArrayList(f64) = .empty;
    errdefer ys.deinit(allocator);
    var zs: std.ArrayList(f64) = .empty;
    errdefer zs.deinit(allocator);
    var qs: std.ArrayList(f64) = .empty;
    errdefer qs.deinit(allocator);
    var rs: std.ArrayList(f64) = .empty;
    errdefer rs.deinit(allocator);
    var ss: std.ArrayList(f64) = .empty;
    errdefer ss.deinit(allocator);

    var net_q: f64 = 0.0;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "ENDMDL")) break;
        const is_atom = std.mem.startsWith(u8, line, "ATOM");
        const is_het = std.mem.startsWith(u8, line, "HETATM");
        if (!is_atom and !is_het) continue;

        var toks_buf: [16][]const u8 = undefined;
        var n_toks: usize = 0;
        var it = std.mem.tokenizeAny(u8, line, " \t");
        while (it.next()) |tok| {
            if (n_toks < toks_buf.len) {
                toks_buf[n_toks] = tok;
                n_toks += 1;
            }
        }
        if (n_toks < 10) return error.InvalidPqrRecord;

        const atom_name = toks_buf[2];
        const res_name = toks_buf[3];
        // Determine whether a chain column is present (11+ tokens and token[4] is non-numeric).
        const has_chain = n_toks >= 11 and (std.fmt.parseInt(i32, toks_buf[4], 10) == error.InvalidCharacter);
        const chain_tok = if (has_chain) toks_buf[4] else "";
        if (opts.chain) |want| {
            if (!std.mem.eql(u8, chain_tok, want)) continue;
        }
        const coord_idx: usize = if (has_chain) 6 else 5;
        if (n_toks < coord_idx + 5) return error.InvalidPqrRecord;

        const xv = std.fmt.parseFloat(f64, toks_buf[coord_idx]) catch return error.InvalidPqrRecord;
        const yv = std.fmt.parseFloat(f64, toks_buf[coord_idx + 1]) catch return error.InvalidPqrRecord;
        const zv = std.fmt.parseFloat(f64, toks_buf[coord_idx + 2]) catch return error.InvalidPqrRecord;
        const qv = std.fmt.parseFloat(f64, toks_buf[coord_idx + 3]) catch return error.InvalidPqrRecord;
        const rv = std.fmt.parseFloat(f64, toks_buf[coord_idx + 4]) catch return error.InvalidPqrRecord;
        if (!(rv > 0.0) or !std.math.isFinite(rv)) return error.InvalidRadius;

        const el = commons.io.pdb.inferElementFromAtomName(atom_name);
        const mb = mbondi2ForAtom(el, res_name, atom_name);

        try xs.append(allocator, xv);
        try ys.append(allocator, yv);
        try zs.append(allocator, zv);
        try qs.append(allocator, qv);
        try rs.append(allocator, rv);
        try ss.append(allocator, mb.scale);
        net_q += qv;
    }

    if (xs.items.len == 0) return error.NoAtomsFound;
    const n = xs.items.len;
    return .{
        .allocator = allocator,
        .x = try xs.toOwnedSlice(allocator),
        .y = try ys.toOwnedSlice(allocator),
        .z = try zs.toOwnedSlice(allocator),
        .charges = try qs.toOwnedSlice(allocator),
        .radii = try rs.toOwnedSlice(allocator),
        .scales = try ss.toOwnedSlice(allocator),
        .n_atoms = n,
        .net_charge = net_q,
        .folded_h_residues = 0,
        .unknown_atoms = 0,
        .is_pqr = true,
    };
}

fn finalizeRawAtoms(allocator: Allocator, raw: []const RawAtom) Error!System {
    if (raw.len == 0) return error.NoAtomsFound;
    const n = raw.len;

    const xs = try allocator.alloc(f64, n);
    errdefer allocator.free(xs);
    const ys = try allocator.alloc(f64, n);
    errdefer allocator.free(ys);
    const zs = try allocator.alloc(f64, n);
    errdefer allocator.free(zs);
    const qs = try allocator.alloc(f64, n);
    errdefer allocator.free(qs);
    const rs = try allocator.alloc(f64, n);
    errdefer allocator.free(rs);
    const ss = try allocator.alloc(f64, n);
    errdefer allocator.free(ss);

    var net_q: f64 = 0.0;
    var folded_h_residues: usize = 0;
    var unknown_atoms: usize = 0;

    var start: usize = 0;
    while (start < n) {
        var end = start + 1;
        while (end < n and sameRes(raw[start], raw[end])) : (end += 1) {}

        var has_h = false;
        for (raw[start..end]) |a| {
            if (isHydrogenElement(a.element[0..a.element_len], a.atom_name[0..a.atom_name_len])) {
                has_h = true;
                break;
            }
        }
        const res_name = raw[start].res_name[0..raw[start].res_name_len];
        const res_def = lookupResidue(res_name);
        if (!has_h and res_def != null) folded_h_residues += 1;

        for (start..end) |i| {
            const a = raw[i];
            const an = a.atom_name[0..a.atom_name_len];
            const rn = a.res_name[0..a.res_name_len];
            const el = a.element[0..a.element_len];
            const mb = mbondi2ForAtom(el, rn, an);

            const q: f64 = if (res_def) |rd| blk: {
                const maybe_q = if (has_h) lookupAtomCharge(rd, an) else lookupFoldedHeavyCharge(rd, an);
                if (maybe_q) |val| break :blk val;
                unknown_atoms += 1;
                break :blk 0.0;
            } else blk: {
                unknown_atoms += 1;
                break :blk 0.0;
            };

            xs[i] = a.x;
            ys[i] = a.y;
            zs[i] = a.z;
            qs[i] = q;
            rs[i] = mb.radius;
            ss[i] = mb.scale;
            net_q += q;
        }
        start = end;
    }

    return .{
        .allocator = allocator,
        .x = xs,
        .y = ys,
        .z = zs,
        .charges = qs,
        .radii = rs,
        .scales = ss,
        .n_atoms = n,
        .net_charge = net_q,
        .folded_h_residues = folded_h_residues,
        .unknown_atoms = unknown_atoms,
        .is_pqr = false,
    };
}

fn loadFromPdb(allocator: Allocator, source: []const u8, opts: LoadOptions) Error!System {
    const atoms = try commons.io.pdb.parseAtoms(allocator, source, .{
        .model_num = null,
        .include_hetatm = opts.include_hetatm,
    });
    defer allocator.free(atoms);

    var raw: std.ArrayList(RawAtom) = .empty;
    defer raw.deinit(allocator);

    var first_model: ?i32 = null;
    for (atoms) |a| {
        if (first_model) |fm| {
            if (a.model_num != fm) break;
        } else {
            first_model = a.model_num;
        }
        if (!shouldKeepAlt(a.alt_loc)) continue;
        const ch_arr = [1]u8{a.chain_id};
        const ch_slice = std.mem.trim(u8, &ch_arr, " ");
        if (opts.chain) |want| {
            if (!std.mem.eql(u8, ch_slice, want)) continue;
        }
        var ch_len: u8 = 0;
        var rn_len: u8 = 0;
        var an_len: u8 = 0;
        var el_len: u8 = 0;
        try raw.append(allocator, .{
            .chain = copyTrunc(8, ch_slice, &ch_len),
            .chain_len = ch_len,
            .res_name = copyTrunc(8, a.res_name, &rn_len),
            .res_name_len = rn_len,
            .atom_name = copyTrunc(8, a.name, &an_len),
            .atom_name_len = an_len,
            .element = copyTrunc(4, a.element, &el_len),
            .element_len = el_len,
            .res_seq = a.res_seq,
            .ins_code = a.i_code,
            .x = a.x,
            .y = a.y,
            .z = a.z,
        });
    }
    return finalizeRawAtoms(allocator, raw.items);
}

fn loadFromCif(allocator: Allocator, source: []const u8, opts: LoadOptions) Error!System {
    var list = try commons.io.cif_parser.parseAtomSites(allocator, source, .{
        .first_model_only = true,
        .include_hetatm = opts.include_hetatm,
        .prefer_auth = opts.prefer_auth,
    });
    defer list.deinit();

    var raw: std.ArrayList(RawAtom) = .empty;
    defer raw.deinit(allocator);

    for (list.atoms) |a| {
        if (!shouldKeepAlt(a.alt_id)) continue;
        const ch_src = if (opts.prefer_auth and a.auth_chain_id.len > 0) a.auth_chain_id else a.chain_id;
        if (opts.chain) |want| {
            if (!std.mem.eql(u8, ch_src, want) and !std.mem.eql(u8, a.chain_id, want)) continue;
        }
        const seq = if (opts.prefer_auth) a.auth_seq_id else a.seq_id;
        var ch_len: u8 = 0;
        var rn_len: u8 = 0;
        var an_len: u8 = 0;
        var el_len: u8 = 0;
        try raw.append(allocator, .{
            .chain = copyTrunc(8, ch_src, &ch_len),
            .chain_len = ch_len,
            .res_name = copyTrunc(8, a.comp_id, &rn_len),
            .res_name_len = rn_len,
            .atom_name = copyTrunc(8, a.atom_name, &an_len),
            .atom_name_len = an_len,
            .element = copyTrunc(4, a.type_symbol, &el_len),
            .element_len = el_len,
            .res_seq = seq,
            .ins_code = a.ins_code,
            .x = a.x,
            .y = a.y,
            .z = a.z,
        });
    }
    return finalizeRawAtoms(allocator, raw.items);
}

fn loadFromBcif(allocator: Allocator, source: []const u8, opts: LoadOptions) Error!System {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const scratch = arena_state.allocator();

    const container = try commons.io.bcif.column.Container.open(scratch, allocator, source);
    const block = container.firstBlock();
    const cat = (try block.category("atom_site")) orelse return error.NoAtomsFound;

    const c_group = try cat.column("group_PDB");
    const c_atom = try cat.column(if (opts.prefer_auth) "auth_atom_id" else "label_atom_id");
    const c_atom_fb = try cat.column(if (opts.prefer_auth) "label_atom_id" else "auth_atom_id");
    const c_alt = try cat.column("label_alt_id");
    const c_comp = try cat.column(if (opts.prefer_auth) "auth_comp_id" else "label_comp_id");
    const c_chain = try cat.column(if (opts.prefer_auth) "auth_asym_id" else "label_asym_id");
    const c_lchain = try cat.column("label_asym_id");
    const c_seq = try cat.column(if (opts.prefer_auth) "auth_seq_id" else "label_seq_id");
    const c_ins = try cat.column("pdbx_PDB_ins_code");
    const c_el = try cat.column("type_symbol");
    const c_x = try cat.column("Cartn_x");
    const c_y = try cat.column("Cartn_y");
    const c_z = try cat.column("Cartn_z");
    const c_model = try cat.column("pdbx_PDB_model_num");

    var raw: std.ArrayList(RawAtom) = .empty;
    defer raw.deinit(allocator);

    var first_model: ?i32 = null;
    for (0..cat.rows) |row| {
        if (c_model.int(row)) |m| {
            if (first_model) |fm| {
                if (m != fm) break;
            } else {
                first_model = m;
            }
        }
        if (!opts.include_hetatm) {
            if (try c_group.str(row)) |g| {
                if (!std.mem.eql(u8, g, "ATOM")) continue;
            }
        }
        const alt_s = (try c_alt.str(row)) orelse "";
        const alt_c: u8 = if (alt_s.len == 1 and alt_s[0] != '.' and alt_s[0] != '?') alt_s[0] else 0;
        if (!shouldKeepAlt(alt_c)) continue;

        const ch_s = (try c_chain.str(row)) orelse (try c_lchain.str(row)) orelse "";
        const lch_s = (try c_lchain.str(row)) orelse ch_s;
        if (opts.chain) |want| {
            if (!std.mem.eql(u8, ch_s, want) and !std.mem.eql(u8, lch_s, want)) continue;
        }
        const an_s = (try c_atom.str(row)) orelse (try c_atom_fb.str(row)) orelse "";
        const rn_s = (try c_comp.str(row)) orelse "";
        const el_s = (try c_el.str(row)) orelse "";
        const ins_s = (try c_ins.str(row)) orelse "";
        const ins_c: u8 = if (ins_s.len == 1 and ins_s[0] != '.' and ins_s[0] != '?') ins_s[0] else 0;
        const seq_v: i32 = c_seq.int(row) orelse 0;
        const xv = c_x.float64(row) orelse continue;
        const yv = c_y.float64(row) orelse continue;
        const zv = c_z.float64(row) orelse continue;

        var ch_len: u8 = 0;
        var rn_len: u8 = 0;
        var an_len: u8 = 0;
        var el_len: u8 = 0;
        try raw.append(allocator, .{
            .chain = copyTrunc(8, ch_s, &ch_len),
            .chain_len = ch_len,
            .res_name = copyTrunc(8, rn_s, &rn_len),
            .res_name_len = rn_len,
            .atom_name = copyTrunc(8, an_s, &an_len),
            .atom_name_len = an_len,
            .element = copyTrunc(4, el_s, &el_len),
            .element_len = el_len,
            .res_seq = seq_v,
            .ins_code = ins_c,
            .x = xv,
            .y = yv,
            .z = zv,
        });
    }
    return finalizeRawAtoms(allocator, raw.items);
}

test "all 25 ff14SB residue definitions sum to exact formal charge" {
    for (residue_table) |res| {
        var sum: f64 = 0.0;
        for (res.atoms) |a| sum += a.charge;
        try std.testing.expectApproxEqAbs(res.formal_charge, sum, 1e-3);
    }
}

test "folded heavy-atom charges preserve formal residue charge" {
    for (residue_table) |res| {
        var sum: f64 = 0.0;
        for (res.atoms) |a| {
            if (a.parent.len == 0) {
                sum += lookupFoldedHeavyCharge(&res, a.name).?;
            }
        }
        try std.testing.expectApproxEqAbs(res.formal_charge, sum, 1e-3);
    }
}

test "mbondi2 assigns 1.30 to HN and 1.20 to aliphatic H" {
    const hn = mbondi2ForAtom("H", "ALA", "H");
    const ha = mbondi2ForAtom("H", "ALA", "HA");
    const trp_he1 = mbondi2ForAtom("H", "TRP", "HE1");
    const phe_he1 = mbondi2ForAtom("H", "PHE", "HE1");
    try std.testing.expectEqual(@as(f64, 1.30), hn.radius);
    try std.testing.expectEqual(@as(f64, 1.20), ha.radius);
    try std.testing.expectEqual(@as(f64, 1.30), trp_he1.radius);
    try std.testing.expectEqual(@as(f64, 1.20), phe_he1.radius);
}

test "parsePqr handles both with-chain and without-chain formats" {
    const pqr =
        \\ATOM      1  N   ALA A   1       0.000   0.000   0.000 -0.4157 1.5500
        \\ATOM      2  CA  ALA     1       1.460   0.000   0.000  0.0337 1.7000
    ;
    var sys = try parsePqr(std.testing.allocator, pqr, .{});
    defer sys.deinit();
    try std.testing.expectEqual(@as(usize, 2), sys.n_atoms);
    try std.testing.expectApproxEqAbs(@as(f64, -0.3820), sys.net_charge, 1e-9);
    try std.testing.expectEqual(@as(f64, 1.55), sys.radii[0]);
    try std.testing.expectEqual(@as(f64, 1.70), sys.radii[1]);
}
