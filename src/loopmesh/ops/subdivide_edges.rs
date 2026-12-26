use std::borrow::Cow;
use std::collections::HashMap;

use glam::Vec3;
use smallvec::SmallVec;

use super::fractal_noise;
use crate::loopmesh::math::lerp_two_term;
use crate::loopmesh::*;

/// §4.3.1 — the flat-corner guard's collinearity tolerance: two cut edges
/// sharing a vertex are collinear there when `|cos θ| > 1 - FLAT_CORNER_COS_EPS`
/// (about half a degree either side of straight).
const FLAT_CORNER_COS_EPS: f32 = 5.0e-5;

/// Bit on the guard's transient edge op-flag layer: this edge is in the
/// operator's input set (§4.1's cut-edge count is read through it).
const CUT_EDGE: u8 = 0;

/// Bits on the guard's face op-flag layer. `FACE_SEEN` dedupes the candidate
/// walk (a face is reachable from each of its cut edges); `FLAT_CORNER` carries
/// the §4.3.1 verdict, read back by the per-face dispatch.
const FACE_SEEN: u8 = 0;
const FLAT_CORNER: u8 = 1;
/// Slot-membership bits on the guard's face layer: the face is already in
/// `geom.out` / `geom_inner.out` (see [`GeomRecorder`]).
const IN_GEOM_FACES: u8 = 2;
const IN_INNER_FACES: u8 = 3;

/// Bits on the recorder's edge op-flag layer: the edge is already in `geom.out`,
/// `geom_split.out`, `geom_inner.out` (see [`GeomRecorder`]).
const IN_GEOM_EDGES: u8 = 0;
const IN_SPLIT_EDGES: u8 = 1;
const IN_INNER_EDGES: u8 = 2;

/// Bit on the operator's vert op-flag layer: this call made the vert, in pass two or
/// in a fill (§3.1). Only the generic strip (§7.1) reads it; a template reads its rim
/// by position (§7.0.3).
const CUT_VERT: u8 = 0;

/// Strategy for the quad-with-two-adjacent-cut-edges re-split
/// ([`SUBDIVIDE_EDGES.md`](../../../../bmesh-guides/operators/SUBDIVIDE_EDGES.md)
/// §5.2). [`QuadCornerType::StraightCut`] is the generic two-edge strip (§7.1);
/// the other three have a template each, the same at every cut count (§9.5.3.6).
///
/// The discriminants follow the documented enum order (§5.2): `INNERVERT = 0`,
/// `PATH = 1`, `FAN = 2`, `STRAIGHT_CUT = 3` — the default is the *last* value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuadCornerType {
    InnerVert = 0,
    Path = 1,
    Fan = 2,
    StraightCut = 3,
}

impl Default for QuadCornerType {
    fn default() -> Self {
        QuadCornerType::StraightCut
    }
}

/// Falloff curve applied to the `smooth` offset
/// ([`SUBDIVIDE_EDGES.md`](../../../../bmesh-guides/operators/SUBDIVIDE_EDGES.md)
/// §9.1.3 step 1). Shapes the per-midpoint offset magnitude as a function of
/// the cut parameter `t` via a tent-and-curve. `Linear` is special-cased: it
/// bypasses the tent entirely and pins the falloff base at `1.0` (the full
/// offset, on-target at every midpoint); every other curve maps `[0,1] → [0,1]`
/// monotonically and adds `1.0` to its tent value, so a centre cut overshoots
/// `co_curved` ~2× (§9.1.3).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SmoothFalloff {
    /// Smoothstep `3v² − 2v³` — the default gentle S-curve taper.
    Smooth,
    /// `sqrt(2v − v²)` — rounder, fuller near the ends.
    Sphere,
    /// `sqrt(v)` — fast rise, full early.
    Root,
    /// `v²` — slow rise, pinched.
    Sharp,
    /// Bypassed — the falloff base is held at `1.0`, a uniform full offset with
    /// no taper (the only curve that lands a centre cut exactly on `co_curved`).
    Linear,
    /// `v·(2 − v)` — similar to `Sphere`, slightly less full.
    InverseSquare,
}

impl Default for SmoothFalloff {
    fn default() -> Self {
        SmoothFalloff::Smooth
    }
}

impl SmoothFalloff {
    /// The §9.1.3 step-1 falloff base for a cut parameter `t`. `Linear` returns
    /// `1.0` outright (the tent is skipped); every other curve shapes the tent
    /// value `tent = 1 − 2·|0.5 − t|` and adds the `1.0 +` base.
    fn base(self, t: f32) -> f32 {
        if self == SmoothFalloff::Linear {
            return 1.0;
        }
        let tent = 1.0 - 2.0 * (0.5 - t).abs();
        1.0 + self.curve(tent)
    }

    /// The §9.1.3 shaping curve `falloff_curve(val)`, each `[0,1] → [0,1]`,
    /// monotonic, fixing `0 ↦ 0` and `1 ↦ 1`.
    fn curve(self, v: f32) -> f32 {
        match self {
            SmoothFalloff::Smooth => 3.0 * v * v - 2.0 * v * v * v,
            SmoothFalloff::Sphere => (2.0 * v - v * v).max(0.0).sqrt(),
            SmoothFalloff::Root => v.max(0.0).sqrt(),
            SmoothFalloff::Sharp => v * v,
            SmoothFalloff::Linear => v,
            SmoothFalloff::InverseSquare => v * (2.0 - v),
        }
    }
}

/// Parameters for [`LoopMesh::subdivide_edges`].
///
/// Mirrors the BMOP set-input shape described in
/// [`SUBDIVIDE_EDGES.md`](../../../../bmesh-guides/operators/SUBDIVIDE_EDGES.md)
/// §1. The default value is the standard-subdivide core configuration: a single
/// midpoint cut per edge (`cuts = 1`), no smoothing or fractal displacement, the
/// per-face re-split patterns enabled (`use_grid_fill` + `use_single_edge` on),
/// and `STRAIGHT_CUT` corners.
///
/// Turning a gate **off** does not decline the operator: the §3 midpoints are
/// still inserted, but the corresponding per-face re-split is suppressed and the
/// touched face is left as a flat-cornered n-gon (§1 pattern-gating note /
/// §9.3). Multi-cut (`cuts >= 2`, §3.3 / §9.5) is supported: the lattice fills
/// honour `use_grid_fill` / `use_single_edge` / `use_only_quads` the same way
/// the single-cut patterns do. `smooth`, `fractal` and `use_sphere` move verts as
/// §9.0 describes and change no topology.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubdivideParams {
    /// Number of midpoint verts to insert per edge (§1 / §3.3). `1` is the
    /// single-cut core; `N >= 2` inserts `N` evenly-spaced verts per edge and
    /// fills each touched face with the §9.5 lattice.
    pub cuts: u32,
    /// Enables the one-cut re-split patterns (§5.1 / §6.1). On for the core.
    pub use_single_edge: bool,
    /// Enables the all-edges re-split patterns (§5.4 / §6.3). On for the core.
    pub use_grid_fill: bool,
    /// Corner strategy for the quad-two-adjacent case (§5.2). Core uses
    /// [`QuadCornerType::StraightCut`].
    pub quad_corner_type: QuadCornerType,
    /// Restrict the per-face re-split to quad faces (§9.3). Off by default. When
    /// on, triangles and n-gons keep their inserted midpoints but are left as
    /// flat-cornered n-gons — only quads re-split. Used by loop-cut. Unlike a face one
    /// of the gates above keeps whole, a skipped face is not in `geom.out`.
    pub use_only_quads: bool,
    /// Catmull–Clark smoothing offset (§9.1). The master gain on the
    /// off-chord displacement: `0.0` (default) leaves every midpoint exactly on
    /// its §3 chord position, and the offset scales linearly in this value.
    pub smooth: f32,
    /// The falloff curve applied to the `smooth` offset (§9.1.3 step 1). No
    /// effect when `smooth == 0`.
    pub smooth_falloff: SmoothFalloff,
    /// Maintain an even offset *height* (rather than a fraction) when smoothing
    /// by multiplying in the §9.1.3 step-2 shell factor. No effect when
    /// `smooth == 0` or on a flat edge (parallel endpoint normals).
    pub use_smooth_even: bool,
    /// Project each inserted vert, and both ends of every cut edge, radially onto
    /// the origin-centred sphere of radius `smooth` (§9.4). The dome / to-sphere
    /// placement rule: each is moved to `normalize(co_chord) * smooth`. A corner
    /// on no cut edge stays where it is.
    /// Mutually exclusive with the §9.1 `smooth` off-chord offset — when set,
    /// the §9.1 machinery is skipped and `smooth` is overloaded as the sphere
    /// radius (§9.4.3). `smooth_falloff` / `use_smooth_even` become inert.
    pub use_sphere: bool,
    /// Random displacement magnitude (§9.2). The master gain on the per-vert
    /// fractal jitter: `0.0` (default) is the no-op core (every inserted vert
    /// stays exactly where §9.1 / §9.4 / the chord placed it). A non-zero value
    /// roughens the subdivision — each inserted vert, and both ends of every cut
    /// edge, is pushed by a deterministic turbulence-noise displacement scaled by
    /// `fractal` and the length of the edge it is cut into (§9.2.3). Applied
    /// **last**, after the §9.4 sphere / §9.1 smooth / chord branch (§9.2.6), so
    /// `use_sphere` + `fractal` composes into a roughened dome.
    pub fractal: f32,
    /// Fraction of the fractal displacement constrained to the surface normal
    /// (§9.2.4), in `[0, 1]`. Scales **only** the two tangential displacement
    /// components by `(1 - along_normal)`; the normal-direction component is
    /// untouched. `0.0` (default) is a free 3-D jitter; `1.0` moves each vert
    /// only along the averaged endpoint normal (displacement-mapping style). No
    /// effect when `fractal == 0`.
    pub along_normal: f32,
    /// RNG seed for the fractal displacement (§9.2.1). Consumed exactly once,
    /// up front, to derive the fixed per-operator offset that shifts the noise
    /// sample domain — so two runs with the same `seed` produce bit-identical
    /// displacements regardless of vert count or visit order. No effect when
    /// `fractal == 0`.
    pub seed: i32,
}

impl Default for SubdivideParams {
    fn default() -> Self {
        Self {
            cuts: 1,
            use_single_edge: true,
            use_grid_fill: true,
            quad_corner_type: QuadCornerType::StraightCut,
            use_only_quads: false,
            smooth: 0.0,
            smooth_falloff: SmoothFalloff::Smooth,
            use_smooth_even: false,
            use_sphere: false,
            fractal: 0.0,
            along_normal: 0.0,
            seed: 0,
        }
    }
}

impl SubdivideParams {
    /// Set the number of midpoint verts inserted per cut edge (§1 / §3.3).
    /// Defaults to `1` (the single-cut core). `N >= 2` evenly spaces `N`
    /// midpoints at `t = i/(N+1)` along each cut edge and fills each touched
    /// face with the §9.5 lattice (the fully-cut quad `(N+1)x(N+1)` grid, the
    /// fully-cut triangle lattice, and the partial-cut fans). `cuts(0)` is a
    /// no-op cut count and leaves the mesh untouched.
    #[must_use]
    pub fn cuts(mut self, cuts: u32) -> Self {
        self.cuts = cuts;
        self
    }

    /// Toggle the one-cut re-split patterns (§5.1 / §6.1). On by default. With
    /// this off, a face with a single cut edge keeps its inserted midpoint but
    /// is left as a flat-cornered n-gon — the §5.1 / §6.1 surgery is skipped
    /// (§1 pattern-gating note / §9.3).
    #[must_use]
    pub fn use_single_edge(mut self, enabled: bool) -> Self {
        self.use_single_edge = enabled;
        self
    }

    /// Toggle the all-edges re-split patterns (§5.4 / §6.3). On by default.
    /// With this off, a fully-cut quad or triangle keeps its rim midpoints but
    /// is left as a flat-cornered n-gon — the §5.4 / §6.3 surgery is skipped
    /// (§1 pattern-gating note / §9.3).
    #[must_use]
    pub fn use_grid_fill(mut self, enabled: bool) -> Self {
        self.use_grid_fill = enabled;
        self
    }

    /// Select the corner strategy for the quad-two-adjacent case (§5.2).
    /// Defaults to [`QuadCornerType::StraightCut`] (§5.2.1), which joins each cut
    /// of one edge to its opposite number on the other. The other three lay down
    /// distinct interior geometry at any cut count (§9.5.3.6): `INNERVERT` drops an
    /// inner vert on each of those joins and chains the inner verts to the far
    /// corner, `PATH` adds a `v0`→`v2` cut to the joins, and `FAN` spokes every cut
    /// to the far corner. Only the quad-two-**adjacent**-edges case consults this knob;
    /// every other re-split pattern is unaffected.
    #[must_use]
    pub fn quad_corner_type(mut self, corner_type: QuadCornerType) -> Self {
        self.quad_corner_type = corner_type;
        self
    }

    /// Toggle the quad-only re-split restriction (§9.3). Off by default. With
    /// this on, only quad faces re-split; a touched triangle or n-gon keeps its
    /// inserted midpoint(s) but is left as a flat-cornered n-gon — the §6 /
    /// §5.3 / §7 surgery is skipped — and is not in `geom.out`. The gate filters the
    /// per-face dispatch only; every cut edge still gains its midpoint in §3.
    #[must_use]
    pub fn use_only_quads(mut self, enabled: bool) -> Self {
        self.use_only_quads = enabled;
        self
    }

    /// Set the Catmull–Clark smoothing offset (§9.1). Defaults to `0.0` (the
    /// core: every midpoint stays on its §3 chord). A non-zero value pushes each
    /// inserted midpoint off the chord toward the normal-guided curved target
    /// (§9.1.2), scaled by the falloff curve and (optionally) the shell factor
    /// (§9.1.3). The displacement is purely positional — topology and per-vert /
    /// per-loop customdata are unchanged (§9.1.4).
    #[must_use]
    pub fn smooth(mut self, smooth: f32) -> Self {
        self.smooth = smooth;
        self
    }

    /// Select the falloff curve applied to the `smooth` offset (§9.1.3 step 1).
    /// Defaults to [`SmoothFalloff::Smooth`]. No effect when `smooth == 0`. At a
    /// single centre cut every non-linear curve overshoots `co_curved` ~2×;
    /// only [`SmoothFalloff::Linear`] lands the midpoint on-target.
    #[must_use]
    pub fn smooth_falloff(mut self, falloff: SmoothFalloff) -> Self {
        self.smooth_falloff = falloff;
        self
    }

    /// Toggle the even-offset shell factor (§9.1.3 step 2). Off by default. When
    /// on, the `smooth` offset is multiplied by `1 / cos(half-angle between the
    /// endpoint normals)` so the bulge keeps a consistent *height* across edges
    /// of differing crease angle. A no-op when `smooth == 0` or on a flat edge
    /// (parallel normals give a shell factor of `1.0`).
    #[must_use]
    pub fn use_smooth_even(mut self, enabled: bool) -> Self {
        self.use_smooth_even = enabled;
        self
    }

    /// Toggle the dome / to-sphere projection (§9.4). Off by default. When on,
    /// every inserted vert (rim midpoint and interior/lattice node) and both ends
    /// of every cut edge are moved radially onto the origin-centred sphere whose
    /// radius is the `smooth` parameter: `co_sphere = normalize(co_chord) * smooth`.
    /// A corner on no cut edge stays where it is (§9.4.2). This is **mutually
    /// exclusive** with the §9.1 off-chord offset and wins — the §9.1 machinery is
    /// skipped and `smooth_falloff` / `use_smooth_even` become inert (§9.4.3);
    /// `smooth` is reused as the sphere radius. Feed a coarse cage whose corners
    /// already sit on the sphere of radius `smooth` and every cut bulges outward
    /// onto it.
    #[must_use]
    pub fn use_sphere(mut self, enabled: bool) -> Self {
        self.use_sphere = enabled;
        self
    }

    /// Set the fractal displacement magnitude (§9.2). Defaults to `0.0` (the
    /// no-op core: every inserted vert keeps its §9.1 / §9.4 / chord position).
    /// A non-zero value pushes each inserted vert by a deterministic
    /// turbulence-noise displacement scaled by this value and the cut edge's
    /// length (§9.2.3), applied last (§9.2.6). The jitter is reproducible for a
    /// fixed [`Self::seed`].
    #[must_use]
    pub fn fractal(mut self, fractal: f32) -> Self {
        self.fractal = fractal;
        self
    }

    /// Bias the fractal jitter onto the surface normal (§9.2.4). Defaults to
    /// `0.0` (free 3-D displacement). Scales **only** the two tangential
    /// components by `(1 - along_normal)`; at `1.0` the vert moves only along
    /// the averaged endpoint normal. No effect when `fractal == 0`.
    #[must_use]
    pub fn along_normal(mut self, along_normal: f32) -> Self {
        self.along_normal = along_normal;
        self
    }

    /// Set the fractal RNG seed (§9.2.1). Defaults to `0`. Consumed exactly
    /// once to derive the fixed per-operator offset, so the jitter is fully
    /// reproducible for a fixed seed. No effect when `fractal == 0`.
    #[must_use]
    pub fn seed(mut self, seed: i32) -> Self {
        self.seed = seed;
        self
    }
}

/// Outcome of [`LoopMesh::subdivide_edges`]. Distinguishes a real run from a
/// declined-because-unsupported configuration, so a caller can detect a
/// deferred-parameter request without inspecting the mesh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubdivideResult {
    /// The operator ran. Carries the new geometry the cut created.
    Ran(SubdivideGeom),
    /// The parameter tuple is outside the implemented surface (a §9 deferred
    /// parameter — smooth/fractal/sphere at a non-default value). The mesh was
    /// left untouched.
    Unsupported,
}

/// The geometry [`LoopMesh::subdivide_edges`] created, gathered as sets
/// ([`SUBDIVIDE_EDGES.md`](../../../../bmesh-guides/operators/SUBDIVIDE_EDGES.md)
/// §1). Enumeration order is not observable for parity; treat every field as a
/// set (per [`MESH_COMPARISON.md`](../../../../bmesh-guides/MESH_COMPARISON.md)).
///
/// The operator framework emits three output buffers (§1). They are recoverable
/// here as three views over the captured geometry:
///
/// - [`Self::geom_split`] (`geom_split.out`) — the new midpoint verts and the
///   edge-halves produced by splitting the input edges.
/// - [`Self::geom_inner`] (`geom_inner.out`) — the inner population (§1): **every
///   inserted midpoint vert** (all rim midpoints are inner), plus the interior
///   geometry of the *grid-style* fills only — the §5.4 quad plus-split, the
///   §6.3 tri 1-to-4, the §9.5 lattices, and the §9.5.3.6 INNERVERT corner
///   verts — marking their interior verts, interior edges, and fragment faces
///   inner. The corner-cut / fan / path patterns (§5.1, §5.2 straight/path/fan,
///   §5.3, §6.1, §6.2) contribute **only** their rim midpoints, never their
///   connecting edges or fragment faces.
/// - [`Self::geom`] (`geom.out`) — the union of the split, inner, and per-face
///   re-split marks (§1). A re-split face appears here as the **single**
///   re-split-marked original face, *not* as all its fragments; a grid fill's
///   fragments enter only through the inner mark. So `geom.out`'s face count is
///   the inner fragment count plus one re-split mark per re-split face — far
///   fewer than the raw fragment total for the non-grid patterns.
///
/// The [`Self::verts`] / [`Self::faces`] fields are the `geom.out` vert and
/// face sets; [`Self::edges`] completes that union with the `geom.out` edge set.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct SubdivideGeom {
    /// `geom.out` verts (§1): split ∪ inner — every midpoint vert inserted on a
    /// cut edge (§3) plus any interior vert a grid fill added (the §5.4 quad
    /// centre, the §9.5.3.6 INNERVERT corner verts, the §9.5 lattice interior).
    pub verts: Vec<VertexKey>,
    /// `geom.out` edges (§1): split ∪ inner — the edge-halves of the split input
    /// edges (§3) and the interior edges laid by the *grid* fills (§5.4 / §6.3 /
    /// §9.5) and the two-edge fallback. The connecting edges of the non-grid
    /// patterns are in *no* mark-set and never appear here.
    pub edges: Vec<EdgeKey>,
    /// `geom.out` faces (§1): each input face the dispatch scan recorded (§4.4), plus
    /// the inner fragment faces of the grid fills. A recorded face is listed even when
    /// a gate or a dropped connect leaves it whole, and one that `use_only_quads` skips
    /// is not recorded. **Not** every fragment — a non-grid re-split face contributes
    /// only itself.
    pub faces: Vec<FaceKey>,
    /// `geom_split.out` verts: the new midpoint verts produced by splitting the
    /// input edges (§3). A subset of [`Self::verts`].
    pub split_verts: Vec<VertexKey>,
    /// `geom_split.out` edges: the edge-halves produced by splitting the input
    /// edges (§3). A subset of [`Self::edges`].
    pub split_edges: Vec<EdgeKey>,
    /// `geom_inner.out` verts (§1): **every** inserted midpoint vert (all rim
    /// midpoints are inner) plus the interior vert(s) a grid fill added (§5.4
    /// quad centre, §9.5.3.6 INNERVERT corner verts, §9.5 lattice interior). A subset of
    /// [`Self::verts`].
    pub inner_verts: Vec<VertexKey>,
    /// `geom_inner.out` edges (§1): the interior edges a *grid* fill (§5.4 / §6.3
    /// / §9.5) or the two-edge fallback laid down inside a face. The non-grid
    /// patterns' connecting edges are *not* inner. A subset of [`Self::edges`].
    pub inner_edges: Vec<EdgeKey>,
    /// `geom_inner.out` faces (§1): the new fragment faces of a *grid* fill
    /// (§5.4 / §6.3 / §9.5), minus the one fragment that keeps the original
    /// face's identity (the re-split mark). The non-grid patterns mark no
    /// fragment inner. A subset of [`Self::faces`].
    pub inner_faces: Vec<FaceKey>,
}

/// A read-only view over one of [`SubdivideGeom`]'s three output slots (§1).
/// Carries the slot's vert / edge / face sets by reference; enumeration order is
/// not observable, so callers treat each as a set.
#[derive(Copy, Clone, Debug)]
pub struct SubdivideSlot<'a> {
    pub verts: &'a [VertexKey],
    pub edges: &'a [EdgeKey],
    pub faces: &'a [FaceKey],
}

impl SubdivideGeom {
    /// `geom_split.out` (§1): the midpoint verts and edge-halves from splitting
    /// the input edges. No faces (the split itself creates none).
    pub fn geom_split(&self) -> SubdivideSlot<'_> {
        SubdivideSlot {
            verts: &self.split_verts,
            edges: &self.split_edges,
            faces: &[],
        }
    }

    /// `geom_inner.out` (§1): every inserted midpoint vert plus the interior
    /// verts/edges/faces of the grid-style fills (and the §9.5.3.6 INNERVERT
    /// corner verts).
    pub fn geom_inner(&self) -> SubdivideSlot<'_> {
        SubdivideSlot {
            verts: &self.inner_verts,
            edges: &self.inner_edges,
            faces: &self.inner_faces,
        }
    }

    /// `geom.out` (§1): the headline union — every vert, edge, and face the
    /// operator created or replaced.
    pub fn geom(&self) -> SubdivideSlot<'_> {
        SubdivideSlot {
            verts: &self.verts,
            edges: &self.edges,
            faces: &self.faces,
        }
    }
}

/// [`SubdivideGeom`] under construction, with the op-flag layers its recorders
/// test membership against. Every slot is a set (§1), and the same element can
/// reach a recorder more than once, so each insert is deduped, and in O(1): each
/// slot vector has its own bit, never a shared "already recorded" bit, which
/// would drop an element from one slot because another slot holds it.
///
/// The edge layer is the recorder's own; the face bits live on the guard's face
/// layer beside `FACE_SEEN` / `FLAT_CORNER`. Both are pushed zeroed and popped by
/// the driver, so a later call on the same mesh starts clean.
struct GeomRecorder {
    geom: SubdivideGeom,
    edge_layer: crate::op_flags::EdgeOpFlagLayer,
    face_layer: crate::op_flags::FaceOpFlagLayer,
}

impl GeomRecorder {
    fn new(
        edge_layer: crate::op_flags::EdgeOpFlagLayer,
        face_layer: crate::op_flags::FaceOpFlagLayer,
    ) -> Self {
        Self {
            geom: SubdivideGeom::default(),
            edge_layer,
            face_layer,
        }
    }

    /// Record a midpoint vert and the two edge-halves of the just-split input
    /// edge into `geom.out`, `geom_split.out`, and `geom_inner.out` (§3).
    /// `original_half` is the input-edge handle that survives the split and keeps
    /// the far end, `new_half` joins the first end to the midpoint. Every rim
    /// midpoint is inner (§1), so the vert lands in `geom_inner.out` too.
    fn record_split(
        &mut self,
        mesh: &mut LoopMesh,
        midpoint: VertexKey,
        original_half: EdgeKey,
        new_half: EdgeKey,
    ) {
        self.record_split_vert(midpoint);
        self.push_split_edge(mesh, original_half);
        self.push_split_edge(mesh, new_half);
    }

    /// Record a rim midpoint vert into `geom.out`, `geom_split.out`, and
    /// `geom_inner.out` (§3). The multi-cut split path records its segment edges
    /// separately; this captures only the vert (which is split *and* inner, §1).
    fn record_split_vert(&mut self, midpoint: VertexKey) {
        self.geom.verts.push(midpoint);
        self.geom.split_verts.push(midpoint);
        self.geom.inner_verts.push(midpoint);
    }

    fn push_split_edge(&mut self, mesh: &mut LoopMesh, edge: EdgeKey) {
        let layer = self.edge_layer;
        insert_edge(
            mesh,
            layer,
            IN_SPLIT_EDGES,
            &mut self.geom.split_edges,
            edge,
        );
        insert_edge(mesh, layer, IN_GEOM_EDGES, &mut self.geom.edges, edge);
    }

    /// Record an inner edge a per-face re-split pattern laid down into both
    /// `geom.out` and `geom_inner.out` (§5 / §6 / §9.5).
    fn record_inner_edge(&mut self, mesh: &mut LoopMesh, edge: EdgeKey) {
        let layer = self.edge_layer;
        insert_edge(
            mesh,
            layer,
            IN_INNER_EDGES,
            &mut self.geom.inner_edges,
            edge,
        );
        insert_edge(mesh, layer, IN_GEOM_EDGES, &mut self.geom.edges, edge);
    }

    /// Record an inner vert a per-face pattern added into both `geom.out` and
    /// `geom_inner.out` (§5.4 / §5.2.2 / §9.5).
    fn record_inner_vert(&mut self, vert: VertexKey) {
        self.geom.verts.push(vert);
        self.geom.inner_verts.push(vert);
    }

    /// Record the single re-split mark for one re-split input face into
    /// `geom.out` (§1). A re-split face contributes exactly one face to
    /// `geom.out` — the original handle the dispatcher flagged — regardless of
    /// how many fragments the surgery produced. Non-grid patterns call this for
    /// their original face and record no fragment faces at all.
    fn record_resplit_face(&mut self, mesh: &mut LoopMesh, face: FaceKey) {
        if !mesh.face_op_flag_test(self.face_layer, face, IN_GEOM_FACES) {
            mesh.face_op_flag_set(self.face_layer, face, IN_GEOM_FACES);
            self.geom.faces.push(face);
        }
    }

    /// Record a grid-fill fragment face into both `geom.out` and
    /// `geom_inner.out` (§5.4 / §6.3 / §9.5). Only the grid-style fills mark
    /// their fragments inner; one fragment per fill keeps the original face's
    /// identity and is recorded via [`Self::record_resplit_face`] instead.
    fn record_inner_face(&mut self, mesh: &mut LoopMesh, face: FaceKey) {
        let layer = self.face_layer;
        if !mesh.face_op_flag_test(layer, face, IN_INNER_FACES) {
            mesh.face_op_flag_set(layer, face, IN_INNER_FACES);
            self.geom.inner_faces.push(face);
        }
        if !mesh.face_op_flag_test(layer, face, IN_GEOM_FACES) {
            mesh.face_op_flag_set(layer, face, IN_GEOM_FACES);
            self.geom.faces.push(face);
        }
    }
}

/// §3 — `edges` as a set in the mesh's edge order, the order the rim is cut in.
/// Copies only when the caller lists them in another, or lists one twice.
fn in_mesh_order(edges: &[EdgeKey]) -> Cow<'_, [EdgeKey]> {
    if edges
        .windows(2)
        .all(|pair| pair[0].as_usize() < pair[1].as_usize())
    {
        return Cow::Borrowed(edges);
    }
    let mut ordered = edges.to_vec();
    ordered.sort_unstable_by_key(|edge| edge.as_usize());
    ordered.dedup();
    Cow::Owned(ordered)
}

fn insert_edge(
    mesh: &mut LoopMesh,
    layer: crate::op_flags::EdgeOpFlagLayer,
    bit: u8,
    slot: &mut Vec<EdgeKey>,
    edge: EdgeKey,
) {
    if !mesh.edge_op_flag_test(layer, edge, bit) {
        mesh.edge_op_flag_set(layer, edge, bit);
        slot.push(edge);
    }
}

/// §4.1 — the re-split patterns that have a template. Every other cut face is the
/// generic strip's (§7.1) or stays flat (§4.3).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Template {
    TriOneEdge,
    TriFill,
    QuadOneEdge,
    QuadInnerVert,
    QuadPath,
    QuadFan,
    QuadThreeEdges,
    QuadFill,
}

impl Template {
    /// §7.0.3 — how many corners a rim needs to hold every position the template's
    /// connects read.
    fn corners_needed(self, cuts: usize) -> usize {
        match self {
            Template::TriOneEdge => cuts + 2,
            Template::QuadOneEdge => cuts + 3,
            Template::QuadInnerVert | Template::QuadFan => 2 * cuts + 3,
            Template::QuadPath => 2 * cuts + 4,
            Template::QuadThreeEdges | Template::TriFill => 3 * cuts + 2,
            Template::QuadFill => 4 * cuts + 3,
        }
    }
}

/// §4.4 — one entry of the dispatch scan's record, taken on the face's
/// **pre-cut** ring.
#[derive(Copy, Clone, Debug)]
struct FaceRecord {
    face: FaceKey,
    /// The matched template and the corner its pattern starts at (§4.2): the one before
    /// the run of cut edges, or the face's first corner when every edge is cut. `None`
    /// leaves the face to the fallback (§4.3).
    template: Option<(Template, VertexKey)>,
    /// How many of the face's ring edges are input edges — the **true** count.
    /// The flat-corner guard gates the record *decision*, never this value (§4.4).
    cut_count: usize,
}

impl LoopMesh {
    /// Edge-driven, face-aware refinement
    /// ([`SUBDIVIDE_EDGES.md`](../../../../bmesh-guides/operators/SUBDIVIDE_EDGES.md)).
    ///
    /// Splits every edge in `edges` at its midpoint (§3), then re-splits each
    /// face touched by a cut according to how many of its edges were cut (§4):
    /// the quad patterns of §5 and the triangle patterns of §6, in the
    /// standard-subdivide configuration (`use_single_edge` + `use_grid_fill`
    /// on, `STRAIGHT_CUT`). `edges` is a set: its order has no effect, and an edge
    /// listed twice is cut once (§3). A shared interior edge is cut once and its
    /// midpoint shared by both faces, so adjacent re-splits stay crack-free (§2).
    ///
    /// `cuts == 0` is a no-op returning empty slots; `cuts >= 2` runs the
    /// multi-cut path instead — `N` evenly spaced cut verts per edge (§3.3) and
    /// the §9.5 lattice and fan fills.
    ///
    /// `smooth` and `fractal` read the cut edges' endpoint vertex normals as
    /// they are stored (§9.1.1, §9.2.3), so the caller must have refreshed them
    /// (e.g. `mesh_normals_update`): a freshly built mesh stores zero normals,
    /// which leave `smooth` a no-op and drop `fractal` to the `x`/`y` frame
    /// with no normal term (§9.1.1).
    pub fn subdivide_edges(
        &mut self,
        edges: &[EdgeKey],
        params: SubdivideParams,
    ) -> SubdivideResult {
        self.subdivide_edges_at(edges, params, &HashMap::new())
    }

    /// [`Self::subdivide_edges`] with the cut of some edges placed by the caller
    /// (§3.2). A position runs from the edge's first stored end, 0, to its second,
    /// 1, and may lie outside that range: the vert then lies on the edge's line,
    /// beyond the nearer end. The faces re-split as they do for cuts at the middle.
    ///
    /// `positions` is read only at `params.cuts == 1`. An edge without an entry is
    /// cut at its middle, and an entry for an edge that is not cut does nothing.
    ///
    /// An entry changes what the displacement options do, even an entry of 1/2
    /// (§9.0). Without `use_sphere`, `smooth` puts the vert on the edge's first
    /// end. `use_sphere` projects from the position given, and `fractal` samples
    /// its noise there.
    pub fn subdivide_edges_at(
        &mut self,
        edges: &[EdgeKey],
        params: SubdivideParams,
        positions: &HashMap<EdgeKey, f32>,
    ) -> SubdivideResult {
        self.run_operator_refreshing_normals(|mesh| {
            mesh.subdivide_edges_body(edges, params, positions)
        })
    }

    fn subdivide_edges_body(
        &mut self,
        edges: &[EdgeKey],
        params: SubdivideParams,
        positions: &HashMap<EdgeKey, f32>,
    ) -> SubdivideResult {
        if params.cuts == 0 {
            return SubdivideResult::Ran(SubdivideGeom::default());
        }
        let edges: &[EdgeKey] = &in_mesh_order(edges);
        if params.cuts >= 2 {
            return self.subdivide_edges_multicut(edges, params);
        }

        let mut placement = Placement::new(params, self.fractal_offset(&params));

        // §4.3.1 — the flat-corner guard reads the *input* edge directions, so it
        // must be decided before the cuts rewrite them. Its radial walk doubles as
        // the enumeration of the faces a cut edge touches, which pass one consumes,
        // and its cut-edge layer is exactly the one pass one keys on (§4.1).
        let (guard_layer, cut_layer, touched) = self.push_flat_corner_guard(edges);

        // ---- Pass one: the dispatch scan (§4.4) ----
        // Match and record every face *before* any edge is cut, in mesh face
        // order, then stamp the §1 re-split mark on each, in the same order.
        let records = self.dispatch_scan(cut_layer, touched, guard_layer, &params);
        self.pop_edge_op_flag_layer(cut_layer);
        let mut geom = self.push_geom_recorder(guard_layer, &records);

        let cut_vert_layer = self.push_vert_op_flag_layer();

        // ---- Pass two: per-edge midpoint insertion (§3) ----
        // Each input edge is split once, at its middle or where the caller placed
        // the cut (§3.2). The edge_split wrapper does the position lerp and the
        // per-vert / per-edge / per-loop interpolation (§7.2) for us.
        for &edge in edges {
            let [near, far] = self.edge_vert_keys(edge);
            let ends = placement
                .moves_verts()
                .then(|| self.reference_ends(near, far));
            // §9.0 — a cut the caller placed is displaced as if at the first end.
            let (position, displaced_at) = match positions.get(&edge) {
                Some(&position) => (position, 0.0),
                None => (0.5, 0.5),
            };
            let (m, e_new) = self.edge_split(edge, near, position);
            if let Some(ends) = &ends {
                self.place_new_vert(m, displaced_at, ends, &mut placement);
                placement.stage_edge_ends(near, far, ends);
            }
            self.vert_op_flag_set(cut_vert_layer, m, CUT_VERT);
            // §1 — the midpoint and the two edge-halves (`edge` keeps the far end,
            // `e_new` joins the first end to the cut) populate geom_split.
            geom.record_split(self, m, edge, e_new);
        }

        self.apply_placement(&mut placement);

        // ---- Pass three: apply the recorded patterns (§4.4) ----
        // Last-recorded-first. One face's connect can carve another (§7.0.1), so
        // the order is observable in the output mesh, not just in slot ordering.
        let mut longest_strip_rim = 0;
        for record in records.iter().rev() {
            self.resplit_face(
                record,
                cut_vert_layer,
                guard_layer,
                &mut placement,
                &mut geom,
                &mut longest_strip_rim,
            );
        }
        self.apply_placement(&mut placement);

        self.pop_face_op_flag_layer(guard_layer);
        self.pop_vert_op_flag_layer(cut_vert_layer);
        self.pop_edge_op_flag_layer(geom.edge_layer);
        SubdivideResult::Ran(geom.geom)
    }

    /// §9.0 — the ends `a` and `b` of the edge a vert is displaced from, with the
    /// normals stored on them (§9.1.1).
    fn reference_ends(&self, a: VertexKey, b: VertexKey) -> ReferenceEnds {
        ReferenceEnds {
            co_a: self.vertex_position(a),
            co_b: self.vertex_position(b),
            no_a: self.vertex_normal(a),
            no_b: self.vertex_normal(b),
        }
    }

    /// §9.0 — place `vert`, just cut into the edge between `ends` at `t` and still
    /// on its chord. The position is staged; the normal is stored at once, for a
    /// bar of a later fill to read at its end.
    fn place_new_vert(
        &mut self,
        vert: VertexKey,
        t: f32,
        ends: &ReferenceEnds,
        placement: &mut Placement,
    ) {
        placement.stage(vert, self.vertex_position(vert), t, ends);
        let normal = normalize(lerp_two_term(ends.no_a, ends.no_b, t));
        self.set_vertex_normal(vert, normal);
    }

    /// §9.0 — write the staged positions to the mesh together.
    fn apply_placement(&mut self, placement: &mut Placement) {
        for (vert, position) in placement.staged.drain(..) {
            self.set_vertex_position(vert, position);
        }
    }

    /// §9.2.1 — derive the fixed per-operator fractal offset from the seed, by
    /// drawing three floats from the hashed RNG and scaling each by `200.0`. The
    /// RNG is consumed *exactly* here and nowhere else, so the whole pass shares
    /// one offset and a fixed seed is reproducible. `None` when `fractal == 0`,
    /// so the core never advances the RNG.
    fn fractal_offset(&self, params: &SubdivideParams) -> Option<Vec3> {
        if params.fractal == 0.0 {
            return None;
        }
        let mut rng = fractal_noise::SeededRng::new_hashed(params.seed as u32);
        Some(Vec3::new(
            rng.next_float() * 200.0,
            rng.next_float() * 200.0,
            rng.next_float() * 200.0,
        ))
    }

    /// §4.3.1 — the flat-corner guard. Decide, for every face a cut edge
    /// touches, whether its generic two-edge fallback (§7.1) is suppressed:
    /// exactly two of the face's edges are in the input set, those two edges
    /// **share a vertex**, and they are **collinear** there. Such a face is
    /// treated as having no cut edges at all — it is not re-split, contributes
    /// no re-split mark to `geom.out`, and keeps its inserted midpoints as flat
    /// rim corners.
    ///
    /// The verdict is written into the `FLAT_CORNER` bit of a face op-flag
    /// layer, returned for the dispatch to read back and the caller to pop. It is
    /// taken on the *input* geometry, before any cut is inserted, which is what
    /// makes it independent of `cuts` (§9.5.3.5).
    ///
    /// The radial walk that enumerates the guard's candidates is the same walk
    /// the dispatch scan needs (§4.4 pass one: every face a cut edge touches), so
    /// it is done **once** and the deduped candidate set handed back with the
    /// layer — as is the cut-edge layer, which is the very membership test §4.1
    /// keys on. `FACE_SEEN` is the dedupe — a face is reachable from each of its
    /// cut edges — which keeps the enumeration linear in the touched faces rather
    /// than quadratic. The caller pops the cut layer once the scan has read it.
    fn push_flat_corner_guard(
        &mut self,
        edges: &[EdgeKey],
    ) -> (
        crate::op_flags::FaceOpFlagLayer,
        crate::op_flags::EdgeOpFlagLayer,
        Vec<FaceKey>,
    ) {
        let cut_layer = self.push_edge_op_flag_layer();
        for &edge in edges {
            self.edge_op_flag_set(cut_layer, edge, CUT_EDGE);
        }

        let guard_layer = self.push_face_op_flag_layer();
        let mut touched: Vec<FaceKey> = Vec::new();
        for &edge in edges {
            let mut radial = self.radial_loops(edge);
            while let Some(l) = radial.next(self) {
                let face = self.loops.get(l).face;
                if self.face_op_flag_test(guard_layer, face, FACE_SEEN) {
                    continue;
                }
                self.face_op_flag_set(guard_layer, face, FACE_SEEN);
                touched.push(face);
                if let Some([a, b]) = self.face_cut_edge_pair(face, cut_layer) {
                    if self.cut_edges_form_flat_corner(a, b) {
                        self.face_op_flag_set(guard_layer, face, FLAT_CORNER);
                    }
                }
            }
        }

        (guard_layer, cut_layer, touched)
    }

    /// The face's two cut edges (§4.1), or `None` unless it has **exactly** two.
    /// Only the two-cut faces can reach the fallback, so any other count leaves
    /// the guard with nothing to decide.
    fn face_cut_edge_pair(
        &self,
        face: FaceKey,
        cut_layer: crate::op_flags::EdgeOpFlagLayer,
    ) -> Option<[EdgeKey; 2]> {
        let mut cut_edges: SmallVec<[EdgeKey; 2]> = SmallVec::new();
        let mut it = self.face_loops(face);
        while let Some(l) = it.next(self) {
            let edge = self.loops.get(l).edge;
            if edge.is_null() {
                continue;
            }
            if self.edge_op_flag_test(cut_layer, edge, CUT_EDGE) {
                if cut_edges.len() == 2 {
                    return None;
                }
                cut_edges.push(edge);
            }
        }
        (cut_edges.len() == 2).then(|| [cut_edges[0], cut_edges[1]])
    }

    /// True when `a` and `b` share a vertex and are collinear there, to within
    /// the §4.3.1 tolerance. The cosine is taken **unsigned**, so this catches
    /// both the ~180° straight corner (the edges continue each other) and the
    /// ~0° spike (they fold back onto one another).
    fn cut_edges_form_flat_corner(&self, a: EdgeKey, b: EdgeKey) -> bool {
        let [a0, a1] = self.edge_vert_keys(a);
        let [b0, b1] = self.edge_vert_keys(b);
        let shares_vertex = a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1;
        if !shares_vertex {
            return false;
        }
        // Orientation is irrelevant to an unsigned cosine, so the raw edge
        // directions serve without re-rooting them at the shared vertex.
        let u = self.vertex_position(a1) - self.vertex_position(a0);
        let w = self.vertex_position(b1) - self.vertex_position(b0);
        let (u_len, w_len) = (u.length(), w.length());
        if u_len == 0.0 || w_len == 0.0 {
            return false;
        }
        let cos = (u / u_len).dot(w / w_len);
        cos.abs() > 1.0 - FLAT_CORNER_COS_EPS
    }

    /// §4.4 pass one — the dispatch scan. Walks every touched face **in mesh face
    /// order**, *before* any edge is cut, and decides whether the dispatcher records
    /// it; [`Self::push_geom_recorder`] then stamps the §1 re-split mark on each
    /// recorded face, in the same order. The mark means "recorded", not "re-split":
    /// pass three may abandon the template (§7.0.3), drop every one of its connects
    /// (§7.0.2), or find no pattern at all (a one-cut pentagon, §4.3), and the mark
    /// stands regardless. Two things keep it off a cut face: `use_only_quads`, on any
    /// face that is not a quad (§9.3), and the flat-corner guard, on a face no template
    /// claimed.
    ///
    /// The *pattern gates*, `use_single_edge` and `use_grid_fill`, are deliberately
    /// absent here. They decide whether a matched pattern fires in pass three, never
    /// whether the dispatcher records the face: §4.4's record rule reads "a template
    /// matched it, or its guard-adjusted cut count is non-zero", and a gated-off face
    /// still satisfies it. A gate that suppressed the *record* would also suppress the
    /// §1 re-split mark, which is A/B-visible in `geom.out`'s slot cardinalities.
    fn dispatch_scan(
        &mut self,
        cut_layer: crate::op_flags::EdgeOpFlagLayer,
        mut touched: Vec<FaceKey>,
        guard_layer: crate::op_flags::FaceOpFlagLayer,
        params: &SubdivideParams,
    ) -> Vec<FaceRecord> {
        // Mesh face order. The scan order is unobservable in itself — it matters
        // only through pass three's reversal (§4.4) — but the *reversal* is not,
        // so the order it reverses has to be the mesh's own.
        touched.sort_unstable_by_key(|f| f.as_usize());

        let mut records: Vec<FaceRecord> = Vec::with_capacity(touched.len());
        for face in touched {
            // §9.3 — read here, before any cut adds a corner to the face.
            if params.use_only_quads && self.face_len(face) != 4 {
                continue;
            }

            // Which of the face's edges are cut, by position in loop order (§4.1).
            let mut cut_sides: SmallVec<[usize; 4]> = SmallVec::new();
            let mut pre_len = 0usize;
            // A loop's vertex is the tail of the loop's edge, so the loop that carries
            // a cut edge carries the corner before it too.
            let mut before_first_cut: Option<VertexKey> = None;
            // The corner where a run of cut edges starts after an uncut one. The
            // first corner's own edge is not compared with the last: if the run
            // starts there, `before_first_cut` is that corner already.
            let mut run_start: Option<VertexKey> = None;
            let mut previous_is_cut = true;
            let mut it = self.face_loops(face);
            while let Some(l) = it.next(self) {
                let side = pre_len;
                pre_len += 1;
                let loop_ref = self.loops.get(l);
                let (vertex, edge) = (loop_ref.vertex, loop_ref.edge);
                let is_cut = !edge.is_null() && self.edge_op_flag_test(cut_layer, edge, CUT_EDGE);
                if is_cut {
                    before_first_cut.get_or_insert(vertex);
                    cut_sides.push(side);
                    if !previous_is_cut {
                        run_start.get_or_insert(vertex);
                    }
                }
                previous_is_cut = is_cut;
            }
            let Some(before_first_cut) = before_first_cut else {
                continue;
            };

            // §4.3.1 / §4.4 — the guard's zeroed cut count gates the *fallback*
            // record and nothing else. Template matching keys on the cut-edge
            // mask, which the guard never touches, so a guard-hit face that
            // matches a template is recorded, marked, and re-split as usual.
            let template = Self::matching_template(pre_len, &cut_sides, params);
            if template.is_none() && self.face_op_flag_test(guard_layer, face, FLAT_CORNER) {
                continue;
            }

            let anchor = run_start.unwrap_or(before_first_cut);

            // §7.1.5 — nothing about the fallback's dropped-connect verdict may
            // be carried on the record: it is a query against the *live* mesh at
            // apply time, and it is the exact mirror of the §4.3.1 guard beside
            // it, which *must* be decided here because the angle it measures no
            // longer exists later. Each is read where its inputs are still true.
            records.push(FaceRecord {
                face,
                template: template.map(|template| (template, anchor)),
                cut_count: cut_sides.len(),
            });
        }

        records
    }

    /// Open the output slots for pass two: push the recorder's edge layer (the
    /// cut layer has just been popped, so the pool hands its buffer straight
    /// back) and stamp the §1 re-split mark on every recorded face, in scan
    /// order.
    fn push_geom_recorder(
        &mut self,
        guard_layer: crate::op_flags::FaceOpFlagLayer,
        records: &[FaceRecord],
    ) -> GeomRecorder {
        let mut geom = GeomRecorder::new(self.push_edge_op_flag_layer(), guard_layer);
        for record in records {
            geom.record_resplit_face(self, record.face);
        }
        geom
    }

    /// §4.1 — the §5 / §6 / §9.5 template that claims this face, if any. Keyed on the
    /// pre-cut ring's corner count and cut-edge **mask** (for the ambiguous
    /// quad-two-edge row, whether the two cut edges are adjacent, and which corner
    /// strategy is in force). The pattern gates (`use_single_edge`, `use_grid_fill`)
    /// are deliberately not consulted: they decide whether a matched pattern *fires*,
    /// not whether a template claims the face — and hence not whether the dispatcher
    /// records it. The `quad_corner_type` strategy *is* consulted, because it does not
    /// gate a template, it chooses one (and `STRAIGHT_CUT` chooses none, dropping the
    /// row onto the fallback the guard can reach).
    fn matching_template(
        pre_len: usize,
        cut_sides: &[usize],
        params: &SubdivideParams,
    ) -> Option<Template> {
        match (pre_len, cut_sides.len()) {
            (3, 1) => Some(Template::TriOneEdge),
            (3, 3) => Some(Template::TriFill),
            (4, 1) => Some(Template::QuadOneEdge),
            // Sides two apart are opposite. Their verts cannot say so: a quad can visit
            // one twice.
            (4, 2) if cut_sides[1] - cut_sides[0] != 2 => match params.quad_corner_type {
                QuadCornerType::InnerVert => Some(Template::QuadInnerVert),
                QuadCornerType::Path => Some(Template::QuadPath),
                QuadCornerType::Fan => Some(Template::QuadFan),
                QuadCornerType::StraightCut => None,
            },
            (4, 3) => Some(Template::QuadThreeEdges),
            (4, 4) => Some(Template::QuadFill),
            _ => None,
        }
    }

    /// §4.4 pass three — re-split one recorded face, at any cut count.
    fn resplit_face(
        &mut self,
        record: &FaceRecord,
        layer: crate::op_flags::VertOpFlagLayer,
        guard_layer: crate::op_flags::FaceOpFlagLayer,
        placement: &mut Placement,
        geom: &mut GeomRecorder,
        longest_strip_rim: &mut usize,
    ) {
        let params = placement.params;
        let Some((template, anchor)) = record.template else {
            // §4.3 — a template-less face with any other cut count stays one n-gon.
            if record.cut_count == 2 {
                debug_assert!(
                    !self.face_op_flag_test(guard_layer, record.face, FLAT_CORNER),
                    "a guarded template-less face is never recorded (§4.3.1)"
                );
                let cuts = params.cuts as usize;
                self.two_edge_strip(record.face, cuts, layer, longest_strip_rim, geom);
            }
            return;
        };
        // The gates stop the *pattern*, not the record: the face keeps its re-split mark
        // (§4.4) and its rim cut verts.
        let enabled = match template {
            Template::TriOneEdge | Template::QuadOneEdge => params.use_single_edge,
            Template::TriFill | Template::QuadFill => params.use_grid_fill,
            _ => true,
        };
        // §7.0.3 — an earlier face's connects and cuts can have altered this rim. The
        // pattern still runs, on whatever verts are at its positions, unless one of
        // them is missing.
        let cuts = params.cuts as usize;
        if !enabled || self.face_len(record.face) < template.corners_needed(cuts) {
            return;
        }

        let rim = &self.rim_after(record.face, anchor);
        match template {
            Template::TriOneEdge => self.tri_one_edge_fan(rim, cuts),
            Template::TriFill => self.tri_lattice_fill(rim, cuts, layer, placement, geom),
            Template::QuadOneEdge => self.quad_one_edge_fan(rim, cuts),
            Template::QuadInnerVert => {
                self.quad_two_adjacent_inner_vert(rim, cuts, layer, placement, geom)
            }
            Template::QuadPath => self.quad_two_adjacent_path(rim, cuts),
            Template::QuadFan => self.quad_two_adjacent_fan(rim, cuts),
            Template::QuadThreeEdges => self.quad_three_edge_template(rim, cuts),
            Template::QuadFill => self.quad_grid_fill(rim, cuts, layer, placement, geom),
        }
    }

    /// §7.0.3 — the corners of `face` as it is now, numbered as the templates read
    /// them: from the one after `anchor`, or from the face's first corner when
    /// `anchor` is no longer on it.
    fn rim_after(&self, face: FaceKey, anchor: VertexKey) -> SmallVec<[VertexKey; 12]> {
        let mut rim: SmallVec<[VertexKey; 12]> = SmallVec::new();
        let mut it = self.face_loops(face);
        while let Some(l) = it.next(self) {
            rim.push(self.loops.get(l).vertex);
        }
        if let Some(index) = rim.iter().position(|&vert| vert == anchor) {
            rim.rotate_left(index + 1);
        }
        rim
    }

    /// §7.0 — the face a template connect targets: the one with the **fewest
    /// corners** among all faces carrying both endpoints in their loop cycle.
    ///
    /// Within one face's re-split this is exact — as the face is carved up, the
    /// fragment still holding both endpoints is always the smallest that does —
    /// which is what makes each pattern's pair list order-insensitive. Across
    /// faces it is a heuristic: two distinct faces can share two edges and both
    /// carry the pair (manifold-legal, §7.1), and then the smallest simply wins,
    /// with no appeal to which face the template was dispatched for.
    ///
    /// The scan is over the faces around the **first-named** endpoint, in the
    /// vertex face-corner fan order (RADIAL_EDGE_STRUCTURE.md §6.5), and the
    /// comparison is **strict**, so a corner-count tie goes to whichever tied face
    /// the fan yields first. Both halves of that are load-bearing, and the fan
    /// order is not a free choice: it is corner-edge-major / radial-minor, it
    /// yields each corner at the vertex exactly once, and its group sequence starts at
    /// the *first face's* corner edge rather than at the disk-seed edge. A
    /// disk-major walk over every radial loop is a different order — it can
    /// surface a face at the edge it *arrives* on, a position the fan never yields
    /// it at — and the two tie choices produce different meshes (§7.0.1, §7.0.3).
    /// The readings coincide only at a valence-2 hub (a cut midpoint of a manifold
    /// interior edge), so nothing but a valence-≥3 first-named endpoint separates
    /// them — and §5.2.2 / §5.2.3 / §5.4 all name one.
    ///
    /// The scan is also deliberately blind to whether the winner can actually be
    /// split (§7.0.2 decides that, afterwards, and a failure there is terminal for
    /// the connect).
    ///
    /// Returned with the face are the corners at `a` and `b` that the connect joins,
    /// which matters on a face that visits one of them twice (§7.0.2): at `a` the one
    /// the fan met the face by, and at `b` the first in the face's loop order.
    ///
    /// `None` when no face carries both — such a connect is a silent no-op.
    fn smallest_face_with_both(
        &self,
        a: VertexKey,
        b: VertexKey,
    ) -> Option<(FaceKey, LoopKey, LoopKey)> {
        let mut best = None;
        let mut best_corners = usize::MAX;
        let mut fan = self.vert_fan_loops(a);
        while let Some(corner_a) = fan.next(self) {
            let candidate = self.loops.get(corner_a).face;
            let corners = self.face_len(candidate);
            // The O(1) size test comes first so a candidate that cannot beat the
            // incumbent never pays for the membership walk — and so a tie leaves
            // the incumbent standing (first minimum wins).
            if corners >= best_corners {
                continue;
            }
            if let Some(corner_b) = self.face_first_corner_at(candidate, b) {
                best = Some((candidate, corner_a, corner_b));
                best_corners = corners;
            }
        }
        best
    }

    /// §7.0 — lay one template connect. Every pair in the §5 / §6 / §9.5 pattern
    /// lists is laid through here: [`Self::smallest_face_with_both`] (§7.0.1) resolves it
    /// to a carrier and two of its corners, and the carrier is split between them.
    ///
    /// There are exactly **two** ways the connect evaporates, and both are silent
    /// no-ops — no edge, no fragment, no slot entry, no error (§7.0.2):
    ///
    /// - **No carrier.** No face at all holds both endpoints.
    /// - **Unsplittable carrier.** The two corners are neighbours on the fewest-corners
    ///   carrier, so the split would carve off a degenerate 2-gon — the split
    ///   itself refuses (RADIAL_EDGE_STRUCTURE.md §8.3) and its `None` is this
    ///   no-op. Another corner of either endpoint is not tried, and a pair that names
    ///   one vertex twice is refused too. There is **no retry** on the next-smallest
    ///   carrier — selection is adjacency-blind by design (§7.0.1), and a connect dies
    ///   here even when a larger carrier holds the pair on a perfectly good diagonal.
    ///   Re-targeting would lay an edge the operator does not lay.
    ///
    /// The §7.1 two-edge fallback deliberately does **not** use this primitive —
    /// it splits the parent face handle directly, and it substitutes its own,
    /// stricter precondition (a connect whose endpoints any *other* live face
    /// carries is dropped, §7.1.1) for the no-op rules above. That precondition is
    /// **not** checked here: a template connect targeted at a pair two faces both
    /// carry is resolved by the fewest-corners heuristic, which guesses where the
    /// fallback declines.
    fn template_connect(&mut self, a: VertexKey, b: VertexKey) -> Option<(FaceKey, EdgeKey)> {
        let (carrier, corner_a, corner_b) = self.smallest_face_with_both(a, b)?;
        self.face_split_at_corners(carrier, corner_a, corner_b, false)
    }

    /// §7.1 / §9.5.3.3 — **the** generic two-edge strip: the operator's one and
    /// only fallback, for every template-less face with exactly two cut edges, at
    /// every face size and every `cuts`. Its `cuts = 1` instances are the cases
    /// §5.2 (two-opposite quad), §5.2.1 (`STRAIGHT_CUT` two-adjacent quad) and
    /// §6.2 (two-edge triangle) describe — three sightings of this one path, not
    /// three templates.
    ///
    /// The two runs of cut verts are found on the rim as it is now, whatever an earlier
    /// fill did to it ([`Self::strip_run_starts`]). They face each other *antiparallel*
    /// around the rim, so they zip **outside-in** — `a_i` with `b_{N+1-i}` — for `N`
    /// connects that do not cross. No hub, no median tie-break, no odd/even asymmetry
    /// (contrast §9.5.3.1's fan). On an altered rim a pair takes whatever is at its two
    /// positions, an original corner included.
    ///
    /// Every connect is a split of the **parent face handle itself** — the
    /// fallback deliberately does *not* go through the §7.0 fewest-corners
    /// carrier search, which ranges over the whole mesh and would substitute a
    /// neighbour's fragment for the parent (§7.1). `a_i` is issued first, so the parent
    /// keeps the *inner band* (RADIAL_EDGE_STRUCTURE.md §8.3), the side that carries
    /// every remaining pair of an unaltered rim. Swap the two and it keeps the outer
    /// band, where the remaining pairs are not.
    ///
    /// §7.1.1 — each pair carries its own **dropped-connect precondition**: the connect
    /// is laid iff **no face other than this one currently carries both of its endpoints
    /// as corners** ([`Self::another_face_carries_both`]). The `N` queries are
    /// independent, so a per-face boolean is wrong here however it is computed, and so is
    /// sampling one pair and generalising (§7.1.2 / §7.1.3).
    ///
    /// `longest_rim` is the most corners a strip face has had at its turn in this call.
    /// It decides a rim whose first pair reads one position past the end: after a longer
    /// one the other pairs are laid, and otherwise nothing is.
    fn two_edge_strip(
        &mut self,
        face: FaceKey,
        cuts: usize,
        layer: crate::op_flags::VertOpFlagLayer,
        longest_rim: &mut usize,
        geom: &mut GeomRecorder,
    ) {
        let mut rim: SmallVec<[(LoopKey, bool); 12]> = SmallVec::new();
        let mut it = self.face_loops(face);
        while let Some(corner) = it.next(self) {
            let vert = self.loops.get(corner).vertex;
            rim.push((corner, self.vert_op_flag_test(layer, vert, CUT_VERT)));
        }
        let len = rim.len();
        let after_longer_rim = *longest_rim > len;
        *longest_rim = len.max(*longest_rim);

        let (run_a, run_b) = Self::strip_run_starts(&rim, cuts);
        let end_b = run_b + cuts;
        let first_pair = if run_a < len && end_b <= len {
            1
        } else if end_b <= len + 1 && after_longer_rim {
            2
        } else {
            // §7.1 defines no result here.
            return;
        };

        for pair in first_pair..=cuts {
            let (corner_a, _) = rim[(run_a + pair - 1) % len];
            let (corner_b, _) = rim[run_b + cuts - pair];
            let [vert_a, vert_b] = [corner_a, corner_b].map(|corner| self.loop_vertex(corner));

            // §7.1.1 — the query is asked here, of the mesh as it stands: every
            // earlier-applied face of pass three has re-split by now, and its
            // fragments count. §7.1.4 licenses asking it per connect rather than
            // once on arrival.
            if self.another_face_carries_both(face, vert_a, vert_b) {
                continue;
            }

            // Refused when the two corners were neighbours on the rim as found, or are at
            // one vert. Only an altered rim has such neighbours. A pair with a corner that
            // an earlier one took off the parent, or made neighbours, was dropped above,
            // since the piece cut off holds both.
            let split = self.face_split_at_corners(face, corner_a, corner_b, false);
            let Some((_fragment, connect)) = split else {
                debug_assert!(
                    vert_a == vert_b
                        || run_a == run_b
                        || run_a == len
                        || !(0..cuts).all(|i| rim[(run_a + i) % len].1 && rim[(run_b + i) % len].1),
                    "two whole runs give no pair of neighbours"
                );
                continue;
            };
            // §1 rule 3 / §7.1 / §9.5.3.3 Output-slot note: the strip is the
            // one non-grid path that marks a connecting *edge* inner. Its
            // fragment faces are not inner, and the face's re-split mark was
            // stamped once, by the dispatch scan. So a lone two-cut face
            // yields geom_inner.out = {2N verts, N edges, 0 faces}.
            geom.record_inner_edge(self, connect);
        }
    }

    /// §7.1 — where a strip face's two runs of cut verts start on `rim`, which pairs each
    /// corner with whether it is a cut vert. The second is looked for first where it
    /// starts if one corner separates the runs, and a cut vert there is taken even if it
    /// is not the first of its run. On an altered rim it can be the first run again.
    ///
    /// No run starts when every corner is a cut vert, or none is. The first is then given
    /// as one past the end of the rim.
    fn strip_run_starts(rim: &[(LoopKey, bool)], cuts: usize) -> (usize, usize) {
        let len = rim.len();
        let is_cut = |position: usize| rim[position % len].1;
        let starts_run = |position: usize| is_cut(position) && !is_cut(position + len - 1);

        let Some(run_a) = (0..len).find(|&position| starts_run(position)) else {
            return (len, (cuts + usize::from(is_cut(0))) % len);
        };
        let adjacent = run_a + cuts + 1;
        if is_cut(adjacent) {
            return (run_a, adjacent % len);
        }
        let run_b = (adjacent + 1..adjacent + len).find(|&position| starts_run(position));
        (run_a, run_b.map_or(run_a, |position| position % len))
    }

    /// §7.1.1 — the fallback's dropped-connect precondition, taken literally: does
    /// any face **other than** `face` currently carry both `a` and `b` as corners?
    /// Plain corner membership on the **live** mesh — the other face's size,
    /// winding, cut status, and whether it holds the two adjacently are all
    /// irrelevant. Seed the walk from either endpoint; the relation is symmetric.
    ///
    /// It is a query over **verts, not edges**. The tempting reduction — "the
    /// face's two cut edges have a second common face", read off the input topology
    /// in pass one — is **false** (§7.1.2): a cut vert of edge `e` is a corner of
    /// exactly `e`'s radial faces only *before* pass three starts cutting, and a
    /// co-occupying neighbour that has already re-split has scattered the pair
    /// across fragments that hold neither pair whole. From `cuts = 2` up the cut
    /// edges are not even whole edges by the time the fallback runs; the endpoint
    /// verts are the only things that survive the dispatch → apply gap.
    ///
    /// Two faces sharing two edges is manifold-legal (the valence-2 pillow corner),
    /// and when both are fallbacks both of them drop: the rule is deliberately not
    /// a tiebreak, so a pair neither face can claim unambiguously is claimed by
    /// neither. The §7.0 carrier search *does* guess in the same situation — which
    /// is exactly why the fallback must not be routed through it.
    fn another_face_carries_both(&self, face: FaceKey, a: VertexKey, b: VertexKey) -> bool {
        let mut fan = self.vert_fan_loops(a);
        while let Some(corner) = fan.next(self) {
            let candidate = self.loops.get(corner).face;
            if candidate != face && self.face_first_corner_at(candidate, b).is_some() {
                return true;
            }
        }
        false
    }

    /// §9.5.3.6, `INNERVERT` — join each pair of cuts, from the one nearest the
    /// shared corner outward, cut each join at its middle (`c_i`), and chain the
    /// inner verts to the far corner. 1 quad -> `2N + 1` pieces.
    ///
    /// The three corner types are non-grid patterns (§1): no connect and no piece is
    /// inner.
    fn quad_two_adjacent_inner_vert(
        &mut self,
        rim: &[VertexKey],
        cuts: usize,
        layer: crate::op_flags::VertOpFlagLayer,
        placement: &mut Placement,
        geom: &mut GeomRecorder,
    ) {
        let mut nearer_inner: Option<VertexKey> = None;
        for index in (1..=cuts).rev() {
            let (first, second) = Self::corner_cut_pair(rim, cuts, index);
            // §7.0.2 — a refused join leaves no edge to hang the inner vert on, and
            // ends the pattern. It is reachable: a face filled earlier can hold the
            // two cuts as neighbours in a smaller piece.
            let Some((_piece, across)) = self.template_connect(first, second) else {
                return;
            };
            let (inner, _half) = self.edge_split(across, first, 0.5);
            // The split adds a corner to *every* face on the edge, and one of them can
            // be a strip face still waiting: the carrier search is not confined to this
            // quad (§7.0.1).
            self.vert_op_flag_set(layer, inner, CUT_VERT);
            // §9.0 — displaced from the rim verts the edge joins, which the end of
            // pass two has already moved.
            if placement.moves_verts() {
                let ends = self.reference_ends(first, second);
                self.place_new_vert(inner, 0.5, &ends, placement);
            }
            geom.record_inner_vert(inner);

            // §7.0.2 — unlike a join, a refused chain connect or spoke is skipped.
            if let Some(nearer) = nearer_inner {
                self.template_connect(nearer, inner);
            }
            nearer_inner = Some(inner);
        }
        if let Some(farthest) = nearer_inner {
            self.template_connect(farthest, rim[2 * cuts + 2]);
        }
    }

    /// §9.5.3.6, `PATH` — join each pair of cuts, from the one farthest from the
    /// shared corner inward, then cut `v0`→`v2`. 1 quad -> `N + 2` pieces.
    fn quad_two_adjacent_path(&mut self, rim: &[VertexKey], cuts: usize) {
        for index in 1..=cuts {
            let (first, second) = Self::corner_cut_pair(rim, cuts, index);
            self.template_connect(first, second);
        }
        let (v0, v2) = (rim[2 * cuts + 3], rim[2 * cuts + 1]);
        self.template_connect(v0, v2);
    }

    /// §9.5.3.6, `FAN` — spoke every cut to the far corner, a pair at a time, from
    /// the pair farthest from the shared corner inward. 1 quad -> `2N + 1` pieces,
    /// of which one keeps the shared corner.
    fn quad_two_adjacent_fan(&mut self, rim: &[VertexKey], cuts: usize) {
        let v3 = rim[2 * cuts + 2];
        for index in 1..=cuts {
            let (first, second) = Self::corner_cut_pair(rim, cuts, index);
            self.template_connect(first, v3);
            self.template_connect(second, v3);
        }
    }

    /// §9.5.3.6 — `p_i` and the cut it pairs with, `q_{N+1-i}`.
    fn corner_cut_pair(rim: &[VertexKey], cuts: usize, index: usize) -> (VertexKey, VertexKey) {
        (rim[index - 1], rim[2 * cuts + 1 - index])
    }

    // ---- Multi-cut (`cuts >= 2`, §3.3 / §9.5) ----------------------------

    /// Multi-cut driver (§3.3 + §9.5). Inserts `N` evenly-spaced midpoints on
    /// each cut edge (§3.3, crack-free / shared-once on interior edges), then
    /// fills each touched face with its §9.5 lattice: the fully-cut quad
    /// `(N+1)x(N+1)` grid (§9.5.1), the fully-cut triangle lattice (§9.5.2), and
    /// the partial-cut fans (§9.5.3). Passes one and three are the single-cut
    /// path's: `N` scales the *depth* of each pattern, not which pattern fires.
    fn subdivide_edges_multicut(
        &mut self,
        edges: &[EdgeKey],
        params: SubdivideParams,
    ) -> SubdivideResult {
        let cuts = params.cuts;

        let mut placement = Placement::new(params, self.fractal_offset(&params));

        // §9.5.3.5 — the flat-corner guard is `cuts`-independent: it reads the
        // *input* edge directions, so it is taken exactly as at `cuts = 1`,
        // before the cuts rewrite them.
        let (guard_layer, cut_layer, touched) = self.push_flat_corner_guard(edges);

        // ---- Pass one: the dispatch scan (§4.4) ----
        let records = self.dispatch_scan(cut_layer, touched, guard_layer, &params);
        self.pop_edge_op_flag_layer(cut_layer);
        let mut geom = self.push_geom_recorder(guard_layer, &records);

        let cut_vert_layer = self.push_vert_op_flag_layer();

        // Pass two: per-edge N-evenly-spaced split (§3.3). Each input edge is
        // split into N+1 segments by inserting N midpoints at t = i/(N+1). A
        // shared interior edge is cut once, so both incident faces see the same
        // midpoint run — crack-free (§9.5.4).
        for &edge in edges {
            let [near, far] = self.edge_vert_keys(edge);
            let ends = placement
                .moves_verts()
                .then(|| self.reference_ends(near, far));
            let mids = self.edge_split_n(edge, near, cuts);
            if let Some(ends) = &ends {
                for (index, &m) in mids.iter().enumerate() {
                    let t = (index + 1) as f32 / (cuts + 1) as f32;
                    self.place_new_vert(m, t, ends, &mut placement);
                }
                placement.stage_edge_ends(near, far, ends);
            }
            for &m in &mids {
                self.vert_op_flag_set(cut_vert_layer, m, CUT_VERT);
                // §1 — every rim midpoint is both a split vert and an inner vert.
                geom.record_split_vert(m);
            }
            // §1 — the N+1 edge-halves are the segments of the now-subdivided
            // input edge: the consecutive pairs of [near, mids.., far].
            let mut prev = near;
            for &m in &mids {
                if let Some(half) = self.query_edge_exists(prev, m) {
                    geom.push_split_edge(self, half);
                }
                prev = m;
            }
            if let Some(half) = self.query_edge_exists(prev, far) {
                geom.push_split_edge(self, half);
            }
        }

        self.apply_placement(&mut placement);

        // ---- Pass three: apply the recorded §9.5 patterns, last-recorded-first
        // (§4.4 / §7.0.3(a)). ----
        let mut longest_strip_rim = 0;
        for record in records.iter().rev() {
            self.resplit_face(
                record,
                cut_vert_layer,
                guard_layer,
                &mut placement,
                &mut geom,
                &mut longest_strip_rim,
            );
        }
        self.apply_placement(&mut placement);

        self.pop_vert_op_flag_layer(cut_vert_layer);
        self.pop_face_op_flag_layer(guard_layer);
        self.pop_edge_op_flag_layer(geom.edge_layer);
        SubdivideResult::Ran(geom.geom)
    }

    /// Lay one connect of a grid fill and record what it made: the edge and the
    /// new face are both inner (§1). `None` when §7.0.2 refuses the connect, or
    /// when an endpoint is missing because the bar it was to sit on was refused.
    fn connect_fill_nodes(
        &mut self,
        first: Option<VertexKey>,
        second: Option<VertexKey>,
        geom: &mut GeomRecorder,
    ) -> Option<EdgeKey> {
        let (cell, edge) = self.template_connect(first?, second?)?;
        geom.record_inner_face(self, cell);
        geom.record_inner_edge(self, edge);
        Some(edge)
    }

    /// Lay one bar of a grid fill between the ends of `nodes` and cut it once per
    /// slot between them, from the first end (§3.3), filling those slots. A
    /// refused bar leaves them empty and returns false.
    fn lay_fill_bar(
        &mut self,
        nodes: &mut [Option<VertexKey>],
        layer: crate::op_flags::VertOpFlagLayer,
        placement: &mut Placement,
        geom: &mut GeomRecorder,
    ) -> bool {
        let [Some(first), interior @ .., Some(last)] = nodes else {
            return false;
        };
        let Some(bar) = self.connect_fill_nodes(Some(*first), Some(*last), geom) else {
            return false;
        };
        // §9.0 — the ends are rim verts the end of pass two has already moved, and
        // staging keeps each node on the chord until the next cut has read it.
        let ends = placement
            .moves_verts()
            .then(|| self.reference_ends(*first, *last));
        let mut near = *first;
        let cuts = interior.len();
        for (done, slot) in interior.iter_mut().enumerate() {
            let (node, piece) = self.edge_split(bar, near, 1.0 / (cuts - done + 1) as f32);
            // The cut adds a corner to every face on the bar, and one of them can be
            // a strip face still waiting (§7.0.1).
            self.vert_op_flag_set(layer, node, CUT_VERT);
            geom.record_inner_vert(node);
            geom.record_inner_edge(self, piece);
            if let Some(ends) = &ends {
                let t = (done + 1) as f32 / (cuts + 1) as f32;
                self.place_new_vert(node, t, ends, placement);
            }
            *slot = Some(node);
            near = node;
        }
        true
    }

    /// §5.4 / §9.5.1 — fully-cut quad, the `(N+1)x(N+1)` grid, whose `N = 1` case
    /// is the "plus" split.
    ///
    /// The fill is the guide's sequence of connects and edge cuts. Data on the
    /// nodes, the cell that keeps the face's handle and the creation order all
    /// follow from it, so neither the order of the connects nor the order of the
    /// endpoints within one is free.
    fn quad_grid_fill(
        &mut self,
        rim: &[VertexKey],
        cuts: usize,
        layer: crate::op_flags::VertOpFlagLayer,
        placement: &mut Placement,
        geom: &mut GeomRecorder,
    ) {
        // §7.0.3 — only `c0`, which no connect names, can be missing.
        let at = |position: usize| rim.get(position).copied();

        // Node `g[i][j]` is at `i * stride + j`: `i` counts from the side c3-c0
        // to the side c1-c2, `j` from the side c0-c1 to the side c2-c3.
        let span = cuts + 1;
        let stride = cuts + 2;
        let mut nodes: SmallVec<[Option<VertexKey>; 25]> =
            SmallVec::from_elem(None, stride * stride);
        for step in 1..=span {
            nodes[step * stride] = at(step - 1);
            nodes[span * stride + step] = at(cuts + step);
            nodes[(span - step) * stride + span] = at(2 * cuts + 1 + step);
            nodes[span - step] = at(3 * cuts + 2 + step);
        }

        for column in 1..=cuts {
            let start = column * stride;
            // A refused bar only costs the cross edges that name its nodes.
            self.lay_fill_bar(&mut nodes[start..start + stride], layer, placement, geom);
        }

        for column in 1..=span {
            for row in 1..=cuts {
                let node = column * stride + row;
                self.connect_fill_nodes(nodes[node], nodes[node - stride], geom);
            }
        }
    }

    /// §6.3 / §9.5.2 — fully-cut triangle, the `(N+1)^2`-cell lattice, whose
    /// `N = 1` case is the 1-to-4 split. Laid as the guide's sequence of
    /// connects and edge cuts (see [`Self::quad_grid_fill`]).
    fn tri_lattice_fill(
        &mut self,
        rim: &[VertexKey],
        cuts: usize,
        layer: crate::op_flags::VertOpFlagLayer,
        placement: &mut Placement,
        geom: &mut GeomRecorder,
    ) {
        let at = |position: usize| rim.get(position).copied();

        // Node `t[i][j]` is at `row_start(i) + j`: row 0 is c2, row `N + 1` the
        // side c0-c1, and `j` counts from the side c2-c0 to the side c1-c2.
        let span = cuts + 1;
        let row_start = |row: usize| row * (row + 1) / 2;
        let mut nodes: SmallVec<[Option<VertexKey>; 15]> =
            SmallVec::from_elem(None, row_start(span + 1));
        for step in 1..=span {
            nodes[row_start(span) + step] = at(step - 1);
            nodes[row_start(span - step) + span - step] = at(cuts + step);
            nodes[row_start(step)] = at(2 * cuts + 1 + step);
        }

        // A refused bar ends the fill, unlike on the quad.
        let all_laid = (1..=cuts).all(|row| {
            let start = row_start(row);
            self.lay_fill_bar(&mut nodes[start..=start + row], layer, placement, geom)
        });

        if !all_laid {
            return;
        }
        for row in 1..=cuts {
            for step in 0..row {
                let near = row_start(row) + step;
                let below = nodes[row_start(row + 1) + step + 1];
                self.connect_fill_nodes(nodes[near], below, geom);
                self.connect_fill_nodes(nodes[near + 1], below, geom);
            }
        }
    }

    /// §9.5.3.1 — one-edge quad fan (the half-split two-hub fan). The single cut
    /// edge `v0->v1` carries the `N` cut verts `m_1..m_N`; each connects to the
    /// hub on its own half of the cut edge — `v3` (the corner adjacent to `v0`)
    /// when `2i <= N + 1`, `v2` (adjacent to `v1`) when `2i >= N + 1`. The two
    /// tests deliberately overlap on the median vert (`2i == N + 1`, which exists
    /// iff `N` is odd), which therefore double-hubs. Fragments are hence
    /// `N + 1 + [N odd]`, not `N + 1`: 3/3/5/5/7 at `N = 1..5`.
    fn quad_one_edge_fan(&mut self, rim: &[VertexKey], cuts: usize) {
        let (v2, v3) = (rim[cuts + 1], rim[cuts + 2]);

        // §9.5.3.1 half-split rule. `position` is 1-based along the run from v0
        // toward v1; the `<=` / `>=` pair is not a partition — it overlaps on the
        // median (2*position == cuts + 1), which lays *both* connects.
        //
        // §1 / §5.1 Output-slot note: the one-edge fan is non-grid — its
        // connecting edges and fragments are *not* inner; only the rim midpoints
        // (recorded in §3) are. The face's re-split mark was stamped by the
        // dispatch scan and does not depend on a spoke having landed.
        for position in 1..=cuts {
            let m = rim[position - 1];
            if 2 * position <= cuts + 1 {
                self.template_connect(m, v3);
            }
            if 2 * position >= cuts + 1 {
                self.template_connect(m, v2);
            }
        }
    }

    /// §5.3 / §9.5.3.4 — three-edge quad, the dedicated template at `cuts = N`.
    /// Naming the uncut edge `{v3, v0}`, the three runs are `a` (on `{v0,v1}`),
    /// `b` (the **middle** run, on `{v1,v2}`, the edge flanked by the other two)
    /// and `c` (on `{v2,v3}`), each in loop order.
    ///
    /// Two passes, both laying ordinary §7.0 connects, first-named vert first:
    ///
    /// - **fanned pass** — each middle-run vert is joined outside-in to a
    ///   *flanking run*, indexed antiparallel: `a_{N+1-j} -> b_j` when
    ///   `2j <= N + 1`, `c_{N+1-j} -> b_j` when `2j >= N + 1`;
    /// - **strip pass** — the two flanking runs zip to each other from the uncut
    ///   edge inward: `a_p -> c_{N+1-p}` for `p = 1 ..= N/2 + 1`, stopping at the
    ///   innermost pair the fanned pass has not already walled off.
    ///
    /// The `<= / >=` pair is not a partition: it overlaps on `2j = N + 1`, the
    /// median of an odd run, which therefore connects into *both* flanking runs.
    /// Hence `connects = N + [N odd] + N/2 + 1` and `fragments = connects + 1`
    /// (4/5/7/8/10 at `N = 1..5`), with the median contributing a triangle at odd
    /// `N` where even `N` has a middle quad.
    ///
    /// This borrows the *shape* of §9.5.3.1's half-split rule — the same
    /// `2*index <= / >= N+1` test, the same median double-connect — but **not its
    /// rule**: the targets here are moving verts of the two flanking runs, not the
    /// quad's far corners. Nothing in this template connects to a corner. Hubbing
    /// on corners instead reproduces the V/E/F table exactly and still lays the
    /// wrong edges, so the fragment set is the only thing that pins it.
    ///
    /// §1 Output-slot note: a template, not a grid fill — its connecting edges and
    /// its fragments are not inner; only the `3N` rim cut verts (recorded in §3)
    /// are, and the face's re-split mark was stamped by the dispatch scan.
    fn quad_three_edge_template(&mut self, rim: &[VertexKey], cuts: usize) {
        let run_a = &rim[..cuts];
        let run_b = &rim[cuts + 1..2 * cuts + 1];
        let run_c = &rim[2 * cuts + 2..3 * cuts + 2];

        // Both arms fire on an odd N's median (2j == N + 1), the a-side connect
        // before the c-side one.
        for j in 1..=cuts {
            let middle = run_b[j - 1];
            if 2 * j <= cuts + 1 {
                self.template_connect(run_a[cuts - j], middle);
            }
            if 2 * j >= cuts + 1 {
                self.template_connect(run_c[cuts - j], middle);
            }
        }

        for p in 1..=(cuts / 2 + 1) {
            self.template_connect(run_a[p - 1], run_c[cuts - p]);
        }
    }

    /// §9.5.3.2 — one-edge triangle fan (single-hub). The apex is the only corner
    /// off the cut edge, so there is no hub choice and no median tie-break: every
    /// one of the `N` cut verts connects to it, giving `N + 1` triangles. This is
    /// the fan whose count genuinely is `N + 1` — unlike the quad's (§9.5.3.1).
    fn tri_one_edge_fan(&mut self, rim: &[VertexKey], cuts: usize) {
        // §1 / §6.1 Output-slot note: the one-edge tri fan is non-grid — its
        // apex-connect edges and fragments are *not* inner; only the rim
        // midpoints (recorded in §3) are. The re-split mark was stamped by the
        // dispatch scan.
        let apex = rim[cuts + 1];
        for &m in &rim[..cuts] {
            self.template_connect(m, apex);
        }
    }
}

/// §9.0 — a vector of this squared length or less has no direction.
const NO_DIRECTION: f32 = 1.0e-35;

/// §9.0 — the ends of the edge a vert is displaced from: an input edge for a rim
/// vert or a corner, a bar for an interior one. Read when the edge is cut.
#[derive(Clone, Copy, Debug)]
struct ReferenceEnds {
    co_a: Vec3,
    co_b: Vec3,
    no_a: Vec3,
    no_b: Vec3,
}

/// §9.0 — the placement routine that `smooth`, `fractal` and `use_sphere` share,
/// and the store its results wait in. Later cuts have to read the unmoved
/// positions, so the driver writes the store to the mesh only at the end of pass
/// two and of pass three.
struct Placement {
    params: SubdivideParams,
    fractal_offset: Option<Vec3>,
    /// In staging order, so the last write to a corner on several cut edges wins
    /// (§9.2.3.3).
    staged: Vec<(VertexKey, Vec3)>,
}

impl Placement {
    fn new(params: SubdivideParams, fractal_offset: Option<Vec3>) -> Self {
        Self {
            params,
            fractal_offset,
            staged: Vec::new(),
        }
    }

    /// When false, new verts also skip §9.0's blended normal. Only an operator that
    /// nests this one and reads their normals before its own refresh could tell;
    /// none does.
    fn moves_verts(&self) -> bool {
        self.params.use_sphere || self.params.smooth != 0.0 || self.fractal_offset.is_some()
    }

    /// Stage the position of a vert whose chord position is `chord`. `fractal`
    /// samples there whichever branch gave the base position (§9.2.6).
    fn stage(&mut self, vert: VertexKey, chord: Vec3, t: f32, ends: &ReferenceEnds) {
        let mut position = if self.params.use_sphere {
            sphere_project(chord, self.params.smooth)
        } else if self.params.smooth != 0.0 {
            ends.smooth_position(t, &self.params)
        } else {
            chord
        };
        if let Some(offset) = self.fractal_offset {
            position = fractal_displace(position, chord, offset, ends, &self.params);
        }
        self.staged.push((vert, position));
    }

    /// Stage both ends of an input edge, after the verts cut into it.
    fn stage_edge_ends(&mut self, a: VertexKey, b: VertexKey, ends: &ReferenceEnds) {
        self.stage(a, ends.co_a, 0.0, ends);
        self.stage(b, ends.co_b, 1.0, ends);
    }
}

impl ReferenceEnds {
    /// The §9.1 position at cut parameter `t`: from the chord position `co_flat`
    /// toward the curved target `co_curved` (§9.1.2) by the assembled `factor`
    /// (§9.1.3).
    ///
    /// Here and in the functions below the order of operations is the guide's:
    /// `fractal` magnifies a last-bit difference (§9.2.5).
    fn smooth_position(&self, t: f32, params: &SubdivideParams) -> Vec3 {
        let co_flat = lerp_two_term(self.co_a, self.co_b, t);
        let co_curved = self.curved_target(t);

        // §9.1.3 — factor = falloff_base · [shell_factor] · smooth.
        let mut factor = params.smooth_falloff.base(t);
        if params.use_smooth_even {
            factor *= shell_factor(self.no_a, self.no_b);
        }
        factor *= params.smooth;

        if factor == 1.0 {
            return co_curved;
        }
        lerp_two_term(co_flat, co_curved, factor)
    }

    /// §9.1.2 — the curved target: the dual-blended circular arc. Two one-sided
    /// arcs are built, each keyed to a *single* endpoint's normal (the far end
    /// honours that same normal's reflection across the chord), then blended at
    /// `t`. Each arc collapses to the straight chord lerp when its keyed normal
    /// coincides with its own reflection (a chord-perpendicular normal — flat),
    /// so a uniformly flat edge returns `co_flat` and `smooth` is a no-op there.
    fn curved_target(&self, t: f32) -> Vec3 {
        // §9.1.2 — the single sign convention `chord_dir = normalize(co_a - co_b)`
        // flows through every reflection and every arc. Coincident ends give a
        // zero direction, whose reflection changes nothing: both arcs are straight.
        let chord_dir = normalize(self.co_a - self.co_b);

        // Start-keyed arc: driven entirely by `no_a`; its own reflection across
        // the chord supplies the far-end normal.
        let reflected_a = reflect(self.no_a, chord_dir);
        let toward_start = if normal_coincides_with_reflection(self.no_a, reflected_a) {
            lerp_two_term(self.co_a, self.co_b, t)
        } else {
            arc_point(self.co_a, self.no_a, self.co_b, reflected_a, chord_dir, t)
        };

        // End-keyed arc: driven entirely by `no_b`.
        let reflected_b = reflect(self.no_b, chord_dir);
        let toward_end = if normal_coincides_with_reflection(self.no_b, reflected_b) {
            lerp_two_term(self.co_a, self.co_b, t)
        } else {
            arc_point(self.co_a, reflected_b, self.co_b, self.no_b, chord_dir, t)
        };

        lerp_two_term(toward_start, toward_end, t)
    }
}

/// §9.4.1 — keep a chord position's direction from the origin and set its distance
/// to `radius`. A position at the origin has no direction and stays there.
fn sphere_project(co_chord: Vec3, radius: f32) -> Vec3 {
    if co_chord.length_squared() <= NO_DIRECTION {
        return Vec3::ZERO;
    }
    co_chord * (radius / co_chord.length())
}

/// §9.2.3 — add the fractal displacement of a vert to its `base` position. The
/// noise is sampled at its `chord` position; `offset` is the §9.2.1 per-operator
/// constant. A pure function — no mesh access.
fn fractal_displace(
    base: Vec3,
    chord: Vec3,
    offset: Vec3,
    ends: &ReferenceEnds,
    params: &SubdivideParams,
) -> Vec3 {
    // 1. Magnitude scales with the distance between the ends (§9.2.3 step 1).
    let fac = params.fractal * (ends.co_a - ends.co_b).length();

    // 2. Sample point: shift by the per-operator offset, scale by the fixed
    //    frequency constant 10.0 (§9.2.3 step 2).
    let sample = (chord + offset) * 10.0;

    // 3. Three decorrelated turbulence components, each recentred to ±0.5 and
    //    scaled by `fac`. The three coordinate orderings are load-bearing
    //    (§9.2.3 step 3): (x,y,z), (y,x,z), (y,z,x).
    let t0 = fractal_noise::turbulence(sample.x, sample.y, sample.z) - 0.5;
    let t1 = fractal_noise::turbulence(sample.y, sample.x, sample.z) - 0.5;
    let t2 = fractal_noise::turbulence(sample.y, sample.z, sample.x) - 0.5;
    let tvec = Vec3::new(fac * t0, fac * t1, fac * t2);

    // 4. Apply along the frame derived from the plain (un-renormalised) average
    //    endpoint normal plus the §9.2.3.4 closed-form tangents (§9.2.3 step 4).
    //    `along_normal` attenuates *only* the two tangential components (§9.2.4).
    let normal = 0.5 * (ends.no_a + ends.no_b);
    let (base1, base2) = tangent_frame(normal);
    let tangential = 1.0 - params.along_normal;

    base + normal * tvec.x + base1 * (tvec.y * tangential) + base2 * (tvec.z * tangential)
}

/// §9.2.3.4 — the closed-form tangent frame of the (un-renormalised) averaged
/// endpoint `normal = (nx, ny, nz)`. Returns `(base1, base2)` where `base1` is
/// the **unit** in-plane perpendicular to `normal`'s xy-projection and `base2`
/// is `normal × base1`, whose length equals `|normal|` (it is **not**
/// re-normalised — that length attenuates the third displacement component on a
/// non-flat edge exactly as the normal component is attenuated).
///
/// Anchored on the squared length of the xy-projection `f = nx² + ny²`. When the
/// projection vanishes (`normal` along ±z, `f ≤ f32::EPSILON`) the frame falls
/// back to the axis-aligned pair `base1 = (±1, 0, 0)` (x-sign from `nz`),
/// `base2 = (0, 1, 0)`.
fn tangent_frame(normal: Vec3) -> (Vec3, Vec3) {
    let (nx, ny, nz) = (normal.x, normal.y, normal.z);
    let xy_proj_sq = nx * nx + ny * ny;

    if xy_proj_sq > f32::EPSILON {
        let inv_xy_len = 1.0 / xy_proj_sq.sqrt();
        // Unit in-plane perpendicular to the xy-projection (`z = 0`).
        let base1 = Vec3::new(ny * inv_xy_len, -nx * inv_xy_len, 0.0);
        // `normal × base1`, computed from the finished `base1`; length is |normal|.
        let base2 = Vec3::new(-nz * base1.y, nz * base1.x, nx * base1.y - ny * base1.x);
        (base1, base2)
    } else {
        // Projection vanishes: `normal` points (nearly) along ±z.
        let base1 = Vec3::new(if nz < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0);
        let base2 = Vec3::new(0.0, 1.0, 0.0);
        (base1, base2)
    }
}

/// Reflect `n` across the plane whose normal is `dir` (a unit chord direction):
/// `n − dir·(2·(n·dir))`. Used by §9.1.2 to build each one-sided arc's far-end
/// normal.
fn reflect(n: Vec3, dir: Vec3) -> Vec3 {
    n - dir * (2.0 * n.dot(dir))
}

/// §9.1.2 degeneracy guard: a (unit) normal coincides with its reflection when
/// it already lies in the chord-perpendicular plane — reflecting changes
/// nothing, so the arc has no bow on that side and collapses to the chord. The
/// test is a squared-distance threshold of `1e-5` between the normal and its
/// reflection.
fn normal_coincides_with_reflection(normal: Vec3, reflected: Vec3) -> bool {
    (normal - reflected).length_squared() < 1.0e-5
}

/// §9.1.2 — a point on the single circular arc at parameter `t`. The arc passes
/// through `start` and `end` and meets the surface tangentially at each end: its
/// radius there runs along that end's respected normal. Where no arc exists the
/// point is on the straight chord.
fn arc_point(
    start: Vec3,
    normal_at_start: Vec3,
    end: Vec3,
    normal_at_end: Vec3,
    chord_dir: Vec3,
    t: f32,
) -> Vec3 {
    // Arc plane: perpendicular to the chord and to the shared "up". The average
    // here is one endpoint's normal with that same normal's reflection (per the
    // dual-blend caller), so it is exactly the chord-perpendicular part of that
    // one endpoint's normal.
    let average_normal = normalize(normal_at_start + normal_at_end);
    let arc_plane_normal = average_normal.cross(chord_dir);
    if arc_plane_normal.length() == 0.0 {
        return lerp_two_term(start, end, t);
    }
    let arc_plane_normal = normalize(arc_plane_normal);

    let Some(arc_center) = intersect_three_planes(
        (start, arc_plane_normal.cross(normal_at_start)),
        (end, arc_plane_normal.cross(normal_at_end)),
        (end, arc_plane_normal),
    ) else {
        return lerp_two_term(start, end, t);
    };

    let radius_vec_start = start - arc_center;
    let radius_vec_end = end - arc_center;
    match sweep_direction(normalize(radius_vec_start), normalize(radius_vec_end), t) {
        Some(direction) => {
            let radius = (1.0 - t) * radius_vec_start.length() + t * radius_vec_end.length();
            arc_center + direction * radius
        }
        None => lerp_two_term(start, end, t),
    }
}

/// Intersect three planes, each given as `(point_on_plane, plane_normal)`, or
/// `None` when they have no single common point. The determinant is tested for
/// exactly zero, without a tolerance (§9.1.2).
fn intersect_three_planes(
    (point_p, p): (Vec3, Vec3),
    (point_q, q): (Vec3, Vec3),
    (point_r, r): (Vec3, Vec3),
) -> Option<Vec3> {
    let offset_p = -p.dot(point_p);
    let offset_q = -q.dot(point_q);
    let offset_r = -r.dot(point_r);
    let determinant = p.x * (q.y * r.z - q.z * r.y) - q.x * (p.y * r.z - p.z * r.y)
        + r.x * (p.y * q.z - p.z * q.y);
    if determinant == 0.0 {
        return None;
    }
    let numerator = r.cross(q) * offset_p + p.cross(r) * offset_q + q.cross(p) * offset_r;
    Some(numerator * (1.0 / determinant))
}

/// §9.1.2 — the direction at `t` on the sweep between two unit radius vectors, not
/// renormalised. A small arc takes the linear weights, which lay it straight.
/// `None` when the two are diametrically opposite.
fn sweep_direction(from: Vec3, to: Vec3, t: f32) -> Option<Vec3> {
    let cosine = from.dot(to);
    if cosine < -1.0 + f32::EPSILON {
        return None;
    }
    let (w_from, w_to) = if cosine.abs() < 1.0 - 1.0e-4 {
        let angle = cosine.acos();
        let sin_angle = angle.sin();
        (
            ((1.0 - t) * angle).sin() / sin_angle,
            (t * angle).sin() / sin_angle,
        )
    } else {
        (1.0 - t, t)
    };
    Some(from * w_from + to * w_to)
}

/// §9.1.3 step 2 shell factor: `1 / cos(half-angle between na and nb)`. `1.0`
/// for parallel normals (a flat edge — `use_smooth_even` is a no-op there),
/// growing as the normals diverge so the bulge keeps a consistent *height*.
fn shell_factor(na: Vec3, nb: Vec3) -> f32 {
    let cosine = na.dot(normalize(na + nb)).abs();
    if cosine < 1.0e-8 {
        1.0
    } else {
        1.0 / cosine
    }
}

/// `v` times the reciprocal of its length, or zero for a vector too short to have
/// a direction (§9.0).
fn normalize(v: Vec3) -> Vec3 {
    if v.length_squared() <= NO_DIRECTION {
        return Vec3::ZERO;
    }
    v * (1.0 / v.length())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use glam::{DVec3, Vec3};

    use super::*;
    use crate::loopmesh::test_support::{
        create_face_from_verts, create_face_with_own_edges, OpposedTriangles,
    };

    /// A flat 2×2 quad in `z = 0`, its normals refreshed as a caller leaves
    /// them: `smooth` and `fractal` read the stored vertex normals.
    fn unit_quad(mesh: &mut LoopMesh) -> FaceKey {
        let face = create_face_from_verts(
            mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(2.0, 2.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ],
        );
        mesh.mesh_normals_update();
        face
    }

    fn unit_tri(mesh: &mut LoopMesh) -> FaceKey {
        create_face_from_verts(
            mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ],
        )
    }

    fn counts(mesh: &LoopMesh) -> (usize, usize, usize) {
        (mesh.vertex_count(), mesh.edge_count(), mesh.face_count())
    }

    /// The actual re-split *fragment* faces in the mesh. §1's `geom.out.faces`
    /// reports only the one re-split-marked original per re-split face (not the
    /// fragments), so a test that checks fragment shapes must walk the topology.
    /// These fixtures start from a single isolated face, so after the op every
    /// face in the mesh is one of that face's fragments.
    fn resplit_fragments(mesh: &LoopMesh, _geom: &SubdivideGeom) -> Vec<FaceKey> {
        mesh.face_keys()
    }

    /// §7.0 / §7.1 — a quad `(a, b, c, d)` and a pentagon `(a, b, c, e, f)`
    /// sharing **two** edges (`{a,b}` and `{b,c}`), closing around the valence-2
    /// vertex `b` like the corner of a pillow. Edge- and vertex-manifold, and the
    /// one shape where a template connect's endpoint pair is carried by a face
    /// *other* than the one the template was dispatched for. Returns
    /// `(mesh, [a, b, c, d, e, f], e_ab, e_bc)`.
    fn quad_pentagon_shared_two_edges() -> (LoopMesh, [VertexKey; 6], EdgeKey, EdgeKey) {
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let d = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let e = mesh.create_vertex(Vec3::new(1.5, 0.5, 1.0));
        let f = mesh.create_vertex(Vec3::new(-0.5, -0.5, 1.0));

        let e_ab = mesh.create_edge([a, b], EdgeCreateFlags::NONE);
        let e_bc = mesh.create_edge([b, c], EdgeCreateFlags::NONE);
        let e_cd = mesh.create_edge([c, d], EdgeCreateFlags::NONE);
        let e_da = mesh.create_edge([d, a], EdgeCreateFlags::NONE);
        let e_af = mesh.create_edge([a, f], EdgeCreateFlags::NONE);
        let e_fe = mesh.create_edge([f, e], EdgeCreateFlags::NONE);
        let e_ec = mesh.create_edge([e, c], EdgeCreateFlags::NONE);

        mesh.face_create(
            &[a, b, c, d],
            &[e_ab, e_bc, e_cd, e_da],
            FaceCreateFlags::NONE,
        );
        // Wound c -> b -> a so both shared edges are traversed opposite to the
        // quad, keeping every radial cycle at length 2.
        mesh.face_create(
            &[c, b, a, f, e],
            &[e_bc, e_ab, e_af, e_fe, e_ec],
            FaceCreateFlags::NONE,
        );
        (mesh, [a, b, c, d, e, f], e_ab, e_bc)
    }

    /// §7.0 / §7.1 — a quad `(a, b, c, d)` and a triangle `(a, b, c)` sharing
    /// **two** edges (`{a,b}` and `{b,c}`). Like the pillow above, but the
    /// neighbour is *strictly smaller* than the parent on both sides, so the
    /// fewest-corners rule would pull each face's shared-corner cut into the
    /// other one — which is exactly what the §7.1 fallback rows must not do.
    /// Returns `(mesh, [a, b, c, d], e_ab, e_bc)`.
    fn quad_triangle_shared_two_edges() -> (LoopMesh, [VertexKey; 4], EdgeKey, EdgeKey) {
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let d = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));

        let e_ab = mesh.create_edge([a, b], EdgeCreateFlags::NONE);
        let e_bc = mesh.create_edge([b, c], EdgeCreateFlags::NONE);
        let e_cd = mesh.create_edge([c, d], EdgeCreateFlags::NONE);
        let e_da = mesh.create_edge([d, a], EdgeCreateFlags::NONE);
        let e_ca = mesh.create_edge([c, a], EdgeCreateFlags::NONE);

        mesh.face_create(
            &[a, b, c, d],
            &[e_ab, e_bc, e_cd, e_da],
            FaceCreateFlags::NONE,
        );
        // Wound c -> b -> a so both shared edges are traversed opposite to the
        // quad, keeping every radial cycle at length 2.
        mesh.face_create(&[c, b, a], &[e_bc, e_ab, e_ca], FaceCreateFlags::NONE);
        (mesh, [a, b, c, d], e_ab, e_bc)
    }

    /// The same pillow, built in the **other face order**: the triangle is face 0
    /// and the quad face 1. Identical geometry, identical winding, identical
    /// shared edges — only the creation order differs, which (pass three being the
    /// reverse of mesh face order, §7.0.3(a)) makes the *quad* apply first and the
    /// *triangle* the pending face whose ring can be carved out from under it.
    /// Returns `(mesh, [a, b, c, d], e_ab, e_bc)`.
    fn triangle_quad_shared_two_edges() -> (LoopMesh, [VertexKey; 4], EdgeKey, EdgeKey) {
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let d = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));

        let e_ab = mesh.create_edge([a, b], EdgeCreateFlags::NONE);
        let e_bc = mesh.create_edge([b, c], EdgeCreateFlags::NONE);
        let e_cd = mesh.create_edge([c, d], EdgeCreateFlags::NONE);
        let e_da = mesh.create_edge([d, a], EdgeCreateFlags::NONE);
        let e_ca = mesh.create_edge([c, a], EdgeCreateFlags::NONE);

        mesh.face_create(&[c, b, a], &[e_bc, e_ab, e_ca], FaceCreateFlags::NONE);
        mesh.face_create(
            &[a, b, c, d],
            &[e_ab, e_bc, e_cd, e_da],
            FaceCreateFlags::NONE,
        );
        (mesh, [a, b, c, d], e_ab, e_bc)
    }

    /// §7.0.2 / §5.4 — a quad `A = (v0, v1, v2, v3)` (face 0) and a second quad
    /// `B = (v0, v1, v3, v2)` (face 1) over the **same four verts**, sharing
    /// exactly the two edges `{v0,v1}` and `{v2,v3}` — which are *opposite* in
    /// both rings — and joining them the other way round through two private
    /// edges of its own. Edge-manifold throughout (every radial cycle is 2).
    ///
    /// The shape exists to give a §5.4 grid fill a neighbour that lays a **direct**
    /// `m01 - m23` chord: `B`'s two cut edges are opposite, so it takes the §5.2
    /// loop-cut fallback and splits itself along exactly the pair `A`'s bar will
    /// nominate — leaving two 4-ring fragments that hold that pair *adjacent*.
    /// Returns `(mesh, [v0, v1, v2, v3])`.
    fn quad_quad_shared_two_opposite_edges() -> (LoopMesh, [VertexKey; 4]) {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(2.0, 2.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 2.0, 0.0));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e13 = mesh.create_edge([v1, v3], EdgeCreateFlags::NONE);
        let e20 = mesh.create_edge([v2, v0], EdgeCreateFlags::NONE);

        mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        mesh.face_create(
            &[v0, v1, v3, v2],
            &[e01, e13, e23, e20],
            FaceCreateFlags::NONE,
        );
        (mesh, [v0, v1, v2, v3])
    }

    /// §7.0.3 — the same pillow corner with a **quad** in place of the triangle,
    /// so the two faces have *equal* corner counts and a template connect they
    /// both carry falls to the tie-break. `A = (v0, v1, v2, v3)` is face 0,
    /// `B = (v1, v0, v4, v2)` face 1; they share `{v0,v1}` and `{v1,v2}`, and `v1`
    /// is an interior vertex of valence 2. Returns `(mesh, [v0..v4], e01)`.
    fn quad_quad_shared_two_edges() -> (LoopMesh, [VertexKey; 5], EdgeKey) {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(0.2, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(0.0, -1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(-1.0, 0.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e04 = mesh.create_edge([v0, v4], EdgeCreateFlags::NONE);
        let e42 = mesh.create_edge([v4, v2], EdgeCreateFlags::NONE);

        mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        // Wound v1 -> v0 so both shared edges are traversed opposite to A's,
        // keeping every radial cycle at length 2.
        mesh.face_create(
            &[v1, v0, v4, v2],
            &[e01, e04, e42, e12],
            FaceCreateFlags::NONE,
        );
        (mesh, [v0, v1, v2, v3, v4], e01)
    }

    /// A dihedral fold of two quads hinged about the edge `{v1, v2}` (§9.1.5).
    /// Quad A lies flat in `z = 0`; quad B folds up by `angle` about the hinge.
    /// The hinge verts `v1`/`v2` get bisector normals (divergent from the flat
    /// face normal), so the edge `{v0, v1}` — flat endpoint `v0`, hinge endpoint
    /// `v1` — has the divergent endpoint normals §9.1 needs to bow a midpoint
    /// off the chord. Normals are refreshed. Returns
    /// `(mesh, [v0,v1,v2,v3,v4,v5], e01)`.
    fn folded_two_quads(angle: f32) -> (LoopMesh, [VertexKey; 6], EdgeKey) {
        let mut mesh = LoopMesh::new();
        let (c, s) = (angle.cos(), angle.sin());
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        // Quad B folds about the hinge {v1, v2} (the y-axis line at x = 1).
        let v4 = mesh.create_vertex(Vec3::new(1.0 + c, 0.0, s));
        let v5 = mesh.create_vertex(Vec3::new(1.0 + c, 1.0, s));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
        let e45 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
        let e52 = mesh.create_edge([v5, v2], EdgeCreateFlags::NONE);

        mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        mesh.face_create(
            &[v1, v4, v5, v2],
            &[e14, e45, e52, e12],
            FaceCreateFlags::NONE,
        );
        mesh.mesh_normals_update();
        (mesh, [v0, v1, v2, v3, v4, v5], e01)
    }

    fn midpoint_pos_after_cut(mesh: &LoopMesh, geom: &SubdivideGeom) -> Vec3 {
        // The single cut edge inserts exactly one midpoint; it is the first
        // vert recorded in geom.verts (§3 phase one runs before the re-split).
        mesh.vertex_position(geom.verts[0])
    }

    #[test]
    fn quad_single_edge_three_fragments() {
        // §5.1 — V 4->5, E 4->7, 1 quad -> 3 faces.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default());
        assert!(matches!(res, SubdivideResult::Ran(_)));

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (5, 7, 3), "quad one-cut deltas");
    }

    #[test]
    fn quad_all_four_edges_plus_split() {
        // §5.4 — V 4->9 (4 rim mids + 1 centre), E 4->12, 1 quad -> 4 quads.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let edges: Vec<_> = (0..4)
            .map(|i| mesh.query_edge_exists(fv[i], fv[(i + 1) % 4]).unwrap())
            .collect();

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (9, 12, 4), "quad four-cut deltas");

        // The centre vert lands at the quad centroid (1, 1, 0).
        let centre = *geom.verts.last().unwrap();
        assert!(
            mesh.vertex_position(centre)
                .distance(Vec3::new(1.0, 1.0, 0.0))
                < 1e-5,
            "centre vert at centroid"
        );
        // Every resulting face is a quad.
        for f in &geom.faces {
            assert_eq!(mesh.face_len(*f), 4, "plus-split yields quads");
        }
    }

    #[test]
    fn tri_single_edge_two_tris() {
        // §6.1 — V 3->4, E 3->5, 1 tri -> 2 tris.
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        mesh.subdivide_edges(&[e01], SubdivideParams::default());

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (4, 5, 2), "tri one-cut deltas");
    }

    #[test]
    fn tri_three_edges_one_to_four() {
        // §6.3 — V 3->6, E 3->9, 1 tri -> 4 tris.
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let edges: Vec<_> = (0..3)
            .map(|i| mesh.query_edge_exists(fv[i], fv[(i + 1) % 3]).unwrap())
            .collect();

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (6, 9, 4), "tri three-cut deltas");
        for f in &geom.faces {
            assert_eq!(mesh.face_len(*f), 3, "1-to-4 yields triangles");
        }
    }

    #[test]
    fn shared_edge_crack_free() {
        // §2 / §4 — two quads sharing edge {v1,v2}; cut the shared edge only.
        // The midpoint is created once (V 6->7), each quad re-splits via §5.1
        // into 3 fragments (2 faces -> 6), and they stay welded across the
        // shared midpoint. Edge delta: 7 -> 12 (one halved shared edge +1, and
        // 2 interior connects per quad = +4).
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v5 = mesh.create_vertex(Vec3::new(2.0, 1.0, 0.0));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
        let e45 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
        let e52 = mesh.create_edge([v5, v2], EdgeCreateFlags::NONE);

        mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        mesh.face_create(
            &[v1, v4, v5, v2],
            &[e14, e45, e52, e12],
            FaceCreateFlags::NONE,
        );

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (6, 7, 2), "starting two-quad fixture");

        mesh.subdivide_edges(&[e12], SubdivideParams::default());

        let (v, e, f) = counts(&mesh);
        assert_eq!(v, 7, "shared midpoint created once");
        assert_eq!(f, 6, "each quad -> 3 fragments");
        assert_eq!(e, 12, "shared halved + 2 interior connects per quad");

        // Crack-free: exactly one vertex sits at the shared-edge midpoint, and
        // it is shared by both fans. Its disk is degree 6: the two halves of the
        // cut shared edge, plus the two §5.1 interior connects each quad draws
        // from the midpoint to its two opposite corners.
        let mid = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(1.0, 0.5, 0.0)) < 1e-5)
            .expect("shared midpoint exists");
        assert_eq!(
            mesh.vertex_disk_count_edges(mid),
            6,
            "shared midpoint welds both quads"
        );
    }

    #[test]
    fn quad_two_opposite_edges_loop_cut() {
        // §5.2 opposite — V 4->6 (2 rim midpoints), E 4->7 (2 halved + 1
        // connecting cut), 1 quad -> 2 quads.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e23 = mesh.query_edge_exists(fv[2], fv[3]).unwrap();

        let res = mesh.subdivide_edges(&[e01, e23], SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (6, 7, 2), "quad opposite two-cut deltas");

        // Both resulting faces are quads (a straight loop cut, no triangles).
        let frags = resplit_fragments(&mesh, &geom);
        assert_eq!(frags.len(), 2, "loop cut yields two fragments");
        for f in &frags {
            assert_eq!(mesh.face_len(*f), 4, "loop cut yields quads");
        }
        // geom.out reports a single re-split mark, not both fragments (§1).
        assert_eq!(geom.faces.len(), 1, "geom.out: one re-split mark");

        // The two rim midpoints land at the edge midpoints, and a connecting
        // edge joins them straight across.
        let m01 = geom.verts[0];
        let m23 = geom.verts[1];
        assert!(
            mesh.vertex_position(m01).distance(Vec3::new(1.0, 0.0, 0.0)) < 1e-5,
            "m01 at midpoint of bottom edge"
        );
        assert!(
            mesh.vertex_position(m23).distance(Vec3::new(1.0, 2.0, 0.0)) < 1e-5,
            "m23 at midpoint of top edge"
        );
        assert!(
            mesh.query_edge_exists(m01, m23).is_some(),
            "connecting cut joins the two opposite midpoints"
        );
    }

    #[test]
    fn quad_two_adjacent_edges_straight_cut() {
        // §5.2.1 adjacent STRAIGHT_CUT (default): the two cut edges share
        // corner v1. After inserting both rim midpoints, a single m01->m12
        // corner cut carves the shared corner off as a triangle and leaves a
        // pentagon. V 4->6 (2 rim midpoints), E 4->7 (2 halved + 1 corner cut),
        // 1 quad -> 2 fragments.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let [v0, v1, v2, _v3] = [fv[0], fv[1], fv[2], fv[3]];
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        let e12 = mesh.query_edge_exists(v1, v2).unwrap();

        let res = mesh.subdivide_edges(&[e01, e12], SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let (v, e, f) = counts(&mesh);
        assert_eq!(
            (v, e, f),
            (6, 7, 2),
            "adjacent two-cut STRAIGHT_CUT: +2V / +3E / +1F"
        );

        // The two rim midpoints land at the cut-edge midpoints.
        let m01 = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(1.0, 0.0, 0.0)) < 1e-5)
            .expect("m01 at bottom-edge midpoint");
        let m12 = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(2.0, 1.0, 0.0)) < 1e-5)
            .expect("m12 at right-edge midpoint");

        // The connecting cut joins the two adjacent-edge midpoints.
        assert!(
            mesh.query_edge_exists(m01, m12).is_some(),
            "connecting cut joins m01 and m12"
        );

        // Exactly one triangle and one pentagon fragment.
        let frags = resplit_fragments(&mesh, &geom);
        let mut lens: Vec<usize> = frags.iter().map(|&f| mesh.face_len(f)).collect();
        lens.sort_unstable();
        assert_eq!(lens, vec![3, 5], "1 triangle + 1 pentagon");

        // The triangle is the shared-corner cut-off {m01, v1, m12}; v1 is on it.
        let tri = frags
            .iter()
            .copied()
            .find(|&f| mesh.face_len(f) == 3)
            .unwrap();
        let tri_verts = mesh.face_vert_keys(tri);
        assert!(
            tri_verts.contains(&v1),
            "triangle holds the shared corner v1"
        );
        assert!(tri_verts.contains(&m01) && tri_verts.contains(&m12));

        // The pentagon does *not* contain the shared corner v1.
        let pent = frags
            .iter()
            .copied()
            .find(|&f| mesh.face_len(f) == 5)
            .unwrap();
        assert!(
            !mesh.face_vert_keys(pent).contains(&v1),
            "pentagon excludes the shared corner v1"
        );
    }

    /// A quad with a **straight** (180°) rim corner at `v1`: `(0,0)`, `(1,0)`,
    /// `(2,0)`, `(1,1)`. The two edges flanking `v1` are collinear, so cutting
    /// both takes the §4.3.1 flat-corner guard's branch.
    fn flat_corner_quad(mesh: &mut LoopMesh) -> FaceKey {
        create_face_from_verts(
            mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
        )
    }

    #[test]
    fn flat_corner_guard_suppresses_two_adjacent_fallback() {
        // §4.3.1 — the two cut edges share the straight corner v1 and are
        // collinear there, so the STRAIGHT_CUT fallback is suppressed: the two
        // midpoints land on the rim (§3) but no corner cut is laid. One
        // flat-cornered hexagon: V 6 / E 6 / F 1, and no re-split mark.
        let mut mesh = LoopMesh::new();
        let face = flat_corner_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let [v0, v1, v2] = [fv[0], fv[1], fv[2]];
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        let e12 = mesh.query_edge_exists(v1, v2).unwrap();

        let res = mesh.subdivide_edges(&[e01, e12], SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        assert_eq!(
            counts(&mesh),
            (6, 6, 1),
            "flat corner: midpoints inserted, face left flat"
        );
        let m01 = find_vert_at(&mesh, Vec3::new(0.5, 0.0, 0.0));
        let m12 = find_vert_at(&mesh, Vec3::new(1.5, 0.0, 0.0));
        assert!(
            mesh.query_edge_exists(m01, m12).is_none(),
            "no connecting cut across the straight corner"
        );
        assert!(
            geom.geom().faces.is_empty(),
            "a guarded face contributes no re-split mark"
        );
    }

    #[test]
    fn flat_corner_guard_does_not_bite_opposite_cut_edges() {
        // §4.3.1 contrast — the same fixture with two *opposite* edges cut. They
        // share no vertex, so the guard cannot apply and the strip fires:
        // V 6 / E 7 / F 2.
        let mut mesh = LoopMesh::new();
        let face = flat_corner_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let [v0, v1, v2, v3] = [fv[0], fv[1], fv[2], fv[3]];
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        let e23 = mesh.query_edge_exists(v2, v3).unwrap();

        let res = mesh.subdivide_edges(&[e01, e23], SubdivideParams::default());
        assert!(matches!(res, SubdivideResult::Ran(_)));
        assert_eq!(
            counts(&mesh),
            (6, 7, 2),
            "opposite cut edges share no vertex: the strip fires"
        );
    }

    #[test]
    fn flat_corner_guard_spares_the_corner_templates() {
        // §4.3.1 — the guard is consulted only on the fallback path. The same
        // flat-cornered quad under INNERVERT matches a template and re-splits
        // normally: V 7 / E 9 / F 3, as on a square quad.
        let mut mesh = LoopMesh::new();
        let face = flat_corner_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

        let res = mesh.subdivide_edges(
            &[e01, e12],
            SubdivideParams::default().quad_corner_type(QuadCornerType::InnerVert),
        );
        assert!(matches!(res, SubdivideResult::Ran(_)));
        assert_eq!(
            counts(&mesh),
            (7, 9, 3),
            "a template row re-splits across a straight corner"
        );
    }

    #[test]
    fn flat_corner_guard_catches_the_spike_corner() {
        // §4.3.1 — the cosine is unsigned, so a ~0° spike corner (the two cut
        // edges folding back onto one another) is guarded exactly like the ~180°
        // straight corner. Here the corner at v1 folds back along the x axis.
        let mut mesh = LoopMesh::new();
        let face = create_face_from_verts(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(0.5, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
        );
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

        let res = mesh.subdivide_edges(&[e01, e12], SubdivideParams::default());
        assert!(matches!(res, SubdivideResult::Ran(_)));
        assert_eq!(
            counts(&mesh),
            (6, 6, 1),
            "spike corner is guarded like the straight corner"
        );
    }

    /// A quad whose corner at `v1` deviates from straight by `off_straight`
    /// radians: `(0,0)`, `(1,0)`, `v1 + (cos θ, sin θ)`, `(1,1)`. At `θ = 0` this
    /// is exactly [`flat_corner_quad`]; the two edges flanking `v1` have an
    /// unsigned cosine of `cos θ`, so `θ` is precisely the guard's input.
    fn near_flat_corner_quad(mesh: &mut LoopMesh, off_straight: f32) -> FaceKey {
        create_face_from_verts(
            mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0 + off_straight.cos(), off_straight.sin(), 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
        )
    }

    /// Cut the two edges flanking the near-straight corner `v1` and report the
    /// post-op counts.
    fn cut_near_flat_corner(off_straight_degrees: f32) -> (usize, usize, usize) {
        let mut mesh = LoopMesh::new();
        let face = near_flat_corner_quad(&mut mesh, off_straight_degrees.to_radians());
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();
        mesh.subdivide_edges(&[e01, e12], SubdivideParams::default());
        counts(&mesh)
    }

    #[test]
    fn flat_corner_guard_tolerance_brackets_half_a_degree() {
        // §4.3.1 — the threshold is |cos θ| > 1 − 5·10⁻⁵, i.e. collinear to
        // within ~0.57°. Bracket it: a corner 0.1° off straight is *inside* the
        // tolerance and guarded (left flat, V 6 / E 6 / F 1); one 5° off is
        // outside it and re-splits through the STRAIGHT_CUT fallback
        // (V 6 / E 7 / F 2). A tolerance wrong by orders of magnitude — or one
        // stated in radians — fails one of the two.
        assert_eq!(
            cut_near_flat_corner(0.1),
            (6, 6, 1),
            "0.1° off straight is within the collinearity tolerance: guarded"
        );
        assert_eq!(
            cut_near_flat_corner(5.0),
            (6, 7, 2),
            "5° off straight is a real corner: the fallback fires"
        );
    }

    #[test]
    fn flat_corner_guard_ignores_a_zero_length_cut_edge() {
        // §4.3.1 — a zero-length cut edge has no direction, so no cosine can be
        // taken and the guard declines to fire (its early return). The face is
        // template-less with two cut edges, so the fallback runs as normal: the
        // corner cut lands and the quad becomes two fragments (V 6 / E 7 / F 2).
        // Here `v1` and `v2` are coincident, so `{v1, v2}` is degenerate.
        let mut mesh = LoopMesh::new();
        let face = create_face_from_verts(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
        );
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

        let res = mesh.subdivide_edges(&[e01, e12], SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        assert_eq!(
            counts(&mesh),
            (6, 7, 2),
            "a degenerate cut edge is not collinear with anything: unguarded"
        );
        assert_eq!(
            geom.geom().faces.len(),
            1,
            "the fallback fired, so the face carries its re-split mark"
        );
    }

    #[test]
    fn flat_corner_guard_is_cuts_independent() {
        // §9.5.3.5 — the guard reads the *input* edge directions, so its verdict
        // is the same at every N: the flat-cornered quad under STRAIGHT_CUT is
        // left un-re-split at `cuts = 2` exactly as at `cuts = 1`. Rim: 4 corners
        // + 2 runs of 2 midpoints = V 8; each cut edge becomes 3 segments, so
        // E 8; the face is never re-split, so F 1 and no re-split mark.
        //
        // An unguarded two-adjacent quad is the strip's: V 8 / E 10 / F 3.
        let mut mesh = LoopMesh::new();
        let face = flat_corner_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

        let res = mesh.subdivide_edges(&[e01, e12], SubdivideParams::default().cuts(2));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        assert_eq!(
            counts(&mesh),
            (8, 8, 1),
            "guarded at cuts = 2, as at cuts = 1"
        );
        assert!(
            geom.geom().faces.is_empty(),
            "a guarded face contributes no re-split mark at any N"
        );
    }

    #[test]
    fn flat_corner_guard_spares_the_multicut_templates() {
        // §4.3.1 / §9.5.3.5 — threading the guard through the multi-cut dispatch
        // must not reach the template rows. The same flat-cornered quad with all
        // four edges cut at `cuts = 2` is a fully-cut face — a template, never
        // guarded — so it grid-fills as usual: a 4x4 lattice, V 16 / E 24 / F 9.
        let mut mesh = LoopMesh::new();
        let face = flat_corner_quad(&mut mesh);
        let edges = mesh.face_edge_keys(face);

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(2));
        assert!(matches!(res, SubdivideResult::Ran(_)));
        assert_eq!(
            counts(&mesh),
            (16, 24, 9),
            "a template row grid-fills across a straight corner at cuts = 2"
        );
    }

    fn find_vert_at(mesh: &LoopMesh, p: Vec3) -> VertexKey {
        mesh.vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(p) < 1e-5)
            .unwrap_or_else(|| panic!("no vert at {p:?}"))
    }

    #[test]
    fn quad_corner_type_default_is_straight_cut() {
        // The setter default and SubdivideParams::default() must agree, leaving
        // the core STRAIGHT_CUT outcome unchanged (1 triangle + 1 pentagon).
        assert_eq!(
            SubdivideParams::default().quad_corner_type,
            QuadCornerType::StraightCut
        );
        let (mut mesh, _, sides) = skew_quad(0);
        let geom = ran(mesh.subdivide_edges(&sides, corner_params(QuadCornerType::StraightCut, 1)));
        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (6, 7, 2), "STRAIGHT_CUT unchanged via setter");
        let frags = resplit_fragments(&mesh, &geom);
        let mut lens: Vec<usize> = frags.iter().map(|&f| mesh.face_len(f)).collect();
        lens.sort_unstable();
        assert_eq!(lens, vec![3, 5], "1 triangle + 1 pentagon");
    }

    #[test]
    fn quad_three_edges_mixed_resplit() {
        // §5.3 — three of four edges cut ({v0,v1},{v1,v2},{v2,v3}); {v3,v0}
        // whole. V 4->7 (3 rim midpoints), E 4->10 (3 halved + 3 connecting
        // cuts), 1 quad -> 4 fragments (3 triangles + 1 quad).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let [v0, v1, v2, v3] = [fv[0], fv[1], fv[2], fv[3]];
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        let e12 = mesh.query_edge_exists(v1, v2).unwrap();
        let e23 = mesh.query_edge_exists(v2, v3).unwrap();

        let res = mesh.subdivide_edges(&[e01, e12, e23], SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (7, 10, 4), "quad three-cut deltas");

        // Fragment shapes: three triangles + one quad.
        let frags = resplit_fragments(&mesh, &geom);
        let mut lens: Vec<usize> = frags.iter().map(|&f| mesh.face_len(f)).collect();
        lens.sort_unstable();
        assert_eq!(lens, vec![3, 3, 3, 4], "3 triangles + 1 quad");

        // The three rim midpoints land at their cut-edge midpoints.
        let m01 = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(1.0, 0.0, 0.0)) < 1e-5)
            .expect("m01");
        let m12 = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(2.0, 1.0, 0.0)) < 1e-5)
            .expect("m12");
        let m23 = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(1.0, 2.0, 0.0)) < 1e-5)
            .expect("m23");

        // The middle midpoint m12 fans to both end midpoints; m01-m23 is the
        // pentagon diagonal. Those three connecting edges exist.
        assert!(
            mesh.query_edge_exists(m12, m01).is_some(),
            "m12-m01 corner cut"
        );
        assert!(
            mesh.query_edge_exists(m12, m23).is_some(),
            "m12-m23 corner cut"
        );
        assert!(
            mesh.query_edge_exists(m01, m23).is_some(),
            "m01-m23 pentagon diagonal"
        );

        // The lone quad fragment is {v0, m01, m23, v3} and holds the two corners
        // of the uncut edge {v3,v0}.
        let quad = frags
            .iter()
            .copied()
            .find(|&f| mesh.face_len(f) == 4)
            .unwrap();
        let qv = mesh.face_vert_keys(quad);
        assert!(
            qv.contains(&v0) && qv.contains(&v3),
            "quad spans the uncut edge"
        );
        assert!(qv.contains(&m01) && qv.contains(&m23));
        assert!(
            !qv.contains(&v1) && !qv.contains(&v2),
            "quad excludes the cut corners"
        );
    }

    #[test]
    fn tri_two_edges_corner_and_quad() {
        // §6.2 — two of three edges cut ({v0,v1},{v1,v2}); {v2,v0} whole. The
        // two cut edges share corner v1. A single m01->m12 cut peels the corner
        // triangle and leaves a quad. V 3->5 (2 rim midpoints), E 3->6 (2 halved
        // + 1 corner cut), 1 tri -> 2 fragments.
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let [v0, v1, v2] = [fv[0], fv[1], fv[2]];
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        let e12 = mesh.query_edge_exists(v1, v2).unwrap();

        let res = mesh.subdivide_edges(&[e01, e12], SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (5, 6, 2), "tri two-cut deltas");

        // Fragment shapes: one triangle + one quad.
        let frags = resplit_fragments(&mesh, &geom);
        let mut lens: Vec<usize> = frags.iter().map(|&f| mesh.face_len(f)).collect();
        lens.sort_unstable();
        assert_eq!(lens, vec![3, 4], "1 triangle + 1 quad");

        let m01 = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(1.0, 0.0, 0.0)) < 1e-5)
            .expect("m01");
        let m12 = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(1.0, 1.0, 0.0)) < 1e-5)
            .expect("m12");
        assert!(
            mesh.query_edge_exists(m01, m12).is_some(),
            "m01-m12 corner cut"
        );

        // The triangle is the cut-off shared corner {m01, v1, m12}; v1 is on it.
        let tri = frags
            .iter()
            .copied()
            .find(|&f| mesh.face_len(f) == 3)
            .unwrap();
        let tv = mesh.face_vert_keys(tri);
        assert!(tv.contains(&v1), "triangle holds the shared corner v1");
        assert!(tv.contains(&m01) && tv.contains(&m12));

        // The quad {v0, m01, m12, v2} excludes the shared corner v1.
        let quad = frags
            .iter()
            .copied()
            .find(|&f| mesh.face_len(f) == 4)
            .unwrap();
        let qv = mesh.face_vert_keys(quad);
        assert!(!qv.contains(&v1), "quad excludes the shared corner v1");
        assert!(qv.contains(&v0) && qv.contains(&v2));
    }

    #[test]
    fn cuts_zero_is_noop() {
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let before = counts(&mesh);
        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().cuts(0));
        assert!(matches!(res, SubdivideResult::Ran(_)));
        assert_eq!(counts(&mesh), before, "cuts = 0 leaves the mesh untouched");
    }

    #[test]
    fn use_single_edge_off_quad_stays_pentagon() {
        // §1 pattern-gating / §9.3 — with use_single_edge off, the §5.1 one-cut
        // quad re-split is suppressed: the midpoint is inserted but not connected
        // into the interior. The quad stays a flat-cornered pentagon.
        // V 4->5, E 4->5, F unchanged (1).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().use_single_edge(false));
        assert!(matches!(res, SubdivideResult::Ran(_)));

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (5, 5, 1), "single-edge quad off: flat 5-gon");
        assert_eq!(mesh.face_len(face), 5, "the face is a flat pentagon");
    }

    #[test]
    fn use_single_edge_off_tri_stays_quad() {
        // §1 pattern-gating / §9.3 — with use_single_edge off, the §6.1 one-cut
        // tri re-split is suppressed. The triangle stays a flat 4-gon.
        // V 3->4, E 3->4, F unchanged (1).
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().use_single_edge(false));
        assert!(matches!(res, SubdivideResult::Ran(_)));

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (4, 4, 1), "single-edge tri off: flat 4-gon");
        assert_eq!(mesh.face_len(face), 4, "the face is a flat 4-gon");
    }

    #[test]
    fn use_grid_fill_off_quad_stays_octagon() {
        // §1 pattern-gating / §9.3 — with use_grid_fill off, the §5.4 all-edges
        // quad plus-split is suppressed: the four rim midpoints are inserted but
        // no inner vert and no spokes. The quad stays a flat 8-gon.
        // V 4->8, E 4->8, F unchanged (1).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let edges: Vec<_> = (0..4)
            .map(|i| mesh.query_edge_exists(fv[i], fv[(i + 1) % 4]).unwrap())
            .collect();

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default().use_grid_fill(false));
        assert!(matches!(res, SubdivideResult::Ran(_)));

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (8, 8, 1), "grid-fill quad off: flat 8-gon");
        assert_eq!(mesh.face_len(face), 8, "the face is a flat 8-gon");
    }

    #[test]
    fn use_grid_fill_off_tri_stays_hexagon() {
        // §1 pattern-gating / §9.3 — with use_grid_fill off, the §6.3 all-edges
        // tri 1-to-4 split is suppressed. The triangle stays a flat 6-gon.
        // V 3->6, E 3->6, F unchanged (1).
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let edges: Vec<_> = (0..3)
            .map(|i| mesh.query_edge_exists(fv[i], fv[(i + 1) % 3]).unwrap())
            .collect();

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default().use_grid_fill(false));
        assert!(matches!(res, SubdivideResult::Ran(_)));

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, e, f), (6, 6, 1), "grid-fill tri off: flat 6-gon");
        assert_eq!(mesh.face_len(face), 6, "the face is a flat 6-gon");
    }

    #[test]
    fn gates_default_on_still_resplit() {
        // The off-case toggles must not change the default: with default params
        // (both gates on), the one-cut quad still re-splits into 3 fragments and
        // the all-edges quad still plus-splits into 4 — confirming the seven core
        // rows stay green. (Spot-check both gate-governed cases.)
        let mut one_cut = LoopMesh::new();
        let f1 = unit_quad(&mut one_cut);
        let fv = one_cut.face_vert_keys(f1);
        let e01 = one_cut.query_edge_exists(fv[0], fv[1]).unwrap();
        one_cut.subdivide_edges(&[e01], SubdivideParams::default());
        assert_eq!(
            counts(&one_cut),
            (5, 7, 3),
            "default one-cut quad re-splits"
        );

        let mut all_cut = LoopMesh::new();
        let f2 = unit_quad(&mut all_cut);
        let fv = all_cut.face_vert_keys(f2);
        let edges: Vec<_> = (0..4)
            .map(|i| all_cut.query_edge_exists(fv[i], fv[(i + 1) % 4]).unwrap())
            .collect();
        all_cut.subdivide_edges(&edges, SubdivideParams::default());
        assert_eq!(
            counts(&all_cut),
            (9, 12, 4),
            "default four-cut quad plus-splits"
        );
    }

    /// Build a quad `{v0,v1,v2,v3}` and a triangle `{v1,v4,v2}` welded across the
    /// shared interior edge `{v1,v2}`. Returns the mesh and the shared edge.
    fn quad_and_tri_shared_edge() -> (LoopMesh, EdgeKey) {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(2.0, 0.5, 0.0));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
        let e42 = mesh.create_edge([v4, v2], EdgeCreateFlags::NONE);

        mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        mesh.face_create(&[v1, v4, v2], &[e14, e42, e12], FaceCreateFlags::NONE);
        (mesh, e12)
    }

    #[test]
    fn use_only_quads_on_skips_shared_triangle() {
        // §9.3 — quad + triangle sharing the cut edge {v1,v2}, gate ON. The §3
        // midpoint is inserted once on the shared edge (V 5->6). The quad
        // re-splits via §5.1 (-> 3 fragments); the triangle is dropped from the
        // dispatch and left flat (its midpoint a 180° rim corner). 2 faces -> 4.
        let (mut mesh, shared) = quad_and_tri_shared_edge();
        assert_eq!(counts(&mesh), (5, 6, 2), "starting quad+tri fixture");

        let geom = match mesh
            .subdivide_edges(&[shared], SubdivideParams::default().use_only_quads(true))
        {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            geom.geom().faces.len(),
            1,
            "gate ON: the scan passes the triangle over, so only the quad is marked"
        );

        let (v, e, f) = counts(&mesh);
        assert_eq!(
            (v, f),
            (6, 4),
            "gate ON: shared midpoint + quad->3, tri flat"
        );

        // The triangle that shared the edge is now a flat 4-gon (midpoint
        // inserted as a rim corner, no interior connection).
        let mid = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(1.0, 0.5, 0.0)) < 1e-5)
            .expect("shared midpoint exists");
        // The non-quad face incident to the midpoint keeps all its original
        // corners plus the new midpoint: a flat 4-gon, not re-split.
        let flat = mesh
            .vert_face_keys(mid)
            .into_iter()
            .find(|&fk| {
                mesh.face_len(fk) == 4 && {
                    // the flat 4-gon is the only midpoint-incident face that is NOT
                    // a quad-fragment: it holds the apex v4 (at x=2).
                    mesh.face_vert_keys(fk)
                        .iter()
                        .any(|&vk| mesh.vertex_position(vk).x > 1.5)
                }
            })
            .expect("flat 4-gon on the triangle side");
        assert_eq!(mesh.face_len(flat), 4, "triangle left flat (4-gon)");
        // edge count is consistent: shared edge halved (+1), quad's two §5.1
        // interior connects (+2). 6 -> 9.
        assert_eq!(e, 9, "gate ON edge delta: shared halved + 2 quad connects");
    }

    #[test]
    fn use_only_quads_off_resplits_shared_triangle() {
        // §9.3 default (gate OFF) — same fixture, same cut. Both faces re-split
        // off the shared midpoint: the quad via §5.1 (-> 3) and the triangle via
        // §6.1 connect-to-apex (-> 2). 2 faces -> 5; the triangle side produces
        // one more fragment than the gate-ON outcome.
        let (mut mesh, shared) = quad_and_tri_shared_edge();

        let res = mesh.subdivide_edges(&[shared], SubdivideParams::default());
        assert!(matches!(res, SubdivideResult::Ran(_)));

        let (v, e, f) = counts(&mesh);
        assert_eq!((v, f), (6, 5), "gate OFF: both faces re-split");
        // shared edge halved (+1), quad's two §5.1 connects (+2), triangle's one
        // §6.1 connect (+1). 6 -> 10.
        assert_eq!(e, 10, "gate OFF edge delta vs gate ON adds the tri connect");

        // The triangle side is re-split: the midpoint connects to the apex v4,
        // so no flat 4-gon remains on that side. The midpoint's disk picks up
        // the §6.1 connect in addition to the two halves + two quad connects.
        let mid = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(1.0, 0.5, 0.0)) < 1e-5)
            .expect("shared midpoint exists");
        let apex = mesh
            .vert_keys()
            .into_iter()
            .find(|&vk| mesh.vertex_position(vk).distance(Vec3::new(2.0, 0.5, 0.0)) < 1e-5)
            .expect("triangle apex v4");
        assert!(
            mesh.query_edge_exists(mid, apex).is_some(),
            "gate OFF: triangle re-splits, midpoint connects to apex"
        );
    }

    /// §9.3: a face the option skips is never recorded, so it has no re-split mark and
    /// is not in `geom.out`. With the option off a pentagon with one cut edge is listed,
    /// though no pattern re-splits it.
    #[test]
    fn use_only_quads_leaves_a_skipped_face_out_of_geom() {
        for other in [&[1, 4, 2][..], &[1, 4, 5, 6, 2]] {
            for (cuts, only_quads) in [(1, true), (2, true), (1, false), (2, false)] {
                let mut mesh = LoopMesh::new();
                let verts = [
                    Vec3::ZERO,
                    Vec3::X,
                    Vec3::new(1.0, 1.0, 0.0),
                    Vec3::Y,
                    Vec3::new(2.0, -0.5, 0.0),
                    Vec3::new(3.0, 0.5, 0.0),
                    Vec3::new(2.0, 1.5, 0.0),
                ]
                .map(|position| mesh.create_vertex(position));
                let [quad, skipped] = [&[0, 1, 2, 3], other].map(|ring| {
                    let ring: Vec<VertexKey> = ring.iter().map(|&index| verts[index]).collect();
                    mesh.face_create_verts(&ring, FaceCreateFlags::NONE)
                });
                let shared = mesh.query_edge_exists(verts[1], verts[2]).unwrap();

                let params = SubdivideParams::default()
                    .cuts(cuts)
                    .use_only_quads(only_quads);
                let geom = ran(mesh.subdivide_edges(&[shared], params));

                let mut want = vec![quad];
                if !only_quads {
                    want.push(skipped);
                }
                let corners = other.len();
                let what = format!("{corners} corners, {cuts} cuts, only quads: {only_quads}");
                assert_eq!(geom.geom().faces, want, "{what}");
            }
        }
    }

    #[test]
    fn use_only_quads_on_passes_quad_only_mesh() {
        // The gate must not change behaviour when every touched face is a quad.
        // A lone quad with one cut edge still re-splits via §5.1 under the gate.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        mesh.subdivide_edges(&[e01], SubdivideParams::default().use_only_quads(true));
        assert_eq!(
            counts(&mesh),
            (5, 7, 3),
            "gate ON, all-quad: quad still re-splits"
        );
    }

    #[test]
    fn use_only_quads_on_lone_triangle_stays_flat() {
        // A lone triangle with one cut edge under the gate keeps its midpoint but
        // is left flat (a 4-gon) — the §6.1 apex connect is skipped. V 3->4,
        // E 3->4, F unchanged (1).
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        mesh.subdivide_edges(&[e01], SubdivideParams::default().use_only_quads(true));
        assert_eq!(counts(&mesh), (4, 4, 1), "gate ON, lone tri: flat 4-gon");
        assert_eq!(mesh.face_len(face), 4, "triangle left flat");
    }

    #[test]
    fn linear_uv_midpoint_is_edge_average() {
        // §7.2 — the per-vert linear blend at the midpoint. Decorate verts with
        // a scalar "u" coordinate and check the midpoint reads the average of
        // its edge endpoints.
        let mut mesh = LoopMesh::new();
        let u = mesh
            .register_vertex_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("u"),
                AttrType::F32,
            ))
            .unwrap();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        // Assign u = x-coordinate of each corner: v0=0, v1=2, v2=2, v3=0.
        for &v in &fv {
            let x = mesh.vertex_position(v).x;
            mesh.vertex_attribs_mut().set_f32(u, v.as_usize(), x);
        }
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!(),
        };
        let m = geom.verts[0];
        // Midpoint of {v0 (u=0), v1 (u=2)} should read u = 1.
        let got = mesh.vertex_attribs().get_f32(u, m.as_usize()).unwrap();
        assert!(
            (got - 1.0).abs() < 1e-5,
            "midpoint u expected 1.0, got {got}"
        );
    }

    // ---- Multi-cut (`cuts >= 2`, §3.3 / §9.5) ----------------------------

    fn quad_all_edges(mesh: &mut LoopMesh, face: FaceKey) -> Vec<EdgeKey> {
        let fv = mesh.face_vert_keys(face);
        (0..4)
            .map(|i| mesh.query_edge_exists(fv[i], fv[(i + 1) % 4]).unwrap())
            .collect()
    }

    fn tri_all_edges(mesh: &mut LoopMesh, face: FaceKey) -> Vec<EdgeKey> {
        let fv = mesh.face_vert_keys(face);
        (0..3)
            .map(|i| mesh.query_edge_exists(fv[i], fv[(i + 1) % 3]).unwrap())
            .collect()
    }

    #[test]
    fn multicut_quad_grid_cuts2() {
        // §9.5.1 — fully-cut quad at cuts = 2 → 3x3 grid. V 16 / E 24 / F 9.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let edges = quad_all_edges(&mut mesh, face);

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(2));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        assert_eq!(counts(&mesh), (16, 24, 9), "quad grid cuts=2 deltas");
        for &f in &geom.faces {
            assert_eq!(mesh.face_len(f), 4, "grid cells are quads");
        }
        // The four interior verts land at the bilinear lattice nodes of the
        // [0,2]^2 quad: (2/3, 2/3), (4/3, 2/3), (2/3, 4/3), (4/3, 4/3).
        for &(x, y) in &[(2.0 / 3.0, 2.0 / 3.0), (4.0 / 3.0, 2.0 / 3.0)] {
            assert!(
                mesh.vert_keys()
                    .into_iter()
                    .any(|vk| mesh.vertex_position(vk).distance(Vec3::new(x, y, 0.0)) < 1e-5),
                "interior lattice vert at ({x}, {y})"
            );
        }
    }

    #[test]
    fn multicut_quad_grid_cuts3() {
        // §9.5.1 — fully-cut quad at cuts = 3 → 4x4 grid. V 25 / E 40 / F 16.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let edges = quad_all_edges(&mut mesh, face);

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(3));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        assert_eq!(counts(&mesh), (25, 40, 16), "quad grid cuts=3 deltas");
        assert_eq!(geom.faces.len(), 16, "16 grid cells");
        for &f in &geom.faces {
            assert_eq!(mesh.face_len(f), 4, "grid cells are quads");
        }
    }

    #[test]
    fn multicut_tri_lattice_cuts2() {
        // §9.5.2 — fully-cut triangle at cuts = 2 → 9 small triangles, one
        // interior vert. V 10 / E 18 / F 9.
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let edges = tri_all_edges(&mut mesh, face);

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(2));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        assert_eq!(counts(&mesh), (10, 18, 9), "tri lattice cuts=2 deltas");
        for &f in &geom.faces {
            assert_eq!(mesh.face_len(f), 3, "lattice cells are triangles");
        }
        // The single interior vert is the barycentric centroid of the tri
        // {(0,0),(2,0),(0,2)} at (1/3, 1/3) weights → (2/3, 2/3).
        let interior: Vec<_> = geom
            .verts
            .iter()
            .copied()
            .filter(|&vk| {
                mesh.vertex_position(vk)
                    .distance(Vec3::new(2.0 / 3.0, 2.0 / 3.0, 0.0))
                    < 1e-5
            })
            .collect();
        assert_eq!(interior.len(), 1, "exactly one interior barycentric vert");
    }

    /// Cut every edge of `face` twice and check what the lattice's nine cells
    /// take from it: each holds its face layers and every flag but selection,
    /// and the cell carrying the re-split mark keeps selection too. The call is
    /// nested in another operator, which reads the cells' stored normals before
    /// the refresh on return replaces them.
    fn assert_lattice_cells_take_source_data(
        mut mesh: LoopMesh,
        face: FaceKey,
        edges: Vec<EdgeKey>,
    ) {
        let copied = ElementFlags::HIDDEN
            | ElementFlags::SMOOTH
            | ElementFlags::TAG0
            | ElementFlags::TAG1
            | ElementFlags::TAG2;
        let layer = mesh
            .register_face_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("group"),
                AttrType::I32,
            ))
            .unwrap();
        mesh.face_attribs_mut().set_i32(layer, face.as_usize(), 42);
        mesh.set_face_material_index(face, 3);
        let stored_normal = Vec3::new(0.0, 0.6, 0.8);
        let source = mesh.faces.get_mut(face);
        source.eflags = copied | ElementFlags::SELECTED;
        source.normal = stored_normal;

        let (geom, nested_normals) = mesh.run_operator_refreshing_normals(|mesh| {
            let geom = match mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(2)) {
                SubdivideResult::Ran(geom) => geom,
                _ => panic!("expected Ran"),
            };
            let cells = mesh.face_keys();
            let normals: Vec<Vec3> = cells.iter().map(|&cell| mesh.face_normal(cell)).collect();
            (geom, normals)
        });
        assert_eq!(
            nested_normals,
            vec![stored_normal; 9],
            "stored normal per cell, before the refresh"
        );

        let inner_cells = geom.geom_inner().faces;
        let marked_cells: Vec<FaceKey> = mesh
            .face_keys()
            .into_iter()
            .filter(|cell| !inner_cells.contains(cell))
            .collect();
        let read = |cells: &[FaceKey]| -> Vec<(ElementFlags, i32, Option<i32>)> {
            cells
                .iter()
                .map(|&cell| {
                    (
                        mesh.face_flags(cell),
                        mesh.face_material_index(cell),
                        mesh.face_attribs().get_i32(layer, cell.as_usize()),
                    )
                })
                .collect()
        };
        assert_eq!(
            (read(&marked_cells), read(inner_cells)),
            (
                vec![(copied | ElementFlags::SELECTED, 3, Some(42))],
                vec![(copied, 3, Some(42)); 8],
            ),
            "(flags, material index, layer value) of the marked cell, then of the inner cells"
        );
    }

    /// §5.4 / §9.5.1: the grid's cells are the pieces of one split face.
    #[test]
    fn multicut_quad_grid_cells_take_source_flags_and_face_layers() {
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let edges = quad_all_edges(&mut mesh, face);
        assert_lattice_cells_take_source_data(mesh, face, edges);
    }

    /// §6.3 / §9.5.2: the same for the triangle lattice.
    #[test]
    fn multicut_tri_lattice_cells_take_source_flags_and_face_layers() {
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let edges = tri_all_edges(&mut mesh, face);
        assert_lattice_cells_take_source_data(mesh, face, edges);
    }

    #[test]
    fn multicut_tri_lattice_cuts3() {
        // §9.5.2 — fully-cut triangle at cuts = 3 → 16 triangles, three
        // interior verts. V 15 / E 30 / F 16.
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let edges = tri_all_edges(&mut mesh, face);

        let res = mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(3));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        assert_eq!(counts(&mesh), (15, 30, 16), "tri lattice cuts=3 deltas");
        assert_eq!(geom.faces.len(), 16, "16 lattice cells");
        for &f in &geom.faces {
            assert_eq!(mesh.face_len(f), 3, "lattice cells are triangles");
        }
    }

    #[test]
    fn multicut_quad_one_edge_fan_cuts2() {
        // §9.5.3 — one-edge quad at cuts = 2 → fan of 3 fragments.
        // V 6 / E 8 / F 3.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().cuts(2));
        assert!(matches!(res, SubdivideResult::Ran(_)));
        assert_eq!(counts(&mesh), (6, 8, 3), "one-edge quad fan cuts=2 deltas");
        // The two midpoints land at t = 1/3 and 2/3 along {v0,v1} = [(0,0),(2,0)].
        for &x in &[2.0 / 3.0, 4.0 / 3.0] {
            assert!(
                mesh.vert_keys()
                    .into_iter()
                    .any(|vk| mesh.vertex_position(vk).distance(Vec3::new(x, 0.0, 0.0)) < 1e-5),
                "rim midpoint at t along the cut edge ({x}, 0)"
            );
        }
    }

    /// Run the §9.5.3.1 fan on a lone quad with only `{v0,v1}` cut, and report
    /// `(V, E, F)`, the sorted fragment-shape multiset, and the run of cut verts
    /// in `v0 -> v1` order alongside the two hubs.
    fn quad_one_edge_fan_at(
        cuts: u32,
    ) -> (
        LoopMesh,
        (usize, usize, usize),
        Vec<usize>,
        Vec<VertexKey>,
        VertexKey,
        VertexKey,
    ) {
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let (v2, v3) = (fv[2], fv[3]);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().cuts(cuts));
        assert!(matches!(res, SubdivideResult::Ran(_)), "cuts={cuts}");

        let n = cuts as usize;
        let run: Vec<VertexKey> = (1..=n)
            .map(|i| {
                let x = 2.0 * i as f32 / (n as f32 + 1.0);
                find_vert_at(&mesh, Vec3::new(x, 0.0, 0.0))
            })
            .collect();
        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        let vef = counts(&mesh);
        (mesh, vef, shapes, run, v2, v3)
    }

    #[test]
    fn multicut_quad_one_edge_fan_half_split_n1_to_n5() {
        // §9.5.3.1 — the fan's fragment count is N + 1 + [N odd] = 2*ceil(N/2)+1,
        // and the middle fragment is a quad exactly when N is even. Counts alone
        // do not discriminate a wrong hub assignment, so the connect edges
        // themselves are pinned below.
        let expected: [((usize, usize, usize), &[usize]); 5] = [
            ((5, 7, 3), &[3, 3, 3]),
            ((6, 8, 3), &[3, 3, 4]),
            ((7, 11, 5), &[3, 3, 3, 3, 3]),
            ((8, 12, 5), &[3, 3, 3, 3, 4]),
            ((9, 15, 7), &[3, 3, 3, 3, 3, 3, 3]),
        ];
        for (index, (want_counts, want_shapes)) in expected.iter().enumerate() {
            let n = index + 1;
            let (mesh, got_counts, got_shapes, run, v2, v3) = quad_one_edge_fan_at(n as u32);
            assert_eq!(got_counts, *want_counts, "V/E/F at cuts={n}");
            assert_eq!(got_shapes, *want_shapes, "fragment shapes at cuts={n}");

            // The half-split rule, edge by edge: m_i hubs on v3 iff 2i <= n+1 and
            // on v2 iff 2i >= n+1 — the median (odd n) doing both.
            for (zero_based, &m) in run.iter().enumerate() {
                let position = zero_based + 1;
                assert_eq!(
                    mesh.query_edge_exists(m, v3).is_some(),
                    2 * position <= n + 1,
                    "cuts={n}: m_{position} -> v3 connect"
                );
                assert_eq!(
                    mesh.query_edge_exists(m, v2).is_some(),
                    2 * position >= n + 1,
                    "cuts={n}: m_{position} -> v2 connect"
                );
            }
        }
    }

    #[test]
    fn multicut_quad_one_edge_fan_odd_median_double_hubs() {
        // §9.5.3.1 at N = 3 — the discriminating row. The median m_2 lays two
        // connects, giving the middle triangle {m_2, v2, v3}; the single-hub
        // reading would give V 7 / E 10 / F 4 and a middle quad instead.
        let (mesh, got_counts, shapes, run, v2, v3) = quad_one_edge_fan_at(3);
        assert_eq!(got_counts, (7, 11, 5), "N=3 fan is 5 fragments, 11 edges");
        assert_eq!(shapes, vec![3, 3, 3, 3, 3], "odd N fans to all triangles");

        let median = run[1];
        assert!(
            mesh.query_edge_exists(median, v3).is_some()
                && mesh.query_edge_exists(median, v2).is_some(),
            "the median cut vert connects to BOTH hubs"
        );
        // ... and the middle triangle {m_2, v2, v3} closes on the uncut rim edge.
        assert!(mesh.query_edge_exists(v3, v2).is_some(), "uncut rim edge");
    }

    #[test]
    fn multicut_quad_one_edge_fan_even_middle_quad() {
        // §9.5.3.1 at N = 4 — no median, so nothing crosses the middle span and
        // the fragment between m_2's and m_3's strokes is left whole as a quad.
        let (mesh, got_counts, shapes, run, v2, v3) = quad_one_edge_fan_at(4);
        assert_eq!(got_counts, (8, 12, 5), "N=4 fan is 5 fragments, 12 edges");
        assert_eq!(shapes, vec![3, 3, 3, 3, 4], "even N leaves a middle quad");
        for (zero_based, &m) in run.iter().enumerate() {
            let hubs_on_v3 = mesh.query_edge_exists(m, v3).is_some();
            let hubs_on_v2 = mesh.query_edge_exists(m, v2).is_some();
            assert!(
                hubs_on_v3 ^ hubs_on_v2,
                "even N: m_{} hubs on exactly one corner",
                zero_based + 1
            );
        }
    }

    /// Run the §9.5.3.4 three-edge quad template on a lone quad with `{v0,v1}`,
    /// `{v1,v2}` and `{v2,v3}` cut (the uncut edge is `{v3,v0}`), and report
    /// `(V, E, F)`, the sorted fragment-shape multiset, the four corners, and the
    /// three cut-vert runs `a` / `b` / `c`, each in loop order.
    #[allow(clippy::type_complexity)]
    fn quad_three_edge_template_at(
        cuts: u32,
    ) -> (
        LoopMesh,
        (usize, usize, usize),
        Vec<usize>,
        [VertexKey; 4],
        [Vec<VertexKey>; 3],
    ) {
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let [v0, v1, v2, v3] = [fv[0], fv[1], fv[2], fv[3]];
        let cut_edges = [
            mesh.query_edge_exists(v0, v1).unwrap(),
            mesh.query_edge_exists(v1, v2).unwrap(),
            mesh.query_edge_exists(v2, v3).unwrap(),
        ];

        let res = mesh.subdivide_edges(&cut_edges, SubdivideParams::default().cuts(cuts));
        assert!(matches!(res, SubdivideResult::Ran(_)), "cuts={cuts}");

        // The quad is [(0,0), (2,0), (2,2), (0,2)], so the runs sit at
        // t = i/(N+1) along each cut edge.
        let n = cuts as usize;
        let at = |i: usize| 2.0 * i as f32 / (n as f32 + 1.0);
        let run_a = (1..=n)
            .map(|i| find_vert_at(&mesh, Vec3::new(at(i), 0.0, 0.0)))
            .collect();
        let run_b = (1..=n)
            .map(|i| find_vert_at(&mesh, Vec3::new(2.0, at(i), 0.0)))
            .collect();
        let run_c = (1..=n)
            .map(|i| find_vert_at(&mesh, Vec3::new(2.0 - at(i), 2.0, 0.0)))
            .collect();

        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        let vef = counts(&mesh);
        (mesh, vef, shapes, [v0, v1, v2, v3], [run_a, run_b, run_c])
    }

    /// The mesh's faces as a sorted multiset of sorted corner-key sets — the pin
    /// that a V/E/F match cannot fake (§9.5.3.4).
    fn fragment_sets(mesh: &LoopMesh) -> Vec<Vec<usize>> {
        let mut fragments: Vec<Vec<usize>> = mesh
            .face_keys()
            .iter()
            .map(|&f| {
                let mut ring: Vec<usize> = mesh
                    .face_vert_keys(f)
                    .iter()
                    .map(|v| v.as_usize())
                    .collect();
                ring.sort_unstable();
                ring
            })
            .collect();
        fragments.sort();
        fragments
    }

    fn expect_fragments(mesh: &LoopMesh, want: &[Vec<VertexKey>]) {
        let mut expected: Vec<Vec<usize>> = want
            .iter()
            .map(|ring| {
                let mut ring: Vec<usize> = ring.iter().map(|v| v.as_usize()).collect();
                ring.sort_unstable();
                ring
            })
            .collect();
        expected.sort();
        assert_eq!(fragment_sets(mesh), expected, "fragment corner sets");
    }

    #[test]
    fn multicut_quad_three_edges_closed_form_n2_to_n5() {
        // §9.5.3.4 — connects = N + [N odd] + N/2 + 1, fragments = connects + 1,
        // V = 4 + 3N, E = 3N + 4 + connects. The shape column alternates: odd N
        // adds the median triangle to the two corner triangles, even N a middle
        // quad, and every other fragment is a quad.
        let expected: [((usize, usize, usize), &[usize]); 4] = [
            ((10, 14, 5), &[3, 3, 4, 4, 4]),
            ((13, 19, 7), &[3, 3, 3, 4, 4, 4, 4]),
            ((16, 23, 8), &[3, 3, 4, 4, 4, 4, 4, 4]),
            ((19, 28, 10), &[3, 3, 3, 4, 4, 4, 4, 4, 4, 4]),
        ];
        for (index, (want_counts, want_shapes)) in expected.iter().enumerate() {
            let n = index + 2;
            let (_mesh, got_counts, got_shapes, _corners, _runs) =
                quad_three_edge_template_at(n as u32);
            assert_eq!(got_counts, *want_counts, "V/E/F at cuts={n}");
            assert_eq!(got_shapes, *want_shapes, "fragment shapes at cuts={n}");
        }
    }

    #[test]
    fn multicut_tri_one_edge_fan_is_single_hub_n3() {
        // §9.5.3.2 — the triangle fan has no hub choice and no median tie-break:
        // N + 1 fragments for every N. V 6 / E 9 / F 4 at N = 3. This is the
        // contrast that must NOT be "fixed" to match the quad's §9.5.3.1 rule.
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let apex = fv[2];
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().cuts(3));
        assert!(matches!(res, SubdivideResult::Ran(_)));
        assert_eq!(counts(&mesh), (6, 9, 4), "tri fan cuts=3 is N+1 fragments");
        for f in mesh.face_keys() {
            assert_eq!(mesh.face_len(f), 3, "tri fan fragments are triangles");
        }
        for i in 1..=3 {
            let m = find_vert_at(&mesh, Vec3::new(2.0 * i as f32 / 4.0, 0.0, 0.0));
            assert!(
                mesh.query_edge_exists(m, apex).is_some(),
                "cut vert {i} spokes to the apex"
            );
        }
    }

    #[test]
    fn multicut_tri_one_edge_fan_cuts2() {
        // §9.5.3 — one-edge triangle at cuts = 2 → fan of 3 triangles.
        // V 5 / E 7 / F 3.
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().cuts(2));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        assert_eq!(counts(&mesh), (5, 7, 3), "one-edge tri fan cuts=2 deltas");
        for &f in &geom.faces {
            assert_eq!(mesh.face_len(f), 3, "fan fragments are triangles");
        }
        // Both midpoints connect to the opposite apex v2 = (0,2).
        let apex = fv[2];
        for &x in &[2.0 / 3.0, 4.0 / 3.0] {
            let m = find_vert_at(&mesh, Vec3::new(x, 0.0, 0.0));
            assert!(
                mesh.query_edge_exists(m, apex).is_some(),
                "midpoint at ({x},0) connects to the apex"
            );
        }
    }

    #[test]
    fn multicut_shared_edge_two_quads_cuts2_crack_free() {
        // §9.5.4 — two quads sharing edge {v1,v2}, that edge cut at cuts = 2.
        // The 2 midpoints are created once and shared by both quads; each quad
        // re-splits off the shared run. V 8 / E 13 / F 6.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v5 = mesh.create_vertex(Vec3::new(2.0, 1.0, 0.0));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
        let e45 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
        let e52 = mesh.create_edge([v5, v2], EdgeCreateFlags::NONE);

        mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        mesh.face_create(
            &[v1, v4, v5, v2],
            &[e14, e45, e52, e12],
            FaceCreateFlags::NONE,
        );
        assert_eq!(counts(&mesh), (6, 7, 2), "starting two-quad fixture");

        mesh.subdivide_edges(&[e12], SubdivideParams::default().cuts(2));
        assert_eq!(
            counts(&mesh),
            (8, 13, 6),
            "shared-edge cuts=2 crack-free deltas"
        );

        // Each shared midpoint sits on the shared edge and welds both quads:
        // its disk has the two halves of the (now thrice-split) shared edge
        // plus one fan connect from each side. Both midpoints are degree 4.
        for &y in &[1.0 / 3.0, 2.0 / 3.0] {
            let m = find_vert_at(&mesh, Vec3::new(1.0, y, 0.0));
            assert_eq!(
                mesh.vertex_disk_count_edges(m),
                4,
                "shared midpoint at (1,{y}) welds both quads (degree 4)"
            );
        }
    }

    #[test]
    fn multicut_use_only_quads_skips_triangle() {
        // §9.3 at multi-cut — quad + triangle sharing the cut edge, gate ON at
        // cuts = 2. The 2 shared midpoints are inserted once; the quad fans, the
        // triangle is left flat.
        let (mut mesh, shared) = quad_and_tri_shared_edge();
        let res = mesh.subdivide_edges(
            &[shared],
            SubdivideParams::default().cuts(2).use_only_quads(true),
        );
        assert!(matches!(res, SubdivideResult::Ran(_)));
        // 5 -> 7 verts (2 shared midpoints), quad -> 3 fans + flat triangle.
        let (v, _e, f) = counts(&mesh);
        assert_eq!(v, 7, "two shared midpoints inserted once");
        assert_eq!(f, 4, "quad fans to 3, triangle left flat (1)");
    }

    // ---- §9.1 smooth displacement ----------------------------------------

    use std::f32::consts::FRAC_PI_3;

    #[test]
    fn smooth_displaces_midpoint_off_chord_on_fold() {
        // §9.1.2 / §9.1.4 — on a 60° fold, cutting the edge {v0, v1} (flat
        // endpoint v0, hinge endpoint v1 with a divergent bisector normal) with
        // smooth = 1.0 pushes the midpoint off the chord. Topology is unchanged
        // (the §9.1.4 invariance): the displacement only moves the inserted vert.
        let (mut mesh, _v, e01) = folded_two_quads(FRAC_PI_3);
        let before = counts(&mesh);

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().smooth(1.0));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        // Same element deltas as a smooth = 0 single-edge quad cut (§9.1.4):
        // the cut quad re-splits into 3, the flat neighbour is untouched.
        let after = counts(&mesh);
        assert_eq!(
            (after.0 - before.0, after.2 - before.2),
            (1, 2),
            "smooth changes positions, not topology (§9.1.4)"
        );

        // The midpoint moved off the chord midpoint (0.5, 0, 0).
        let chord_mid = Vec3::new(0.5, 0.0, 0.0);
        let placed = midpoint_pos_after_cut(&mesh, &geom);
        assert!(
            placed.distance(chord_mid) > 1.0e-4,
            "smooth bows the midpoint off the chord (got {placed:?})"
        );
    }

    #[test]
    fn smooth_zero_keeps_chord_midpoint() {
        // The smooth = 0 contrast: identical fixture, identical topology, but the
        // midpoint stays exactly on the chord (bit-identical to the core path).
        let (mut mesh, _v, e01) = folded_two_quads(FRAC_PI_3);
        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().smooth(0.0));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let placed = midpoint_pos_after_cut(&mesh, &geom);
        assert!(
            placed.distance(Vec3::new(0.5, 0.0, 0.0)) < 1.0e-6,
            "smooth = 0 leaves the midpoint on the chord (got {placed:?})"
        );
    }

    #[test]
    fn smooth_falloff_linear_vs_smooth_overshoot() {
        // §9.1.3 step 1 — at a single centre cut LINEAR pins factor = 1.0
        // (lands on co_curved) while the non-linear SMOOTH curve reaches
        // factor = 2.0 (overshoots co_curved ~2×). The two therefore land the
        // midpoint at distinct positions, with SMOOTH twice as far off the chord
        // as LINEAR along the same bow direction.
        let chord_mid = Vec3::new(0.5, 0.0, 0.0);

        let (mut lin_mesh, _v, e_lin) = folded_two_quads(FRAC_PI_3);
        let lin_geom = match lin_mesh.subdivide_edges(
            &[e_lin],
            SubdivideParams::default()
                .smooth(1.0)
                .smooth_falloff(SmoothFalloff::Linear),
        ) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let lin = midpoint_pos_after_cut(&lin_mesh, &lin_geom);

        let (mut sm_mesh, _v, e_sm) = folded_two_quads(FRAC_PI_3);
        let sm_geom = match sm_mesh.subdivide_edges(
            &[e_sm],
            SubdivideParams::default()
                .smooth(1.0)
                .smooth_falloff(SmoothFalloff::Smooth),
        ) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let sm = midpoint_pos_after_cut(&sm_mesh, &sm_geom);

        let off_lin = lin - chord_mid;
        let off_sm = sm - chord_mid;
        assert!(off_lin.length() > 1.0e-4, "LINEAR still displaces");
        assert!(
            lin.distance(sm) > 1.0e-4,
            "LINEAR and SMOOTH land in different positions at a centre cut"
        );
        // SMOOTH overshoots ~2× along the same direction as LINEAR.
        assert!(
            (off_sm.length() / off_lin.length() - 2.0).abs() < 1.0e-3,
            "SMOOTH centre-cut offset is ~2× LINEAR's (factor 2.0 vs 1.0): ratio {}",
            off_sm.length() / off_lin.length()
        );
    }

    #[test]
    fn smooth_circular_arc_lands_exact_position_on_fold() {
        // §9.1.2 — the dual-blend circular arc lands a *specific* point, derived
        // from the angle-weighted endpoint normals (§9.1.5). On the 60° fold,
        // cutting {v0, v1} with smooth = 1.0 and the LINEAR falloff (factor = 1.0,
        // no overshoot, no shell):
        //
        //   - v0 touches only the flat quad, so its angle-weighted normal is
        //     (0, 0, 1); its one-sided arc is chord-perpendicular and collapses
        //     to the straight lerp (toward_start = chord midpoint).
        //   - v1 is shared by the flat quad (normal (0,0,1)) and the 60°-folded
        //     quad (normal (-sin60, 0, cos60)); equal 90° corner angles make its
        //     angle-weighted normal their bisector, (-0.5, 0, sin60) normalised
        //     = (-0.5, 0, 0.8660) — i.e. 30° off vertical toward -x.
        //   - The v1-keyed circular arc through (0,0,0) and (1,0,0), tangent to
        //     that normal, is a unit-radius circle centred at (0.5, 0, sin60).
        //     Its symmetric midpoint is (0.5, 0, sin60 - 1) = (0.5, 0, -0.13397).
        //   - co_curved = lerp(chord_mid, that, 0.5) = (0.5, 0, -0.0669873).
        //
        // The bow is purely in -z (no x component): the old cubic-Hermite
        // construction tilted the path in x via the tangent-plane projection and
        // would land elsewhere, so this exact-position pin guards the §9.1.2
        // arc against regressing to the chord-bowing form.
        let (mut mesh, _v, e01) = folded_two_quads(FRAC_PI_3);
        let res = mesh.subdivide_edges(
            &[e01],
            SubdivideParams::default()
                .smooth(1.0)
                .smooth_falloff(SmoothFalloff::Linear),
        );
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let placed = midpoint_pos_after_cut(&mesh, &geom);

        let sin60 = FRAC_PI_3.sin();
        let expected = Vec3::new(0.5, 0.0, (sin60 - 1.0) * 0.5);
        assert!(
            placed.distance(expected) < 1.0e-5,
            "circular-arc midpoint {placed:?} != expected {expected:?}"
        );
        // The bow is purely off the surface (no chord-tangent drift): x and y
        // stay on the chord midplane, only z moves.
        assert!(
            (placed.x - 0.5).abs() < 1.0e-6 && placed.y.abs() < 1.0e-6,
            "arc midpoint stays on the symmetric chord midplane (got {placed:?})"
        );
    }

    #[test]
    fn smooth_uses_angle_weighted_normals() {
        // §9.1.1 / §9.1.5 — the smooth arc reads the stored endpoint normals,
        // which the refresh computes angle-weighted (not area-weighted). On a
        // fixture where the two weightings disagree, the bow direction
        // differs. Build a fan around a hub vertex whose incident
        // faces have very different areas but equal corner angles at the hub: the
        // angle-weighted normal is the equal-weight average of the face normals,
        // whereas an area-weighted normal would be dominated by the large face.
        //
        // Concretely two right triangles share the hub edge and fold about it;
        // one fold quad is stretched far along its free direction (large area)
        // while keeping the same 90° hub corner. The angle-weighted hub normal
        // bisects the fold regardless of the stretch, so the placed midpoint is
        // independent of the stretch factor — a property area-weighting breaks.
        let placed_for = |stretch: f32| -> Vec3 {
            let mut mesh = LoopMesh::new();
            let s = FRAC_PI_3.sin();
            let c = FRAC_PI_3.cos();
            // Flat quad A in z = 0, square.
            let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
            let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
            let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
            let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
            // Folded quad B about the hinge {v1, v2}; its free side is stretched
            // by `stretch` (changing area, not the 90° corner angles at v1/v2).
            let v4 = mesh.create_vertex(Vec3::new(1.0 + c * stretch, 0.0, s * stretch));
            let v5 = mesh.create_vertex(Vec3::new(1.0 + c * stretch, 1.0, s * stretch));
            let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
            let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
            let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
            let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
            let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
            let e45 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
            let e52 = mesh.create_edge([v5, v2], EdgeCreateFlags::NONE);
            mesh.face_create(
                &[v0, v1, v2, v3],
                &[e01, e12, e23, e30],
                FaceCreateFlags::NONE,
            );
            mesh.face_create(
                &[v1, v4, v5, v2],
                &[e14, e45, e52, e12],
                FaceCreateFlags::NONE,
            );
            mesh.mesh_normals_update();
            let res = mesh.subdivide_edges(
                &[e01],
                SubdivideParams::default()
                    .smooth(1.0)
                    .smooth_falloff(SmoothFalloff::Linear),
            );
            let geom = match res {
                SubdivideResult::Ran(g) => g,
                _ => panic!("expected Ran"),
            };
            midpoint_pos_after_cut(&mesh, &geom)
        };

        // The hub corner angle is unchanged by the stretch, so angle-weighting
        // gives the same hub normal and therefore the same bow at both stretches.
        let near = placed_for(1.0);
        let far = placed_for(4.0);
        assert!(
            near.z.abs() > 1e-3,
            "the fold bows the midpoint off the chord: {near:?}"
        );
        assert!(
            near.distance(far) < 1.0e-5,
            "angle-weighted normals make the bow stretch-independent: \
             {near:?} vs {far:?} (area-weighting would differ)"
        );
    }

    #[test]
    fn use_smooth_even_scales_offset_up() {
        // §9.1.3 step 2 — on the non-parallel fold edge the shell factor is > 1,
        // so use_smooth_even moves the midpoint further off the chord than the
        // flag-off run (same LINEAR falloff, same smooth gain).
        let chord_mid = Vec3::new(0.5, 0.0, 0.0);

        let (mut off_mesh, _v, e_off) = folded_two_quads(FRAC_PI_3);
        let off_geom = match off_mesh.subdivide_edges(
            &[e_off],
            SubdivideParams::default()
                .smooth(1.0)
                .smooth_falloff(SmoothFalloff::Linear)
                .use_smooth_even(false),
        ) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let off = midpoint_pos_after_cut(&off_mesh, &off_geom);

        let (mut on_mesh, _v, e_on) = folded_two_quads(FRAC_PI_3);
        let on_geom = match on_mesh.subdivide_edges(
            &[e_on],
            SubdivideParams::default()
                .smooth(1.0)
                .smooth_falloff(SmoothFalloff::Linear)
                .use_smooth_even(true),
        ) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let on = midpoint_pos_after_cut(&on_mesh, &on_geom);

        let d_off = off.distance(chord_mid);
        let d_on = on.distance(chord_mid);
        assert!(d_off > 1.0e-4, "flag-off run still displaces");
        assert!(
            d_on > d_off * (1.0 + 1.0e-3),
            "use_smooth_even shell factor (>1) pushes the midpoint further \
             (on {d_on} vs off {d_off})"
        );
    }

    // ---- §9.4 use_sphere (dome / to-sphere projection) -------------------

    /// A cage quad sitting on the cube face `x = 1`: its four corners
    /// `(1,±1,±1)` each lie on the origin-centred sphere of radius √3 (the
    /// §9.4 "corners already on the hull" cage). Loop order
    /// `[(1,1,1),(1,1,-1),(1,-1,-1),(1,-1,1)]`, so the edge `{v0,v1}` runs
    /// `(1,1,1)→(1,1,-1)` with chord midpoint `(1,1,0)` (radius √2). Returns the
    /// mesh and the face, normals refreshed; the sphere radius is √3.
    fn sphere_cage_quad(mesh: &mut LoopMesh) -> FaceKey {
        let face = create_face_from_verts(
            mesh,
            &[
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(1.0, -1.0, 1.0),
            ],
        );
        mesh.mesh_normals_update();
        face
    }

    const SPHERE_R: f32 = 1.732_050_8; // √3, the cage-corner radius

    #[test]
    fn use_sphere_projects_single_midpoint() {
        // §9.4.1 — cut one cage edge with use_sphere and smooth = √3. The §3
        // chord midpoint (1,1,0) (radius √2) is snapped radially out to radius
        // √3 (no normals, no arc). The corners are on the sphere and stay put.
        let mut mesh = LoopMesh::new();
        let face = sphere_cage_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(
            &[e01],
            SubdivideParams::default().smooth(SPHERE_R).use_sphere(true),
        );
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        // §9.4 topology-invariance: same fragment graph as the chord run (§5.1
        // one-edge quad re-split, 1 quad -> 3 faces).
        let (v, e, f) = counts(&mesh);
        assert_eq!(
            (v, e, f),
            (5, 7, 3),
            "use_sphere is topology-invariant (§9.4)"
        );

        // The midpoint is the single inserted vert. Its direction is the chord
        // midpoint (1,1,0) and its distance from the origin is now exactly √3.
        let m = geom.verts[0];
        let pos = mesh.vertex_position(m);
        assert!(
            (pos.length() - SPHERE_R).abs() < 1e-5,
            "midpoint snapped to radius √3, got {}",
            pos.length()
        );
        // Direction preserved: (1,1,0) normalised, scaled to √3 -> (1.2247..,
        // 1.2247.., 0).
        let expected = Vec3::new(1.0, 1.0, 0.0).normalize() * SPHERE_R;
        assert!(
            pos.distance(expected) < 1e-5,
            "projected along the chord radial"
        );

        // §9.4.2 — the cut edge's end at (1,1,1) is projected too, and being on
        // the sphere already it lands on itself.
        let corner = find_vert_at(&mesh, Vec3::new(1.0, 1.0, 1.0));
        assert!(
            mesh.vertex_position(corner)
                .distance(Vec3::new(1.0, 1.0, 1.0))
                < 1e-9,
            "corner on the sphere unmoved"
        );
    }

    #[test]
    fn use_sphere_off_keeps_chord_midpoint() {
        // §9.4.3 contrast — with use_sphere off (and no smooth offset) the same
        // cut leaves the midpoint on its chord at (1,1,0), radius √2.
        let mut mesh = LoopMesh::new();
        let face = sphere_cage_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let res = mesh.subdivide_edges(&[e01], SubdivideParams::default().use_sphere(false));
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let m = geom.verts[0];
        let pos = mesh.vertex_position(m);
        assert!(
            pos.distance(Vec3::new(1.0, 1.0, 0.0)) < 1e-5,
            "chord midpoint stays at (1,1,0)"
        );
        assert!(
            (pos.length() - std::f32::consts::SQRT_2).abs() < 1e-5,
            "chord midpoint is at radius √2, not √3"
        );
    }

    #[test]
    fn use_sphere_skips_smooth_offset() {
        // §9.4.3 — use_sphere and the §9.1 smooth offset are mutually exclusive;
        // sphere wins. A non-flat fold edge would bow under §9.1, but with
        // use_sphere on the midpoint must land on the sphere of radius `smooth`
        // (the radial snap), NOT on the §9.1 curved target.
        let (mut mesh, _v, e) = folded_two_quads(FRAC_PI_3);
        let res = mesh.subdivide_edges(
            &[e],
            SubdivideParams::default()
                .smooth(SPHERE_R)
                .smooth_falloff(SmoothFalloff::Linear)
                .use_sphere(true),
        );
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let pos = midpoint_pos_after_cut(&mesh, &geom);
        // The radial snap pins the midpoint exactly on the sphere of radius √3.
        assert!(
            (pos.length() - SPHERE_R).abs() < 1e-5,
            "use_sphere snaps to the radius, ignoring the §9.1 offset (r = {})",
            pos.length()
        );
    }

    #[test]
    fn use_sphere_all_four_edges_dome() {
        // §9.4.4 + §5.4 — cut all four cage edges with use_sphere and smooth =
        // √3. All four rim midpoints (chord radius √2) and the §5.4 inner vert
        // (chord between two projected midpoints) snap onto the sphere of
        // radius √3. Topology is the unchanged §5.4 plus-split (2x2 grid).
        let mut mesh = LoopMesh::new();
        let face = sphere_cage_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let edges: Vec<_> = (0..4)
            .map(|i| mesh.query_edge_exists(fv[i], fv[(i + 1) % 4]).unwrap())
            .collect();

        let res = mesh.subdivide_edges(
            &edges,
            SubdivideParams::default().smooth(SPHERE_R).use_sphere(true),
        );
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let (v, e, f) = counts(&mesh);
        assert_eq!(
            (v, e, f),
            (9, 12, 4),
            "use_sphere four-cut is the §5.4 plus-split"
        );

        // Every inserted vert (4 rim midpoints + 1 inner) lands on the sphere.
        assert_eq!(geom.verts.len(), 5, "4 rim midpoints + 1 inner vert");
        for &iv in &geom.verts {
            let r = mesh.vertex_position(iv).length();
            assert!(
                (r - SPHERE_R).abs() < 1e-5,
                "inserted vert projected onto the sphere (r = {r})"
            );
        }

        // The inner vert (geom's last) starts on the +x axis, between two
        // projected midpoints, and is snapped along it to (√3,0,0).
        let inner = *geom.verts.last().unwrap();
        let inner_pos = mesh.vertex_position(inner);
        assert!(
            inner_pos.distance(Vec3::new(SPHERE_R, 0.0, 0.0)) < 1e-5,
            "inner vert snapped outward along +x, got {inner_pos:?}"
        );

        // The four corners project onto themselves (§9.4.2).
        let corner = find_vert_at(&mesh, Vec3::new(1.0, 1.0, 1.0));
        assert!(
            mesh.vertex_position(corner)
                .distance(Vec3::new(1.0, 1.0, 1.0))
                < 1e-9
        );
    }

    #[test]
    fn use_sphere_multicut_lattice_dome() {
        // §9.4.4 — multi-cut composes with the radial snap: cut all four cage
        // edges at cuts = 2 (the §9.5.1 3x3 grid). Every inserted vert (8 rim
        // midpoints + 4 interior bilinear nodes) is snapped onto the sphere.
        let mut mesh = LoopMesh::new();
        let face = sphere_cage_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let edges: Vec<_> = (0..4)
            .map(|i| mesh.query_edge_exists(fv[i], fv[(i + 1) % 4]).unwrap())
            .collect();

        let res = mesh.subdivide_edges(
            &edges,
            SubdivideParams::default()
                .cuts(2)
                .smooth(SPHERE_R)
                .use_sphere(true),
        );
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        // §9.5.1 3x3 grid topology is unchanged by use_sphere: V 16 / E 24 / F 9.
        let (v, e, f) = counts(&mesh);
        assert_eq!(
            (v, e, f),
            (16, 24, 9),
            "cuts=2 grid topology unchanged (§9.5.1)"
        );

        // 8 rim midpoints + 4 interior lattice nodes, all on the sphere.
        assert_eq!(geom.verts.len(), 12, "8 rim midpoints + 4 interior nodes");
        for &iv in &geom.verts {
            let r = mesh.vertex_position(iv).length();
            assert!(
                (r - SPHERE_R).abs() < 1e-5,
                "lattice node projected onto the sphere (r = {r})"
            );
        }
    }

    // ---- Output slots (§1) ------------------------------------------------

    /// Assert a vert/edge slice has no duplicate handles (the slots are sets,
    /// so length-as-membership assertions below must rest on no double-counts).
    fn no_dup<K: Copy + PartialEq + std::fmt::Debug>(items: &[K], what: &str) {
        for (i, &a) in items.iter().enumerate() {
            for &b in &items[i + 1..] {
                assert_ne!(a, b, "{what} has a duplicate handle: {a:?}");
            }
        }
    }

    #[test]
    fn slots_quad_single_edge() {
        // §5.1 / §1.1 — one cut edge of a quad. The §5.1 corner-cut pattern is
        // non-grid, so it marks *none* of its connecting edges or fragment faces
        // inner; its only inner contribution is the rim midpoint. The pinned
        // cardinalities (§1.1): split {1V, 2E, 0F}, inner {1V, 0E, 0F},
        // geom {1V, 2E, 1F} — the geom face count is 1, not 3.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let geom = match mesh.subdivide_edges(&[e01], SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        // geom_split: the one midpoint + its two edge-halves (§3).
        let split = geom.geom_split();
        assert_eq!(split.verts.len(), 1, "one midpoint in geom_split");
        assert_eq!(split.edges.len(), 2, "two edge-halves in geom_split");
        assert!(split.faces.is_empty(), "the split creates no faces");
        no_dup(split.edges, "geom_split.edges");
        // The two halves are exactly the segments of the cut edge {v0, v1}.
        let m = split.verts[0];
        assert!(
            split.edges.iter().all(|&e| {
                let [a, b] = mesh.edge_vert_keys(e);
                a == m || b == m
            }),
            "each edge-half is incident to the midpoint"
        );

        // geom_inner: only the rim midpoint is inner; the §5.1 connecting edges
        // and fragments are *not* (§1.1 inner = {1V, 0E, 0F}).
        let inner = geom.geom_inner();
        assert_eq!(inner.verts.len(), 1, "the rim midpoint is inner");
        assert_eq!(inner.verts[0], m, "the inner vert is the rim midpoint");
        assert!(
            inner.edges.is_empty(),
            "§5.1 marks no connecting edge inner"
        );
        assert!(inner.faces.is_empty(), "§5.1 marks no fragment face inner");

        // geom (union): split ∪ inner ∪ {one re-split-marked original face}.
        // The two connecting edges (m→v3, m→v2) are in *no* mark-set, so the
        // union edge count is just the 2 split-halves (§1.1 geom = {1V, 2E, 1F}).
        let g = geom.geom();
        assert_eq!(g.verts.len(), 1, "geom union: one created vert");
        assert_eq!(
            g.faces.len(),
            1,
            "geom union: 1 re-split mark, NOT 3 fragments"
        );
        assert_eq!(g.faces[0], face, "the re-split mark is the original face");
        assert_eq!(g.edges.len(), 2, "geom union: just the 2 split-halves");
        no_dup(g.edges, "geom.edges");
        // geom_split alone covers geom's edge set for this non-grid pattern.
        for &e in split.edges {
            assert!(g.edges.contains(&e), "split edge is in the union");
        }
    }

    #[test]
    fn slots_quad_four_edges_plus_split() {
        // §5.4 / §1 — the headline four-cut quad. This is a grid-style fill, so
        // it marks its interior geometry inner. geom_split: 4 midpoints + 8
        // edge-halves. geom_inner: 4 rim midpoints + the centre inner vert (5V),
        // the 4 "plus" spokes (4E), and the fragment faces minus the one
        // re-split-marked original (3F). geom: split ∪ inner ∪ the re-split mark.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let edges = quad_all_edges(&mut mesh, face);

        let geom = match mesh.subdivide_edges(&edges, SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let split = geom.geom_split();
        assert_eq!(split.verts.len(), 4, "4 rim midpoints in geom_split");
        assert_eq!(split.edges.len(), 8, "8 edge-halves in geom_split");
        no_dup(split.verts, "geom_split.verts");
        no_dup(split.edges, "geom_split.edges");

        let inner = geom.geom_inner();
        // §1 — all 4 rim midpoints are inner, plus the centre vert (5 total).
        assert_eq!(inner.verts.len(), 5, "4 rim midpoints + 1 centre vert");
        no_dup(inner.verts, "geom_inner.verts");
        assert_eq!(inner.edges.len(), 4, "the 4 plus-split spokes");
        no_dup(inner.edges, "geom_inner.edges");
        // The grid fill marks all but one of its 4 fragments inner (the one that
        // keeps the original face's identity carries the re-split mark instead).
        assert_eq!(
            inner.faces.len(),
            3,
            "4 fragments minus 1 re-split original"
        );
        no_dup(inner.faces, "geom_inner.faces");
        assert!(
            !inner.faces.contains(&face),
            "the original re-split face is not an inner face"
        );
        // The centre vert is the centroid (1, 1, 0); each inner edge meets it.
        let c = inner
            .verts
            .iter()
            .copied()
            .find(|&v| mesh.vertex_position(v).distance(Vec3::new(1.0, 1.0, 0.0)) < 1e-5)
            .expect("centre vert at the centroid");
        for &e in inner.edges {
            let [a, b] = mesh.edge_vert_keys(e);
            assert!(a == c || b == c, "each spoke meets the inner vert");
        }

        let g = geom.geom();
        assert_eq!(g.verts.len(), 5, "geom union: 4 mid + 1 inner");
        assert_eq!(g.edges.len(), 12, "geom union: 8 split + 4 inner");
        assert_eq!(g.faces.len(), 4, "geom union: 3 inner + 1 re-split mark");
        no_dup(g.edges, "geom.edges");
        no_dup(g.verts, "geom.verts");
        no_dup(g.faces, "geom.faces");
        assert!(g.faces.contains(&face), "the re-split mark is in the union");
        assert_eq!(counts(&mesh), (9, 12, 4), "four-cut quad deltas");
        // The midpoints are shared between geom_split and geom_inner, so the
        // union vert count is split (4) + just the centre (1) = 5, and edges
        // partition cleanly (split halves vs. inner spokes are disjoint).
        assert_eq!(
            split.edges.len() + inner.edges.len(),
            g.edges.len(),
            "split+inner edges partition the union"
        );
    }

    #[test]
    fn slots_multicut_quad_grid_cuts2() {
        // §9.5.1 / §1.1 — fully-cut quad at cuts = 2 (3x3 grid). The pinned
        // §1.1 cardinalities: split {8V, 12E}, inner {12V, 12E, 8F}, geom
        // {12V, 24E, 9F}. inner verts = 8 rim midpoints (all inner) + 4 interior
        // lattice nodes; inner faces = the 9 cells minus the one re-split mark.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let edges = quad_all_edges(&mut mesh, face);

        let geom = match mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(2)) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };

        let split = geom.geom_split();
        assert_eq!(split.verts.len(), 8, "2 midpoints per edge x 4 edges");
        assert_eq!(split.edges.len(), 12, "3 segments per edge x 4 edges");
        no_dup(split.verts, "geom_split.verts");
        no_dup(split.edges, "geom_split.edges");

        let inner = geom.geom_inner();
        // §1 — 8 rim midpoints are inner, plus the 4 interior lattice nodes.
        assert_eq!(inner.verts.len(), 12, "8 rim midpoints + 4 interior nodes");
        no_dup(inner.verts, "geom_inner.verts");
        assert_eq!(inner.edges.len(), 12, "the 12 interior lattice edges");
        no_dup(inner.edges, "geom_inner.edges");
        assert_eq!(inner.faces.len(), 8, "9 cells minus 1 re-split original");
        no_dup(inner.faces, "geom_inner.faces");
        // No inner edge is one of the rim edge-halves (disjoint slots).
        for &e in inner.edges {
            assert!(
                !split.edges.contains(&e),
                "inner lattice edge is not a rim edge-half"
            );
        }

        let g = geom.geom();
        assert_eq!(g.verts.len(), 12, "geom union: 8 rim + 4 interior verts");
        assert_eq!(g.faces.len(), 9, "geom union: the 3x3 cells");
        no_dup(g.verts, "geom.verts");
        no_dup(g.edges, "geom.edges");
        no_dup(g.faces, "geom.faces");
        // Union edges = the 12 rim halves + every interior lattice edge; the
        // total matches the final mesh edge count (no edge survives uncut).
        assert_eq!(g.edges.len(), 24, "geom union covers all 24 mesh edges");
        assert_eq!(split.edges.len() + inner.edges.len(), g.edges.len());
        assert_eq!(counts(&mesh), (16, 24, 9), "cuts=2 grid deltas");
    }

    /// An `n`×`n` grid of CCW unit quads in the z=0 plane, returning the mesh
    /// and every one of its edges.
    fn grid_all_edges(n: usize) -> (LoopMesh, Vec<EdgeKey>) {
        let mut mesh = LoopMesh::new();
        let stride = n + 1;
        let verts: Vec<VertexKey> = (0..stride * stride)
            .map(|i| mesh.create_vertex(Vec3::new((i % stride) as f32, (i / stride) as f32, 0.0)))
            .collect();
        let at = |row: usize, col: usize| verts[row * stride + col];
        for row in 0..n {
            for col in 0..n {
                let ring = [
                    at(row, col),
                    at(row, col + 1),
                    at(row + 1, col + 1),
                    at(row + 1, col),
                ];
                mesh.face_create_verts(&ring, FaceCreateFlags::NO_DUPLICATE);
            }
        }
        let edges = mesh.edge_keys();
        (mesh, edges)
    }

    fn assert_subset<K: Copy + Eq + std::hash::Hash + std::fmt::Debug>(
        part: &[K],
        union: &[K],
        what: &str,
    ) {
        let union: std::collections::HashSet<K> = union.iter().copied().collect();
        for key in part {
            assert!(
                union.contains(key),
                "{what}: {key:?} is missing from geom.out"
            );
        }
    }

    #[test]
    fn slots_all_cut_grid_exact_at_cuts1_and_cuts3() {
        // §1 / §1.1 / §5.4 / §9.5.1 — every edge of a multi-face grid, the shape
        // where many faces feed the same slots, so an entry dropped or recorded
        // twice shows up as a wrong cardinality.
        let n = 3;
        for cuts in [1u32, 3] {
            let (mut mesh, edges) = grid_all_edges(n);
            let (edge_count, face_count) = (edges.len(), n * n);
            assert_eq!(edge_count, 2 * n * (n + 1));

            let geom = match mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(cuts)) {
                SubdivideResult::Ran(g) => g,
                _ => panic!("expected Ran at cuts = {cuts}"),
            };

            for (slot, what) in [
                (geom.split_verts.as_slice(), "split_verts"),
                (&geom.inner_verts, "inner_verts"),
                (&geom.verts, "verts"),
            ] {
                no_dup(slot, &format!("{what} at cuts = {cuts}"));
            }
            for (slot, what) in [
                (geom.split_edges.as_slice(), "split_edges"),
                (&geom.inner_edges, "inner_edges"),
                (&geom.edges, "edges"),
            ] {
                no_dup(slot, &format!("{what} at cuts = {cuts}"));
            }
            for (slot, what) in [
                (geom.inner_faces.as_slice(), "inner_faces"),
                (&geom.faces, "faces"),
            ] {
                no_dup(slot, &format!("{what} at cuts = {cuts}"));
            }
            assert_subset(&geom.split_verts, &geom.verts, "split_verts");
            assert_subset(&geom.inner_verts, &geom.verts, "inner_verts");
            assert_subset(&geom.split_edges, &geom.edges, "split_edges");
            assert_subset(&geom.inner_edges, &geom.edges, "inner_edges");
            assert_subset(&geom.inner_faces, &geom.faces, "inner_faces");

            let card =
                |slot: SubdivideSlot<'_>| (slot.verts.len(), slot.edges.len(), slot.faces.len());
            let (e, f) = (edge_count, face_count);
            if cuts == 1 {
                assert_eq!(card(geom.geom_split()), (e, 2 * e, 0), "split at cuts = 1");
                assert_eq!(
                    card(geom.geom_inner()),
                    (e + f, 4 * f, 3 * f),
                    "inner at cuts = 1"
                );
                assert_eq!(
                    card(geom.geom()),
                    (e + f, 2 * e + 4 * f, 4 * f),
                    "geom at cuts = 1"
                );
            } else {
                assert_eq!(
                    card(geom.geom_split()),
                    (3 * e, 4 * e, 0),
                    "split at cuts = 3"
                );
                assert_eq!(
                    card(geom.geom_inner()),
                    (3 * e + 9 * f, 24 * f, 15 * f),
                    "inner at cuts = 3"
                );
                // Every rim cut vert is inner, and the lattice's interior edges
                // never coincide with a rim edge-half.
                assert_eq!(
                    card(geom.geom()),
                    (3 * e + 9 * f, 4 * e + 24 * f, 16 * f),
                    "geom at cuts = 3"
                );
            }
        }
    }

    // ---- §9.2 fractal / along_normal / seed ----

    /// Cut edge `{0,1}` of the flat `unit_quad` with the given fractal params and
    /// return `(mesh, geom, midpoint_position)`. The cut edge runs from
    /// `(0,0,0)` to `(2,0,0)`; its chord midpoint is `(1,0,0)`.
    fn fractal_cut(params: SubdivideParams) -> (LoopMesh, SubdivideGeom, Vec3) {
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let geom = match mesh.subdivide_edges(&[e01], params) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let pos = mesh.vertex_position(geom.verts[0]);
        (mesh, geom, pos)
    }

    #[test]
    fn fractal_zero_keeps_chord_midpoint() {
        // §9.2 / §9.2.6 — fractal = 0 is the no-op core: the midpoint stays on
        // the chord at (1,0,0) and the §5.1 one-edge re-split is unchanged.
        let (mesh, _geom, pos) = fractal_cut(SubdivideParams::default());
        assert!(
            pos.distance(Vec3::new(1.0, 0.0, 0.0)) < 1e-6,
            "fractal = 0 keeps the chord midpoint, got {pos:?}"
        );
        assert_eq!(counts(&mesh), (5, 7, 3), "core single-edge quad re-split");
    }

    #[test]
    fn fractal_displaces_midpoint_deterministically() {
        // §9.2.3 — a non-zero fractal pushes the midpoint off the chord. The
        // displacement is a deterministic function of seed + position (§9.2.5):
        // it matches the §9.2 arithmetic computed independently, and is
        // topology-invariant (counts unchanged vs the fractal = 0 core).
        let params = SubdivideParams::default().fractal(1.0).seed(1);
        let (mesh, _geom, pos) = fractal_cut(params);

        assert!(
            pos.distance(Vec3::new(1.0, 0.0, 0.0)) > 1e-4,
            "fractal displaces the midpoint off the chord, got {pos:?}"
        );
        assert_eq!(
            counts(&mesh),
            (5, 7, 3),
            "fractal is topology-invariant (§9.2)"
        );

        // Self-check the exact §9.2 placement. On the flat quad both endpoints'
        // angle-weighted normals are +Z, so the basis matches a known offset and
        // the in-crate noise port pins the position to the bit.
        let offset = {
            let mut rng = fractal_noise::SeededRng::new_hashed(1);
            Vec3::new(
                rng.next_float() * 200.0,
                rng.next_float() * 200.0,
                rng.next_float() * 200.0,
            )
        };
        let ends = ReferenceEnds {
            co_a: Vec3::new(0.0, 0.0, 0.0),
            co_b: Vec3::new(2.0, 0.0, 0.0),
            no_a: Vec3::Z,
            no_b: Vec3::Z,
        };
        let expected = fractal_displace(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            offset,
            &ends,
            &params,
        );
        assert!(
            pos.distance(expected) < 1e-6,
            "midpoint matches the §9.2 arithmetic exactly: got {pos:?}, want {expected:?}"
        );
    }

    #[test]
    fn fractal_same_seed_reproducible_different_seed_differs() {
        // §9.2.1 — the RNG is consumed once up front, so a fixed seed is fully
        // reproducible while a different seed samples a different noise region.
        let (_m1, _g1, a) = fractal_cut(SubdivideParams::default().fractal(1.0).seed(1));
        let (_m2, _g2, b) = fractal_cut(SubdivideParams::default().fractal(1.0).seed(1));
        let (_m3, _g3, c) = fractal_cut(SubdivideParams::default().fractal(1.0).seed(2));

        assert!(a.distance(b) < 1e-9, "same seed -> identical position");
        assert!(a.distance(c) > 1e-5, "different seed -> different position");
    }

    #[test]
    fn fractal_along_normal_constrains_to_normal_axis() {
        // §9.2.4 — along_normal = 1.0 zeroes the two tangential components, so
        // the midpoint moves only along the averaged endpoint normal (here +Z,
        // off the flat z = 0 quad). along_normal = 0.0 is the free 3-D jitter,
        // which also moves in the in-plane (x, y) directions.
        let (_mn, _gn, normal_only) = fractal_cut(
            SubdivideParams::default()
                .fractal(1.0)
                .along_normal(1.0)
                .seed(1),
        );
        let (_mf, _gf, free_3d) = fractal_cut(
            SubdivideParams::default()
                .fractal(1.0)
                .along_normal(0.0)
                .seed(1),
        );

        // normal-only: the chord midpoint (1,0,0) moves purely in z.
        assert!(
            (normal_only.x - 1.0).abs() < 1e-6 && normal_only.y.abs() < 1e-6,
            "along_normal = 1 keeps x,y on the chord, got {normal_only:?}"
        );
        assert!(
            normal_only.z.abs() > 1e-5,
            "along_normal = 1 still displaces along the normal (z), got {normal_only:?}"
        );

        // free-3D moves off the chord in the tangent plane too, so it differs
        // from the normal-only run.
        assert!(
            free_3d.distance(normal_only) > 1e-5,
            "along_normal = 0 free-3D differs from normal-only"
        );
        // The z (normal) component is shared — along_normal only attenuates the
        // tangential push, never the normal one (§9.2.4).
        assert!(
            (free_3d.z - normal_only.z).abs() < 1e-6,
            "the normal-direction component is untouched by along_normal"
        );
    }

    #[test]
    fn use_sphere_then_fractal_composes() {
        // §9.2.6 — fractal is applied *after* the §9.4 sphere snap, so the two
        // compose into a roughened dome (they are not mutually exclusive). The
        // displaced vert is off both the chord and the clean sphere point.
        let mut mesh = LoopMesh::new();
        let face = sphere_cage_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

        let params = SubdivideParams::default()
            .smooth(SPHERE_R)
            .use_sphere(true)
            .fractal(1.0)
            .seed(1);
        let geom = match mesh.subdivide_edges(&[e01], params) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let pos = mesh.vertex_position(geom.verts[0]);

        // The clean sphere point (no fractal) is (1,1,0) normalised to radius √3.
        let sphere_point = Vec3::new(1.0, 1.0, 0.0).normalize() * SPHERE_R;
        assert!(
            pos.distance(sphere_point) > 1e-4,
            "fractal displaces off the sphere point, got {pos:?}"
        );
        assert_eq!(
            counts(&mesh),
            (5, 7, 3),
            "sphere + fractal is topology-invariant"
        );

        // Self-check: the placement is exactly the §9.2 displacement, sampled at
        // the chord midpoint (1,1,0) and added to the sphere point (§9.2.6).
        // The cut edge's basis (length, stored endpoint normals) is read from a
        // clean reference mesh *before* the re-split moves things, matching what
        // the operator captures pre-split.
        let offset = {
            let mut rng = fractal_noise::SeededRng::new_hashed(1);
            Vec3::new(
                rng.next_float() * 200.0,
                rng.next_float() * 200.0,
                rng.next_float() * 200.0,
            )
        };
        let mut reference = LoopMesh::new();
        let ref_face = sphere_cage_quad(&mut reference);
        let ref_fv = reference.face_vert_keys(ref_face);
        reference.mesh_normals_update();
        let ends = ReferenceEnds {
            co_a: reference.vertex_position(ref_fv[0]),
            co_b: reference.vertex_position(ref_fv[1]),
            no_a: reference.vertex_normal(ref_fv[0]),
            no_b: reference.vertex_normal(ref_fv[1]),
        };
        let expected = fractal_displace(
            sphere_point,
            Vec3::new(1.0, 1.0, 0.0),
            offset,
            &ends,
            &params,
        );
        assert!(
            pos.distance(expected) < 1e-5,
            "sphere+fractal matches §9.2 arithmetic: got {pos:?}, want {expected:?}"
        );
    }

    #[test]
    fn fractal_displaces_cut_edge_endpoints() {
        // §9.2.3.3 — the displacement runs on the cut edge's two pre-existing
        // ENDPOINT verts, not only the inserted midpoint. Cut edge {0,1} runs
        // from (0,0,0) to (2,0,0); after a non-zero fractal both corners must
        // have moved off their input positions. The far corners (2,3) of the
        // quad are NOT on the cut edge, so they stay put.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let (v0, v1, v2, v3) = (fv[0], fv[1], fv[2], fv[3]);
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        let params = SubdivideParams::default().fractal(1.0).seed(1);
        match mesh.subdivide_edges(&[e01], params) {
            SubdivideResult::Ran(_) => {}
            _ => panic!("expected Ran"),
        }

        // The two cut-edge endpoints are jittered off their input positions.
        assert!(
            mesh.vertex_position(v0).distance(Vec3::new(0.0, 0.0, 0.0)) > 1e-4,
            "cut-edge endpoint v0 displaced, got {:?}",
            mesh.vertex_position(v0)
        );
        assert!(
            mesh.vertex_position(v1).distance(Vec3::new(2.0, 0.0, 0.0)) > 1e-4,
            "cut-edge endpoint v1 displaced, got {:?}",
            mesh.vertex_position(v1)
        );
        // Corners off the cut edge are untouched.
        assert!(
            mesh.vertex_position(v2).distance(Vec3::new(2.0, 2.0, 0.0)) < 1e-9,
            "non-cut corner v2 stays put"
        );
        assert!(
            mesh.vertex_position(v3).distance(Vec3::new(0.0, 2.0, 0.0)) < 1e-9,
            "non-cut corner v3 stays put"
        );

        // The endpoints read their OWN pristine input position (§9.2.3.3): the
        // displacement reproduces fractal_displace evaluated at (0,0,0) / (2,0,0)
        // with the cut edge's frame (flat +z, edge_len 2, factor inert).
        let offset = {
            let mut rng = fractal_noise::SeededRng::new_hashed(1);
            Vec3::new(
                rng.next_float() * 200.0,
                rng.next_float() * 200.0,
                rng.next_float() * 200.0,
            )
        };
        let ends = ReferenceEnds {
            co_a: Vec3::new(0.0, 0.0, 0.0),
            co_b: Vec3::new(2.0, 0.0, 0.0),
            no_a: Vec3::Z,
            no_b: Vec3::Z,
        };
        let want_v0 = fractal_displace(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            offset,
            &ends,
            &params,
        );
        let want_v1 = fractal_displace(
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            offset,
            &ends,
            &params,
        );
        assert!(
            mesh.vertex_position(v0).distance(want_v0) < 1e-6,
            "v0 matches the §9.2.3.3 endpoint arithmetic"
        );
        assert!(
            mesh.vertex_position(v1).distance(want_v1) < 1e-6,
            "v1 matches the §9.2.3.3 endpoint arithmetic"
        );
    }

    #[test]
    fn fractal_zero_leaves_endpoints_unmoved() {
        // §9.2.3.3 contrast — with fractal = 0 the deferred displacement never
        // runs, so the cut edge's endpoints stay exactly on their input
        // positions and the core stays bit-identical (no endpoint move).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let (v0, v1) = (fv[0], fv[1]);
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        match mesh.subdivide_edges(&[e01], SubdivideParams::default()) {
            SubdivideResult::Ran(_) => {}
            _ => panic!("expected Ran"),
        }
        assert!(
            mesh.vertex_position(v0).distance(Vec3::new(0.0, 0.0, 0.0)) < 1e-9,
            "fractal = 0 leaves endpoint v0 on its input position"
        );
        assert!(
            mesh.vertex_position(v1).distance(Vec3::new(2.0, 0.0, 0.0)) < 1e-9,
            "fractal = 0 leaves endpoint v1 on its input position"
        );
    }

    #[test]
    fn fractal_shared_endpoint_last_writer_wins() {
        // §9.2.3.3 overwrite-not-accumulate — on the flat equal-length quad a
        // corner shared by two cut edges of identical length and identical +z
        // averaged normal collapses to a single application (the last-writer
        // ambiguity vanishes). Cut two edges sharing corner v1; v1's displaced
        // position must equal a single fractal_displace from its pristine input,
        // NOT twice the offset (which an accumulating port would produce).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let (v0, v1, v2) = (fv[0], fv[1], fv[2]);
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        let e12 = mesh.query_edge_exists(v1, v2).unwrap();
        let params = SubdivideParams::default().fractal(1.0).seed(3);
        match mesh.subdivide_edges(&[e01, e12], params) {
            SubdivideResult::Ran(_) => {}
            _ => panic!("expected Ran"),
        }

        let offset = {
            let mut rng = fractal_noise::SeededRng::new_hashed(3);
            Vec3::new(
                rng.next_float() * 200.0,
                rng.next_float() * 200.0,
                rng.next_float() * 200.0,
            )
        };
        // Both incident edges have length 2, +z normal: the frame is identical,
        // so the single-application result is the same regardless of writer.
        let ends = ReferenceEnds {
            co_a: Vec3::new(2.0, 0.0, 0.0),
            co_b: Vec3::new(2.0, 2.0, 0.0),
            no_a: Vec3::Z,
            no_b: Vec3::Z,
        };
        let single = fractal_displace(
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            offset,
            &ends,
            &params,
        );
        assert!(
            mesh.vertex_position(v1).distance(single) < 1e-6,
            "shared corner v1 is a single (last-writer) application, not accumulated: \
             got {:?}, want {single:?}",
            mesh.vertex_position(v1)
        );
    }

    #[test]
    fn tangent_frame_closed_form_and_degenerate_branch() {
        // §9.2.3.4 — the exact closed-form tangent basis.

        // Non-degenerate: a tilted normal with a non-trivial xy-projection.
        let normal = Vec3::new(0.6, 0.8, 0.5);
        let (base1, base2) = tangent_frame(normal);
        let f = normal.x * normal.x + normal.y * normal.y; // 0.36 + 0.64 = 1.0
        let d = 1.0 / f.sqrt();
        let want_base1 = Vec3::new(normal.y * d, -normal.x * d, 0.0);
        let want_base2 = Vec3::new(normal.x * normal.z * d, normal.y * normal.z * d, -f.sqrt());
        assert!(base1.distance(want_base1) < 1e-6, "base1 closed form");
        assert!(base2.distance(want_base2) < 1e-6, "base2 closed form");
        // base1 is UNIT; base2 has length |normal| (NOT renormalised).
        assert!((base1.length() - 1.0).abs() < 1e-6, "base1 is unit");
        assert!(
            (base2.length() - normal.length()).abs() < 1e-5,
            "base2 length == |normal|, got {} vs {}",
            base2.length(),
            normal.length()
        );
        // base1 lies in the xy-plane (z = 0).
        assert!(base1.z.abs() < 1e-7, "base1 is in the xy-plane");

        // Degenerate +z: f <= EPSILON => base1 = (1,0,0), base2 = (0,1,0).
        let (b1, b2) = tangent_frame(Vec3::Z);
        assert!(
            b1.distance(Vec3::new(1.0, 0.0, 0.0)) < 1e-9,
            "+z base1 = +x"
        );
        assert!(
            b2.distance(Vec3::new(0.0, 1.0, 0.0)) < 1e-9,
            "+z base2 = +y"
        );

        // Degenerate -z: the x-sign of base1 flips with nz < 0.
        let (b1n, b2n) = tangent_frame(Vec3::new(0.0, 0.0, -1.0));
        assert!(
            b1n.distance(Vec3::new(-1.0, 0.0, 0.0)) < 1e-9,
            "-z base1 = -x"
        );
        assert!(
            b2n.distance(Vec3::new(0.0, 1.0, 0.0)) < 1e-9,
            "-z base2 = +y"
        );
    }

    #[test]
    fn connect_targeting_picks_the_fewest_corners_face() {
        // §7.0 — the primitive itself. `a` and `c` are carried by *both* faces of
        // the pillow; the 4-corner quad beats the 5-corner pentagon regardless of
        // disk order. A pair no face carries resolves to nothing, and laying it is
        // a silent no-op rather than an error.
        let (mut mesh, [a, _b, c, d, e, _f], _e_ab, _e_bc) = quad_pentagon_shared_two_edges();

        let (target, corner_a, corner_c) = mesh
            .smallest_face_with_both(a, c)
            .expect("both faces carry the pair");
        assert_eq!(mesh.face_len(target), 4, "the quad wins on corner count");
        for (corner, vert) in [(corner_a, a), (corner_c, c)] {
            assert_eq!(mesh.loop_face(corner), target);
            assert_eq!(mesh.loop_vertex(corner), vert);
        }

        assert!(
            mesh.smallest_face_with_both(d, e).is_none(),
            "no face carries a quad-only and a pentagon-only corner"
        );
        let before = counts(&mesh);
        assert!(mesh.template_connect(d, e).is_none(), "untargeted connect");
        assert_eq!(
            counts(&mesh),
            before,
            "the no-op creates no edge, no fragment"
        );
    }

    #[test]
    fn shared_two_edges_single_cut_template_targets_smaller_face() {
        // §7.0 — cut only the shared edge {a, b}. The quad takes the §5.1 one-edge
        // template; its second connect `m — c` is carried by the quad fragment
        // {m, b, c, d} (4 corners) *and* by the pentagon (6 corners after the cut).
        // Fewest corners wins, so both connects stay inside the quad and the
        // pentagon is left flat (it has one cut edge and no template).
        // V 6->7, E 7->10, F 2->4.
        let (mut mesh, [_a, b, c, _d, _e, _f], e_ab, _e_bc) = quad_pentagon_shared_two_edges();

        let res = mesh.subdivide_edges(&[e_ab], SubdivideParams::default());
        let geom = match res {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };
        assert_eq!(
            counts(&mesh),
            (7, 10, 4),
            "the quad splits in three; the pentagon does not split"
        );

        let m = geom.verts[0];
        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(
            shapes,
            vec![3, 3, 3, 6],
            "three quad fragments + the intact 6-ring pentagon"
        );

        // The discriminator: `m — c` must separate two *quad* fragments. Targeting
        // the first face carrying the pair instead lays it inside the pentagon,
        // which then re-enters the dispatch as a 4-corner ring and over-splits.
        let mc = mesh
            .query_edge_exists(m, c)
            .expect("the m - c connect was laid");
        let mut radial: Vec<usize> = mesh
            .edge_face_keys(mc)
            .iter()
            .map(|&f| mesh.face_len(f))
            .collect();
        radial.sort_unstable();
        assert_eq!(
            radial,
            vec![3, 3],
            "m - c splits the quad, not the pentagon"
        );

        let pentagon = mesh
            .face_keys()
            .into_iter()
            .find(|&f| mesh.face_len(f) == 6)
            .expect("the pentagon survives");
        let pentagon_verts = mesh.face_vert_keys(pentagon);
        assert!(
            pentagon_verts.contains(&m) && pentagon_verts.contains(&b),
            "the pentagon keeps the shared cut's midpoint on its rim, un-connected"
        );
    }

    #[test]
    fn two_edge_fallback_drops_all_its_connects_when_a_second_face_carries_the_pair() {
        // §7.1's dropped-connect precondition, on its smallest witness. Both faces
        // of this pillow are two-edge fallback rows (§5.2.1 for the quad, §6.2 for
        // the triangle) and *both* cut edges bound both faces — so on either face,
        // the endpoints of the candidate connect are corners of a face other than
        // the one being re-split. Both faces therefore drop, symmetrically: the
        // rule is not a tiebreak, and the mesh gains two rim midpoints and **not
        // one connecting edge**. V 6 / E 7 / F 2.
        //
        // Skip the precondition and each parent splits itself instead (V 6 / E 9 /
        // F 4) — which also mints small fragments that go on to win carrier
        // contests they should never have entered (the two tests below).
        let (mut mesh, _corners, e_ab, e_bc) = quad_triangle_shared_two_edges();

        let geom = match mesh.subdivide_edges(&[e_ab, e_bc], SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(counts(&mesh), (6, 7, 2), "two rim midpoints, no connect");

        let (m_ab, m_bc) = (geom.verts[0], geom.verts[1]);
        assert!(
            mesh.query_edge_exists(m_ab, m_bc).is_none(),
            "neither face may claim the pair the other also carries"
        );

        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(
            shapes,
            vec![5, 6],
            "both parents keep their rings, cut verts flat on the rim"
        );

        assert_eq!(
            geom.faces.len(),
            2,
            "geom.out: both were recorded in pass one, and a drop revokes no mark"
        );
        assert_eq!(
            geom.geom_inner().edges.len(),
            0,
            "a dropped connect is not laid, so it contributes to no slot"
        );
    }

    #[test]
    fn dropped_connect_precondition_holds_for_every_cut_at_higher_n() {
        // §7.1.1 at `cuts = 3`, on the pillow where *both* faces are fallbacks. The
        // verdict is taken per pair, but here all six agree, and the symmetry is
        // what makes them: whichever face applies first sees its co-occupant intact
        // (nothing has re-split yet) and drops all three of its pairs — which leaves
        // it intact in turn, so the second face sees a whole co-occupant too and
        // drops all three of its own. Neither face is ever split, and the mesh gains
        // six rim cut verts and not one connecting edge.
        let (mut mesh, _corners, e_ab, e_bc) = quad_pentagon_shared_two_edges();

        let geom = match mesh.subdivide_edges(&[e_ab, e_bc], SubdivideParams::default().cuts(3)) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            counts(&mesh),
            (6 + 6, 7 + 6, 2),
            "six rim cut verts, both cut edges quartered, and no connect at all"
        );
        assert_eq!(
            geom.geom_inner().edges.len(),
            0,
            "not one of the six candidate connects is laid"
        );
    }

    #[test]
    fn template_connect_drops_an_adjacent_pair_rather_than_mint_a_two_gon() {
        // §7.0.2 — the project's 2-gon witness. Cut only the shared edge {a, b}.
        // Three connects are nominated: the triangle's `m01 - c` (it is face 1, so
        // it applies *first*), the quad's `m01 - d`, and the quad's `m01 - c`. The
        // last one's fewest-corners carrier is one of the two triangles the first
        // connect just made, in which `m01` and `c` are **adjacent** — joined by
        // the very edge that connect laid. The split is refused: no edge, no
        // fragment, no retry on the larger (and perfectly splittable) 4-corner
        // carrier that also holds the pair. V 5 / E 8 / F 4.
        let (mut mesh, [_a, _b, c, _d], e_ab, _e_bc) = quad_triangle_shared_two_edges();

        let geom = match mesh.subdivide_edges(&[e_ab], SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            counts(&mesh),
            (5, 8, 4),
            "three connects nominated, two laid, one dropped by adjacency"
        );
        assert!(
            mesh.face_keys().iter().all(|&f| mesh.face_len(f) >= 3),
            "the dropped connect must not mint a degenerate 2-gon"
        );

        // The pair itself is joined by exactly one edge — the one the triangle's
        // connect laid. A second (duplicate) edge over {m01, c} is the signature
        // of an implementation that split the adjacent-holding carrier anyway.
        let m01 = geom.verts[0];
        let mut spans = 0;
        let mut disk = mesh.disk_edges(m01);
        while let Some(edge) = disk.next(&mesh) {
            if mesh.edge_vert_keys(edge).contains(&c) {
                spans += 1;
            }
        }
        assert_eq!(spans, 1, "one m01 - c edge, laid by the triangle");

        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(shapes, vec![3, 3, 3, 4], "no 2-gon among the fragments");
    }

    #[test]
    fn carved_away_template_is_abandoned_wholesale() {
        // §7.0.3 — the equal-corner-count tie. Both 5-rings carry `B`'s first
        // chord `m01 - v2`, the tie falls to the face the fan of `m01` yields
        // first (`A`, attached to the cut edge first), and `B`'s own connect
        // therefore carves its *neighbour* down to the triangle {m01, v1, v2}.
        // The one-edge pattern reads `v3` from position 3, which a triangle does not
        // have, so `A`'s template lays **nothing** — not even the `m01 - v3` chord,
        // whose carrier at that moment would hold it on a perfectly splittable
        // diagonal.
        //
        // Three rules have to be right to land V 6 / E 9 / F 4, and each failure
        // gives E 10 / F 5 instead: the reverse apply order, the tie-break, and
        // abandonment (a snapshotted pair list lays `m01 - v3`).
        let (mut mesh, [v0, v1, v2, v3, v4], e01) = quad_quad_shared_two_edges();

        let geom = match mesh.subdivide_edges(&[e01], SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };
        let m = geom.verts[0];

        assert_eq!(
            counts(&mesh),
            (6, 9, 4),
            "only two of the four nominated connects exist"
        );

        // The fragment set is the load-bearing assertion: all three failure modes
        // share the same V/E/F *and* the same face-shape multiset.
        let sorted = |vs: &[VertexKey]| {
            let mut ids: Vec<usize> = vs.iter().map(|v| v.as_usize()).collect();
            ids.sort_unstable();
            ids
        };
        let mut fragments: Vec<Vec<usize>> = mesh
            .face_keys()
            .into_iter()
            .map(|f| sorted(&mesh.face_vert_keys(f)))
            .collect();
        fragments.sort_unstable();

        let mut expected: Vec<Vec<usize>> = vec![
            sorted(&[m, v1, v2]),     // what `A` shrank to
            sorted(&[v0, m, v2, v3]), // the fragment `B`'s chord carved off `A`
            sorted(&[m, v0, v4]),     // `B`'s second chord
            sorted(&[v1, m, v4, v2]), // what `B` kept
        ];
        expected.sort_unstable();
        assert_eq!(fragments, expected, "the pinned fragment set");

        // `m01 - v3` was never nominated, so no edge spans that pair.
        assert!(
            mesh.query_edge_exists(m, v3).is_none(),
            "the abandoned template lays nothing at all"
        );
    }

    #[test]
    fn resplit_mark_is_stamped_on_record_not_on_work_laid() {
        // §1 / §4.4 — the mark means "the dispatcher recorded this face", never
        // "this face was re-split", and it is never revoked. Two faces exercise
        // the two ways that comes apart, and both are pinned in `geom.out`.
        //
        // (a) An **abandoned** template. On the tie fixture, `A`'s template lays
        // nothing (it was carved to a triangle before its turn) — and still
        // carries its mark, alongside `B`, which did split.
        let (mut mesh, _corners, e01) = quad_quad_shared_two_edges();
        let geom = match mesh.subdivide_edges(&[e01], SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };
        assert_eq!(
            geom.geom().faces.len(),
            2,
            "both 5-rings were recorded, so both are marked — even the abandoned one"
        );

        // (b) A **template-less** face the fallback then declines: the pentagon of
        // the pillow has one cut edge, and no pattern claims an n-gon at any cut
        // count other than two. It is recorded (its cut count is non-zero), so it
        // is marked, and it stays a flat-cornered 6-gon.
        let (mut mesh, _corners, e_ab, _e_bc) = quad_pentagon_shared_two_edges();
        let geom = match mesh.subdivide_edges(&[e_ab], SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };
        let pentagon = mesh
            .face_keys()
            .into_iter()
            .find(|&f| mesh.face_len(f) == 6)
            .expect("the pentagon survives, un-re-split");
        assert!(
            geom.geom().faces.contains(&pentagon),
            "'marked' and 're-split' come apart: a one-cut n-gon is marked and left flat"
        );
        assert_eq!(geom.geom().faces.len(), 2, "one mark per recorded face");
    }

    #[test]
    fn flat_corner_guard_keeps_the_mark_off_the_fallback_only() {
        // §1 / §4.3.1 — the one thing that keeps the mark off a cut face is the
        // guard, and only on a face no template claimed. The same flat-cornered
        // quad under INNERVERT matches a template, so it is recorded, marked, and
        // re-split (V 7 / E 9 / F 3) — with `c` landing exactly on `v1` and the
        // corner fragment zero-area, which is the correct pinned output (§8).
        let mut mesh = LoopMesh::new();
        let face = flat_corner_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

        let geom = match mesh.subdivide_edges(
            &[e01, e12],
            SubdivideParams::default().quad_corner_type(QuadCornerType::InnerVert),
        ) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };
        assert_eq!(
            counts(&mesh),
            (7, 9, 3),
            "the guard never gates a template row"
        );
        assert_eq!(
            geom.geom().faces.len(),
            1,
            "a guard-hit *template* face is recorded and marked all the same"
        );
    }

    #[test]
    fn dropped_connect_precondition_is_upstream_of_a_template_carrier_contest() {
        // §7.1's box — the precondition reaches beyond the fallback's own fragment
        // count. Cut both shared edges of the pillow under INNERVERT. The triangle
        // (face 1, so applied first, §7.0.3(a)) is a §6.2 fallback and **drops**:
        // its two cut edges have a second common face, the quad. It therefore
        // stays a whole 5-ring, and mints no small fragments.
        //
        // The quad's INNERVERT template then nominates the same `m_ab - m_bc` pair.
        // §7.0.1's search is mesh-wide and adjacency-blind, so it takes the
        // fewest-corners carrier — the untouched triangle (5 corners against the
        // quad's own 6) — which holds the pair non-adjacent, on either side of `b`.
        // The corner cut lands **in the neighbour**, `c` is born there, and the
        // quad's own ring is never touched: its `c - v3` spoke has no carrier at
        // all (nothing holds both `c` and `d`), so it is a §7.0.2 no-op and the
        // quad comes out a whole hexagon. V 7 / E 9 / F 3.
        //
        // Had the triangle split itself, that same contest would have been decided
        // by *its* 3-ring fragment instead — a different mesh. Which is exactly why
        // §7.1 says to implement the precondition before chasing a carrier
        // divergence: a missing precondition looks like a mis-targeted template.
        let (mut mesh, [_a, b, _c, d], e_ab, e_bc) = quad_triangle_shared_two_edges();

        let geom = match mesh.subdivide_edges(
            &[e_ab, e_bc],
            SubdivideParams::default().quad_corner_type(QuadCornerType::InnerVert),
        ) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            counts(&mesh),
            (7, 9, 3),
            "two rim midpoints plus `c`; the corner cut halved by `c`; the triangle split"
        );

        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(
            shapes,
            vec![4, 5, 6],
            "the quad stays a whole hexagon; the carved triangle is the corner quad + a 5-ring"
        );

        // `c` was born on the corner cut, so no *direct* m_ab - m_bc edge survives,
        // and `c` is a corner of the neighbour's fragments — never of the quad.
        let (m_ab, m_bc) = (geom.verts[0], geom.verts[1]);
        assert!(
            mesh.query_edge_exists(m_ab, m_bc).is_none(),
            "the corner cut was split by `c`"
        );
        assert_eq!(
            geom.inner_verts.len(),
            3,
            "two rim midpoints and the one inner vert `c`"
        );
        let c_inner = geom.inner_verts[2];
        assert!(
            mesh.query_edge_exists(c_inner, d).is_none(),
            "the far-corner spoke has no carrier: no face holds both `c` and `v3`"
        );

        let hexagon = mesh
            .face_keys()
            .into_iter()
            .find(|&f| mesh.face_len(f) == 6)
            .expect("the quad survives as a hexagon");
        let hexagon_verts = mesh.face_vert_keys(hexagon);
        assert!(
            hexagon_verts.contains(&b) && !hexagon_verts.contains(&c_inner),
            "the template's own face was never carved: `c` is a corner of the neighbour's \
             fragments alone"
        );

        assert_eq!(
            geom.faces.len(),
            2,
            "both faces were recorded in pass one, and the drop revokes no mark"
        );
    }

    #[test]
    fn strip_lays_nothing_on_a_triangle_a_corner_type_altered() {
        // The mirror of the test above: the triangle is face 0, so the quad is
        // applied first. Its corner cut `m_ab - m_bc` lands on the triangle, whose
        // rim loses `b` and gains the quad's inner vert: five corners again.
        //
        // The triangle is a strip face, and its rim reads `m_bc, inner, m_ab`. The strip
        // looks for the second run two positions on from the first, so it pairs the two
        // midpoints. It drops the pair (§7.1.1): the quad carries both verts.
        // V 7 / E 9 / F 3.
        let (mut mesh, [_a, _b, _c, _d], e_ab, e_bc) = triangle_quad_shared_two_edges();

        let geom = match mesh.subdivide_edges(
            &[e_ab, e_bc],
            SubdivideParams::default().quad_corner_type(QuadCornerType::InnerVert),
        ) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            counts(&mesh),
            (7, 9, 3),
            "the quad's corner cut + its inner vert, and nothing from the triangle"
        );

        let (m_ab, m_bc) = (geom.verts[0], geom.verts[1]);
        assert!(
            mesh.query_edge_exists(m_ab, m_bc).is_none(),
            "the corner cut was split by `c`, and the strip lays nothing"
        );

        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(
            shapes,
            vec![4, 5, 6],
            "the quad stays a whole hexagon, the triangle has five corners again, and \
             the piece at `b` has four"
        );

        assert_eq!(
            geom.inner_verts.len(),
            3,
            "two rim midpoints and the one inner vert `c`"
        );
        assert_eq!(
            geom.faces.len(),
            2,
            "both faces were recorded, and laying nothing revokes no mark"
        );
    }

    #[test]
    fn grid_fill_bar_lands_in_the_neighbour_the_precondition_left_whole() {
        // §7.1's box / §5.4 — the same lesson as the INNERVERT pillow, on the grid
        // fill's *bar*. `A` (face 0) has all four edges cut and is a §5.4 grid
        // fill. `B` (face 1) shares exactly two of those cut edges, opposite in its
        // own ring, so it is a §5.2 fallback — and it **drops**: both its cut edges
        // bound `A` as well. Applying first (pass three is reversed), it lays
        // nothing and stays a whole 6-ring.
        //
        // `A`'s bar `m01 - m23` then goes to the fewest-corners carrier, which is
        // that intact 6-ring `B` (6 < A's own 8), and it holds the pair on a
        // diagonal: the bar is laid **in the neighbour**, the centre vert `c` is
        // born there, and `A`'s two remaining spokes have no carrier (nothing holds
        // both `c` and `m12` / `m30`), so they are §7.0.2 no-ops. `A` therefore
        // comes out a whole octagon with no grid at all. V 9 / E 12 / F 3.
        let (mut mesh, [v0, v1, v2, v3]) = quad_quad_shared_two_opposite_edges();
        let a = mesh.face_keys()[0];
        let b = mesh.face_keys()[1];
        let edges = [
            mesh.query_edge_exists(v0, v1).unwrap(),
            mesh.query_edge_exists(v1, v2).unwrap(),
            mesh.query_edge_exists(v2, v3).unwrap(),
            mesh.query_edge_exists(v3, v0).unwrap(),
        ];

        let geom = match mesh.subdivide_edges(&edges, SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            counts(&mesh),
            (9, 12, 3),
            "four rim midpoints, the centre vert, and the halved bar — all inside B"
        );
        assert_eq!(
            mesh.face_len(a),
            8,
            "A keeps its whole octagon ring: its bar was laid in the neighbour"
        );
        assert_eq!(
            geom.inner_verts.len(),
            5,
            "four rim midpoints plus the one centre vert the bar's split minted"
        );
        let centre = geom.inner_verts[4];
        assert!(
            !mesh.face_vert_keys(a).contains(&centre),
            "the centre vert is a corner of the neighbour's fragments, never of A"
        );
        assert!(
            mesh.face_keys().iter().all(|&f| mesh.face_len(f) >= 3),
            "no degenerate 2-gon anywhere"
        );
        assert!(
            geom.faces.contains(&a) && geom.faces.contains(&b),
            "both faces were recorded — dropping every connect revokes no re-split mark (§4.4)"
        );
        assert_eq!(
            geom.faces.len(),
            3,
            "the two re-split marks, plus the one fragment the bar minted inside B \
             (§1: a grid fill's fragments are inner faces; the one that kept B's handle \
             is already the mark)"
        );
    }

    /// §7.1 — the shape that arbitrates *when* the dropped-connect precondition is
    /// decided. `G` is a quad `(v0, v1, v2, v3)` with all four edges cut, so it is
    /// a §5.4 grid fill. `F` is a **7-gon** sharing exactly `G`'s two *opposite*
    /// edges `{v0,v1}` and `{v2,v3}`, its other five being its own — so `F` has
    /// `cut_count = 2`, matches no template, and is the §7.1 fallback. Both shared
    /// edges keep radial length 2; nothing here is degenerate.
    ///
    /// The 7-gon is the load-bearing choice. Post-cut `F` carries 9 corners against
    /// `G`'s 8, so `G` wins the carrier contest for its own `m01 - m23` bar
    /// (§7.0.1, strictly fewest corners) and `F` is never carved — while `G`'s grid
    /// leaves **no** fragment holding both `m01` and `m23`. That is what makes the
    /// shape discriminating: §7.1.2's *reduction* (`F`'s two cut edges have a second
    /// common face, namely `G`, so drop) and §7.1.1's live-mesh query disagree here,
    /// and the live query's answer swings with the apply schedule — pass three
    /// applies in reverse face-index order (§4.4), so whichever face was created
    /// second goes first.
    ///
    /// `create_grid_first` flips exactly that. Returns `(mesh, [v0..v3], f)`.
    fn grid_quad_and_ngon_on_two_opposite_edges(
        create_grid_first: bool,
    ) -> (LoopMesh, [VertexKey; 4], FaceKey) {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(2.0, 2.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 2.0, 0.0));
        // The 7-gon's own three corners, folded off the quad's plane so it reads as
        // a pocket hanging from the two shared edges.
        let p = mesh.create_vertex(Vec3::new(3.5, -0.5, -1.5));
        let q = mesh.create_vertex(Vec3::new(3.5, 2.5, -1.5));
        let r = mesh.create_vertex(Vec3::new(-1.5, 1.0, -1.5));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e2q = mesh.create_edge([v2, q], EdgeCreateFlags::NONE);
        let eqp = mesh.create_edge([q, p], EdgeCreateFlags::NONE);
        let ep1 = mesh.create_edge([p, v1], EdgeCreateFlags::NONE);
        let e0r = mesh.create_edge([v0, r], EdgeCreateFlags::NONE);
        let er3 = mesh.create_edge([r, v3], EdgeCreateFlags::NONE);

        // `F` walks the two shared edges against `G`'s winding, so the pair is
        // consistently wound and every radial cycle stays length 2.
        let f_verts = [v3, v2, q, p, v1, v0, r];
        let f_edges = [e23, e2q, eqp, ep1, e01, e0r, er3];
        let g_verts = [v0, v1, v2, v3];
        let g_edges = [e01, e12, e23, e30];

        let f = if create_grid_first {
            mesh.face_create(&g_verts, &g_edges, FaceCreateFlags::NONE);
            mesh.face_create(&f_verts, &f_edges, FaceCreateFlags::NONE)
        } else {
            let f = mesh.face_create(&f_verts, &f_edges, FaceCreateFlags::NONE);
            mesh.face_create(&g_verts, &g_edges, FaceCreateFlags::NONE);
            f
        };
        (mesh, [v0, v1, v2, v3], f)
    }

    #[test]
    fn strip_precondition_drops_connect_while_the_cooccupant_is_whole() {
        // §7.1.1 / §7.1.2, first row of the table — the grid is created first, so
        // `F` is applied first (pass three reverses the record order, §4.4) and
        // reads a mesh in which `G` is still an intact quad carrying both `m01` and
        // `m23`. A face other than the one being re-split holds the pair, so the
        // connect is **dropped** and `F` stays a whole 9-ring.
        //   V 12 = 4 quad corners + 3 of the 7-gon's own + 4 rim midpoints + centre
        //   E 17 = 8 halved rim + 5 private + the halved bar + 2 spokes
        //   F  5 = the grid's 4 + the whole 7-gon
        let (mut mesh, [v0, v1, v2, v3], f) = grid_quad_and_ngon_on_two_opposite_edges(true);
        let edges = [
            mesh.query_edge_exists(v0, v1).unwrap(),
            mesh.query_edge_exists(v1, v2).unwrap(),
            mesh.query_edge_exists(v2, v3).unwrap(),
            mesh.query_edge_exists(v3, v0).unwrap(),
        ];

        let geom = match mesh.subdivide_edges(&edges, SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            counts(&mesh),
            (12, 17, 5),
            "the grid's 4 fragments and the whole 7-gon — the strip laid no chord"
        );
        assert_eq!(
            mesh.face_len(f),
            9,
            "the 7-gon keeps its whole ring, its two rim midpoints as flat corners"
        );
        assert_eq!(
            geom.inner_edges.len(),
            4,
            "the grid's four spokes and nothing from the dropped strip"
        );
        assert!(
            geom.faces.contains(&f),
            "the dropped 7-gon keeps its re-split mark — a drop revokes no mark (§4.4)"
        );

        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(shapes, vec![4, 4, 4, 4, 9], "the pinned fragment shapes");
    }

    #[test]
    fn strip_precondition_lays_connect_after_the_cooccupant_shatters() {
        // §7.1.1 / §7.1.2, second row — the *same shape*, the other creation order,
        // and a different mesh. The 7-gon is created first, so `G` is applied first
        // and has already grid-filled by the time `F` is reached: its bar `m01 -
        // m23` has itself been halved and **no surviving cell holds both** of `F`'s
        // cut verts. Nothing other than `F` carries the pair, so the connect is
        // **laid** and `F` is carved into a 5-gon + 6-gon. V 12 / E 18 / F 6.
        //
        // This is what makes the query a live-mesh one. Decide it in pass one off
        // the input topology (`F`'s two cut edges do have a second common face,
        // `G`) and this order gives the row above instead — a different operator
        // (§7.1.2), not a shortcut.
        let (mut mesh, [v0, v1, v2, v3], f) = grid_quad_and_ngon_on_two_opposite_edges(false);
        let edges = [
            mesh.query_edge_exists(v0, v1).unwrap(),
            mesh.query_edge_exists(v1, v2).unwrap(),
            mesh.query_edge_exists(v2, v3).unwrap(),
            mesh.query_edge_exists(v3, v0).unwrap(),
        ];

        let geom = match mesh.subdivide_edges(&edges, SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            counts(&mesh),
            (12, 18, 6),
            "the grid's 4 fragments plus the 7-gon's two — the strip laid its chord"
        );

        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(
            shapes,
            vec![4, 4, 4, 4, 5, 6],
            "the 7-gon banded in two; a 9-ring here is a verdict taken off the input \
             topology instead of the live mesh"
        );

        // The chord is the fallback's own, so it is inner-marked — the grid's four
        // spokes plus this one.
        assert_eq!(
            geom.inner_edges.len(),
            5,
            "§7.1's output-slot note: the laid strip connect is inner-marked"
        );
        assert!(
            geom.faces.contains(&f),
            "the re-split face keeps its mark either way"
        );
    }

    /// §7.1.3 — the shape on which the verdict differs **between two pairs of one
    /// face**, so a face comes out partially stripped. `G` is the unit-square quad
    /// with all four edges cut (a §5.4 / §9.5.1 grid fill); `F` is a hexagon on
    /// `G`'s two **adjacent** edges `{v0,v1}` and `{v1,v2}`, folded away from `G`'s
    /// plane, so `v1` is a valence-2 pillow corner and `F` has `cut_count = 2` with
    /// its two cut edges meeting at a right angle (the §4.3.1 flat-corner guard is
    /// nowhere near firing).
    ///
    /// Once `G` has grid-filled, exactly **one** of its `(N+1)²` cells touches both
    /// shared rims — the corner cell at `v1` — and it carries exactly the cut vert
    /// of each rim that is *nearest* `v1`. `F`'s outside-in pairing puts those two
    /// in the **same** pair, so exactly one of `F`'s `N` pairs is co-held and the
    /// other `N - 1` fire.
    ///
    /// `create_grid_first` decides who applies first (pass three reverses the record
    /// order, so the face created *second* goes first). Returns
    /// `(mesh, [v0..v3], f, [p, q, r])`, the last being the hexagon's own corners —
    /// the marker by which its fragments are told from the grid's cells.
    fn grid_quad_and_hexagon_on_two_adjacent_edges(
        create_grid_first: bool,
    ) -> (LoopMesh, [VertexKey; 4], FaceKey, [VertexKey; 3]) {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        // The hexagon's own three corners, folded below `G`'s plane.
        let p = mesh.create_vertex(Vec3::new(1.5, 1.5, -1.0));
        let q = mesh.create_vertex(Vec3::new(0.5, -1.0, -1.0));
        let r = mesh.create_vertex(Vec3::new(-0.5, -0.5, -1.0));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e2p = mesh.create_edge([v2, p], EdgeCreateFlags::NONE);
        let epq = mesh.create_edge([p, q], EdgeCreateFlags::NONE);
        let eqr = mesh.create_edge([q, r], EdgeCreateFlags::NONE);
        let er0 = mesh.create_edge([r, v0], EdgeCreateFlags::NONE);

        // `F` walks the two shared edges against `G`'s winding, so both radial
        // cycles stay length 2 and the pair is consistently wound.
        let f_verts = [v2, v1, v0, r, q, p];
        let f_edges = [e12, e01, er0, eqr, epq, e2p];
        let g_verts = [v0, v1, v2, v3];
        let g_edges = [e01, e12, e23, e30];

        let f = if create_grid_first {
            mesh.face_create(&g_verts, &g_edges, FaceCreateFlags::NONE);
            mesh.face_create(&f_verts, &f_edges, FaceCreateFlags::NONE)
        } else {
            let f = mesh.face_create(&f_verts, &f_edges, FaceCreateFlags::NONE);
            mesh.face_create(&g_verts, &g_edges, FaceCreateFlags::NONE);
            f
        };
        (mesh, [v0, v1, v2, v3], f, [p, q, r])
    }

    /// The hexagon's fragment shapes after the subdivide, sorted. `F`'s fragments
    /// are exactly the faces built only from `F`'s post-cut rim verts — the strip
    /// mints no vert of its own, while **every** cell of `G`'s grid carries at least
    /// one vert `F` never had (an interior lattice node, or a cut vert of one of
    /// `G`'s two unshared rims). Reading them off `F`'s three private corners
    /// instead would miss the corner band, whose verts all sit on the shared rims.
    fn hexagon_fragment_shapes(mesh: &LoopMesh, rim: &[VertexKey]) -> Vec<usize> {
        let mut shapes: Vec<usize> = mesh
            .face_keys()
            .into_iter()
            .filter(|&face| mesh.face_vert_keys(face).iter().all(|v| rim.contains(v)))
            .map(|face| mesh.face_len(face))
            .collect();
        shapes.sort_unstable();
        shapes
    }

    /// Runs the subdivide and returns `F`'s **post-cut rim** alongside it: its six
    /// original corners plus the `2N` cut verts of the two shared edges, which are
    /// the first `2N` entries of `geom.verts` (the split verts are recorded in the
    /// mesh's edge order, and the fixture creates the two shared edges first).
    fn subdivide_the_adjacent_pillow(
        create_grid_first: bool,
        cuts: u32,
    ) -> (LoopMesh, SubdivideGeom, FaceKey, Vec<VertexKey>) {
        let (mut mesh, [v0, v1, v2, v3], f, [p, q, r]) =
            grid_quad_and_hexagon_on_two_adjacent_edges(create_grid_first);
        let edges = [
            mesh.query_edge_exists(v0, v1).unwrap(),
            mesh.query_edge_exists(v1, v2).unwrap(),
            mesh.query_edge_exists(v2, v3).unwrap(),
            mesh.query_edge_exists(v3, v0).unwrap(),
        ];
        let geom = match mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(cuts)) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        let mut rim = vec![v0, v1, v2, p, q, r];
        rim.extend_from_slice(&geom.verts[..2 * cuts as usize]);
        (mesh, geom, f, rim)
    }

    #[test]
    fn strip_precondition_partially_strips_a_face() {
        // §7.1.3 — the rule's granularity, and the death of "one boolean per face".
        // `G` is created *second*, so it applies first (pass three reverses the
        // record order) and grid-fills. `F` then asks its `N` pairs *independently*
        // and gets **different answers**: the innermost pair (the two cut verts
        // nearest the pillow corner `v1`) is still co-held by `G`'s corner cell and
        // drops, while every other pair is free and fires. `F` therefore comes out
        // with `N` fragments — neither `N + 1` nor `1`.
        //
        //   N = 2: F -> [5, 7]      V 19 / E 29 / F 11
        //   N = 3: F -> [4, 5, 7]   V 28 / E 46 / F 19
        //
        // The dropped count stays at **one** as `N` grows, because exactly one cell
        // of the grid touches both shared rims.
        for (cuts, expected_counts, expected_f) in [
            (2u32, (19, 29, 11), vec![5usize, 7]),
            (3, (28, 46, 19), vec![4, 5, 7]),
        ] {
            let (mesh, geom, f, rim) = subdivide_the_adjacent_pillow(false, cuts);
            let n = cuts as usize;

            assert_eq!(
                counts(&mesh),
                expected_counts,
                "cuts = {cuts}: the grid's (N+1)^2 cells plus F's N fragments"
            );

            // The discriminator: F's own fragment shapes. A per-face boolean gives
            // either one 6 + 2N ring or N + 1 fragments; the truth is N.
            assert_eq!(
                hexagon_fragment_shapes(&mesh, &rim),
                expected_f,
                "cuts = {cuts}: F is PARTIALLY stripped — {} of its {n} pairs laid",
                n - 1
            );
            assert!(
                mesh.face_keys().contains(&f),
                "cuts = {cuts}: F keeps its handle (the parent retains the inner band)"
            );

            // Slot check: the grid's spokes plus exactly the N - 1 connects F laid.
            let grid_inner_edges = 2 * n * (n + 1);
            assert_eq!(
                geom.inner_edges.len(),
                grid_inner_edges + (n - 1),
                "cuts = {cuts}: a dropped connect is laid nowhere and marked nowhere"
            );
        }
    }

    #[test]
    fn strip_precondition_partial_stripping_is_order_dependent() {
        // §7.1.5 — the contrast that shows the partial strip is a fact about the
        // *live* mesh, not the input. Create `F` second and it applies first, while
        // `G` is still an intact quad carrying **both** endpoints of every one of
        // `F`'s pairs — so all `N` drop and `F` stays whole. Same input topology as
        // the test above, same `cuts`, different mesh: the verdict is legitimately
        // creation-order-dependent, and no property of the input can see it.
        //
        //   N = 2: V 19 / E 28 / F 10   (against 19 / 29 / 11 the other way)
        //   N = 3: V 28 / E 44 / F 17   (against 28 / 46 / 19)
        for (cuts, expected_counts) in [(2u32, (19, 28, 10)), (3, (28, 44, 17))] {
            let (mesh, geom, f, _rim) = subdivide_the_adjacent_pillow(true, cuts);
            let n = cuts as usize;

            assert_eq!(
                counts(&mesh),
                expected_counts,
                "cuts = {cuts}: F applied first, so every pair is co-held by the whole G"
            );
            assert_eq!(
                mesh.face_len(f),
                6 + 2 * n,
                "cuts = {cuts}: F keeps its whole ring, its 2N cut verts flat on the rim"
            );
            assert_eq!(
                geom.inner_edges.len(),
                2 * n * (n + 1),
                "cuts = {cuts}: the grid's spokes alone — the strip laid nothing"
            );
        }
    }

    #[test]
    fn strip_precondition_a_fragment_suppresses_a_connect_as_the_parent_would() {
        // §7.1.3's control row. At `cuts = 1` the pillow's single pair *is* the
        // corner cell's pair, so the connect is dropped in **both** orders and the
        // two readings coincide: V 12 / E 16 / F 5, F a whole 8-ring.
        //
        // It is the row worth pinning precisely because the live query is not a
        // licence to fire — a surviving *fragment* holding the pair suppresses the
        // connect exactly as the intact parent would. The query asks "does anything
        // hold both of these verts right now?", never "did my original neighbour
        // survive?".
        for create_grid_first in [true, false] {
            let (mesh, _geom, f, _rim) = subdivide_the_adjacent_pillow(create_grid_first, 1);

            assert_eq!(
                counts(&mesh),
                (12, 16, 5),
                "create_grid_first = {create_grid_first}: the grid's 4 cells + the whole hexagon"
            );
            assert_eq!(
                mesh.face_len(f),
                8,
                "create_grid_first = {create_grid_first}: the corner cell holds the sole \
                 pair, so the connect drops even after G has shattered"
            );
        }
    }

    /// A convex pentagon, wide enough that no rim corner is anywhere near
    /// straight (so the §4.3.1 guard never fires on it).
    fn unit_pentagon(mesh: &mut LoopMesh) -> FaceKey {
        create_face_from_verts(
            mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(3.0, 2.0, 0.0),
                Vec3::new(1.0, 3.0, 0.0),
                Vec3::new(-1.0, 2.0, 0.0),
            ],
        )
    }

    #[test]
    fn ngon_two_edges_strip_at_single_cut() {
        // §7.1 / §4.3 — an n-gon has no template at any cut count, so a pentagon
        // with exactly two cut edges is the generic strip's, and at `cuts = 1` the
        // strip is one connect: V 5->7 (2 rim cut verts), E 5->8 (2 halved + 1
        // connect), 1 pentagon -> 2 fragments.
        let mut mesh = LoopMesh::new();
        let face = unit_pentagon(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e23 = mesh.query_edge_exists(fv[2], fv[3]).unwrap();

        let geom = match mesh.subdivide_edges(&[e01, e23], SubdivideParams::default()) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(
            counts(&mesh),
            (7, 8, 2),
            "pentagon, two cut edges: N + 1 = 2"
        );

        let m01 = find_vert_at(&mesh, Vec3::new(1.0, 0.0, 0.0));
        let m23 = find_vert_at(&mesh, Vec3::new(2.0, 2.5, 0.0));
        assert!(
            mesh.query_edge_exists(m01, m23).is_some(),
            "the strip's lone connect joins the two cut verts"
        );

        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(
            shapes,
            vec![4, 5],
            "the connect bands the rim into 4-gon + 5-gon"
        );

        // §7.1 output-slot note — the fallback is the one non-grid path that
        // inner-marks a connecting edge.
        assert_eq!(
            (
                geom.geom_inner().verts.len(),
                geom.geom_inner().edges.len(),
                geom.geom_inner().faces.len()
            ),
            (2, 1, 0),
            "geom_inner.out is 2N verts / N edges / 0 faces at N = 1"
        );
    }

    #[test]
    fn ngon_one_edge_is_never_re_split() {
        // §4.3 — the corollary that keeps the fallback honest: it fires at
        // `cut_count = 2` and nowhere else. A pentagon with *one* cut edge (at any
        // `cuts`) is left as a single flat-cornered n-gon, never fanned.
        for cuts in [1, 3] {
            let mut mesh = LoopMesh::new();
            let face = unit_pentagon(&mut mesh);
            let fv = mesh.face_vert_keys(face);
            let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();

            mesh.subdivide_edges(&[e01], SubdivideParams::default().cuts(cuts));

            let n = cuts as usize;
            assert_eq!(
                counts(&mesh),
                (5 + n, 5 + n, 1),
                "one-cut n-gon stays flat at cuts = {cuts}"
            );
        }
    }

    #[test]
    fn quad_two_opposite_edges_cuts3_strip() {
        // §9.5.3.3 — the strip at `cuts = 3`: three connects, four fragments, and
        // no odd/even asymmetry. V 4->10, E 4->13 (8 segments + 3 connects), F 4.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e23 = mesh.query_edge_exists(fv[2], fv[3]).unwrap();

        let geom = match mesh.subdivide_edges(&[e01, e23], SubdivideParams::default().cuts(3)) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(counts(&mesh), (10, 13, 4), "two-opposite quad at N = 3");

        // The outside-in zip is the whole content of the pattern, and this is what
        // discriminates it: the three connects run *straight across* the quad,
        // pairing each bottom cut vert with the top one directly above it. A
        // same-index zip would cross them into an hourglass instead.
        for x in [0.5f32, 1.0, 1.5] {
            let bottom = find_vert_at(&mesh, Vec3::new(x, 0.0, 0.0));
            let top = find_vert_at(&mesh, Vec3::new(x, 2.0, 0.0));
            assert!(
                mesh.query_edge_exists(bottom, top).is_some(),
                "the strip pairs the runs outside-in, so the connect at x = {x} is vertical"
            );
        }

        assert!(
            mesh.face_keys().iter().all(|&f| mesh.face_len(f) == 4),
            "four quad bands"
        );
        assert_eq!(
            (
                geom.geom_inner().verts.len(),
                geom.geom_inner().edges.len(),
                geom.geom_inner().faces.len()
            ),
            (6, 3, 0),
            "geom_inner.out is 2N verts / N edges / 0 faces at N = 3"
        );
        assert_eq!(geom.faces.len(), 1, "geom.out: one re-split mark");
    }

    #[test]
    fn tri_two_edges_cuts3_strip() {
        // §9.5.3.3 — the same strip on a triangle, whose two cut edges *share* a
        // corner: the runs still zip outside-in, giving N + 1 = 4 fragments (a
        // corner triangle plus three bands). V 3->9, E 3->12, F 4.
        let mut mesh = LoopMesh::new();
        let face = unit_tri(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

        let geom = match mesh.subdivide_edges(&[e01, e12], SubdivideParams::default().cuts(3)) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };

        assert_eq!(counts(&mesh), (9, 12, 4), "two-edge triangle at N = 3");

        // The innermost connect walls the shared corner v1 off as a triangle; the
        // other two band the rest. Outside-in pairing means the cut vert nearest
        // v1 on one edge joins the one nearest v1 on the other.
        let mut shapes: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        shapes.sort_unstable();
        assert_eq!(shapes, vec![3, 4, 4, 4], "corner triangle + three bands");

        assert_eq!(
            (
                geom.geom_inner().verts.len(),
                geom.geom_inner().edges.len(),
                geom.geom_inner().faces.len()
            ),
            (6, 3, 0),
            "the strip inner-marks each connect it lays"
        );
    }

    #[test]
    fn quad_two_adjacent_straight_cut_cuts2_strip() {
        // §9.5.3.3 — the default `STRAIGHT_CUT` two-adjacent quad is the same
        // fallback at `cuts = 2`: V 8 / E 10 / F 3, two connects, three fragments.
        // The guard's verdict is threaded through this row, so a *flat*-cornered
        // quad in the same configuration stays whole (the contrast below).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

        mesh.subdivide_edges(&[e01, e12], SubdivideParams::default().cuts(2));
        assert_eq!(counts(&mesh), (8, 10, 3), "adjacent STRAIGHT_CUT at N = 2");

        let mut mesh = LoopMesh::new();
        let face = flat_corner_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

        let geom = match mesh.subdivide_edges(&[e01, e12], SubdivideParams::default().cuts(2)) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("subdivide ran"),
        };
        assert_eq!(
            counts(&mesh),
            (8, 8, 1),
            "the guard is cuts-independent: the flat-cornered strip lays nothing"
        );
        // §4.3.1 / §4.4 — and the limb that actually carries that behaviour is the
        // *dispatch scan*, which refuses to record a guarded template-less face at
        // all. The absent re-split mark is what pins it: the apply pass's own
        // `flat_corner` read is belt-and-braces on a face that never gets there.
        assert!(
            geom.geom().faces.is_empty(),
            "a guarded fallback face is never recorded, so it carries no re-split mark"
        );
        assert!(
            !geom.geom().faces.contains(&face),
            "the guarded face itself is absent from geom.out"
        );
    }

    #[test]
    fn ngon_two_edges_strip_at_multicut() {
        // §7.1 / §9.5.3.3 — the row's own intersection: an n-gon (no template at
        // any cut count) at `cuts >= 2`. The pentagon's two cut edges give two runs
        // of N, zipped outside-in into N connects and N + 1 fragments — the strip
        // is face-size *and* N agnostic.
        for cuts in [2u32, 3] {
            let n = cuts as usize;
            let mut mesh = LoopMesh::new();
            let face = unit_pentagon(&mut mesh);
            let fv = mesh.face_vert_keys(face);
            let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
            let e23 = mesh.query_edge_exists(fv[2], fv[3]).unwrap();

            let geom =
                match mesh.subdivide_edges(&[e01, e23], SubdivideParams::default().cuts(cuts)) {
                    SubdivideResult::Ran(g) => g,
                    _ => panic!("subdivide ran"),
                };

            assert_eq!(
                counts(&mesh),
                (5 + 2 * n, 5 + 2 * n + n, n + 1),
                "pentagon, two cut edges at cuts = {cuts}: N + 1 fragments"
            );
            assert_eq!(
                (
                    geom.geom_inner().verts.len(),
                    geom.geom_inner().edges.len(),
                    geom.geom_inner().faces.len()
                ),
                (2 * n, n, 0),
                "geom_inner.out is 2N verts / N edges / 0 faces"
            );
            assert_eq!(geom.faces.len(), 1, "geom.out: one re-split mark");
        }

        // The zip's discriminator at N = 2, read off the geometry: the pentagon's
        // cut edges run x: 0->2 (y = 0) and x: 3->1 (y = 2 -> 3). Outside-in pairs
        // the cut vert nearest v0 on the first run with the one nearest v3 on the
        // second, so the two connects do not cross.
        let mut mesh = LoopMesh::new();
        let face = unit_pentagon(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e23 = mesh.query_edge_exists(fv[2], fv[3]).unwrap();
        mesh.subdivide_edges(&[e01, e23], SubdivideParams::default().cuts(2));

        let near_v0 = find_vert_at(&mesh, Vec3::new(2.0 / 3.0, 0.0, 0.0));
        let near_v1 = find_vert_at(&mesh, Vec3::new(4.0 / 3.0, 0.0, 0.0));
        let near_v2 = find_vert_at(&mesh, Vec3::new(3.0 - 2.0 / 3.0, 2.0 + 1.0 / 3.0, 0.0));
        let near_v3 = find_vert_at(&mesh, Vec3::new(3.0 - 4.0 / 3.0, 2.0 + 2.0 / 3.0, 0.0));
        assert!(
            mesh.query_edge_exists(near_v0, near_v3).is_some()
                && mesh.query_edge_exists(near_v1, near_v2).is_some(),
            "the runs zip outside-in; a same-index zip would cross the two connects"
        );
    }

    #[test]
    fn corner_strategy_claims_only_the_adjacent_two_cut_quad_at_multicut() {
        // §5.2 / §9.5.3.6 — the `quad_corner_type` templates claim the *adjacent*
        // two-cut quad and nothing else, and the adjacency predicate is what draws
        // the line. The strip would lay three pieces there...
        for (corner_type, adjacent_counts) in [
            (QuadCornerType::Fan, (8, 12, 5)),
            (QuadCornerType::Path, (8, 11, 4)),
            (QuadCornerType::InnerVert, (10, 14, 5)),
        ] {
            let mut mesh = LoopMesh::new();
            let face = unit_quad(&mut mesh);
            let fv = mesh.face_vert_keys(face);
            let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
            let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();

            mesh.subdivide_edges(
                &[e01, e12],
                SubdivideParams::default()
                    .cuts(2)
                    .quad_corner_type(corner_type),
            );
            assert_eq!(
                counts(&mesh),
                adjacent_counts,
                "{corner_type:?} claims the adjacent two-cut quad"
            );

            // ...while the *opposite* two-cut quad is claimed by no strategy at any
            // cut count, so it drops onto the strip regardless: two connects, three
            // fragments. A predicate that answered "adjacent" unconditionally would
            // lay the corner here too.
            let mut mesh = LoopMesh::new();
            let face = unit_quad(&mut mesh);
            let fv = mesh.face_vert_keys(face);
            let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
            let e23 = mesh.query_edge_exists(fv[2], fv[3]).unwrap();

            mesh.subdivide_edges(
                &[e01, e23],
                SubdivideParams::default()
                    .cuts(2)
                    .quad_corner_type(corner_type),
            );
            assert_eq!(
                counts(&mesh),
                (8, 10, 3),
                "{corner_type:?} claims nothing here: the opposite two-cut quad is the \
                 strip's at N = 2"
            );
        }
    }

    #[test]
    fn flat_corner_verdict_is_stamped_on_the_face() {
        // §4.3.1, white-box — the guard's verdict layer itself, independent of any
        // `cuts` value or dispatch consumer. `push_flat_corner_guard` decides on
        // the *input* edge directions, and the FLAT_CORNER bit is what the
        // fallback rows read.
        let straight = |mesh: &mut LoopMesh, edges: &[EdgeKey], face: FaceKey| -> bool {
            let (guard_layer, cut_layer, touched) = mesh.push_flat_corner_guard(edges);
            let verdict = mesh.face_op_flag_test(guard_layer, face, FLAT_CORNER);
            assert!(
                touched.contains(&face),
                "the guard enumerates the cut faces"
            );
            mesh.pop_edge_op_flag_layer(cut_layer);
            mesh.pop_face_op_flag_layer(guard_layer);
            verdict
        };

        // The two edges flanking the straight (180°) corner v1: collinear, guarded.
        let mut mesh = LoopMesh::new();
        let face = flat_corner_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();
        let e23 = mesh.query_edge_exists(fv[2], fv[3]).unwrap();
        assert!(
            straight(&mut mesh, &[e01, e12], face),
            "collinear cut edges sharing the straight corner are flagged"
        );
        // Opposite cut edges share no vertex, so no corner exists to be straight.
        assert!(
            !straight(&mut mesh, &[e01, e23], face),
            "opposite cut edges never trip the guard"
        );

        // 5° off straight is a real corner, inside the same face shape.
        let mut mesh = LoopMesh::new();
        let face = near_flat_corner_quad(&mut mesh, 5.0f32.to_radians());
        let fv = mesh.face_vert_keys(face);
        let e01 = mesh.query_edge_exists(fv[0], fv[1]).unwrap();
        let e12 = mesh.query_edge_exists(fv[1], fv[2]).unwrap();
        assert!(
            !straight(&mut mesh, &[e01, e12], face),
            "5° off straight is outside the collinearity tolerance"
        );
    }

    /// Move `folded_two_quads`' folded quad flat without a refresh: the cut
    /// edge `{v0, v1}` keeps its positions, and its stored endpoint normals stay
    /// the fold's, while the current geometry's normals are near +Z.
    fn flatten_fold_without_refresh(mesh: &mut LoopMesh, verts: &[VertexKey; 6]) {
        mesh.set_vertex_position(verts[4], Vec3::new(2.0, -0.5, 0.0));
        mesh.set_vertex_position(verts[5], Vec3::new(2.0, 1.0, 0.0));
    }

    fn inserted_positions(mesh: &LoopMesh, geom: &SubdivideGeom) -> Vec<Vec3> {
        geom.verts
            .iter()
            .map(|&v| mesh.vertex_position(v))
            .collect()
    }

    /// §9.1.1: smooth reads the endpoints' stored `v.no`. With the fold
    /// flattened but not refreshed, every inserted vert lands where it lands on
    /// the refreshed fold itself (same edge, same stored normals), off the
    /// chord — at `cuts = 1` and on the multi-cut path.
    #[test]
    fn smooth_reads_stale_stored_endpoint_normals() {
        for cuts in [1, 2] {
            let params = SubdivideParams::default()
                .cuts(cuts)
                .smooth(1.0)
                .smooth_falloff(SmoothFalloff::Linear);
            let (mut reference, _v, e_ref) = folded_two_quads(FRAC_PI_3);
            let reference_geom = match reference.subdivide_edges(&[e_ref], params) {
                SubdivideResult::Ran(g) => g,
                _ => panic!("expected Ran"),
            };
            let expected = inserted_positions(&reference, &reference_geom);
            assert!(
                expected.iter().any(|p| p.z.abs() > 1e-3),
                "cuts = {cuts}: the fold bows the cut off the chord"
            );

            let (mut mesh, verts, e01) = folded_two_quads(FRAC_PI_3);
            flatten_fold_without_refresh(&mut mesh, &verts);
            let geom = match mesh.subdivide_edges(&[e01], params) {
                SubdivideResult::Ran(g) => g,
                _ => panic!("expected Ran"),
            };
            let got = inserted_positions(&mesh, &geom);
            assert_eq!(got.len(), expected.len());
            for (got, want) in got.iter().zip(&expected) {
                assert!(
                    got.distance(*want) < 1e-6,
                    "cuts = {cuts}: {got:?} != {want:?} from the stored normals"
                );
            }
        }
    }

    /// §9.2.3: the fractal basis reads the endpoints' stored `v.no`. With the
    /// fold flattened but not refreshed, `along_normal = 1` jitters the cut
    /// edge's verts exactly as on the refreshed fold.
    #[test]
    fn fractal_reads_stale_stored_endpoint_normals() {
        let params = SubdivideParams::default()
            .fractal(1.0)
            .along_normal(1.0)
            .seed(1);
        let edge_verts = |mesh: &LoopMesh, verts: &[VertexKey; 6], geom: &SubdivideGeom| {
            let mut positions = inserted_positions(mesh, geom);
            positions.push(mesh.vertex_position(verts[0]));
            positions.push(mesh.vertex_position(verts[1]));
            positions
        };
        let (mut reference, reference_verts, e_ref) = folded_two_quads(FRAC_PI_3);
        let reference_geom = match reference.subdivide_edges(&[e_ref], params) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let expected = edge_verts(&reference, &reference_verts, &reference_geom);
        let unjittered = [
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        ];
        assert!(
            expected
                .iter()
                .zip(&unjittered)
                .any(|(jittered, flat)| jittered.distance(*flat) > 1e-3),
            "fractal displaces the cut edge's verts: {expected:?}"
        );

        let (mut mesh, verts, e01) = folded_two_quads(FRAC_PI_3);
        flatten_fold_without_refresh(&mut mesh, &verts);
        let geom = match mesh.subdivide_edges(&[e01], params) {
            SubdivideResult::Ran(g) => g,
            _ => panic!("expected Ran"),
        };
        let got = edge_verts(&mesh, &verts, &geom);
        assert_eq!(got.len(), expected.len());
        for (got, want) in got.iter().zip(&expected) {
            assert!(
                got.distance(*want) < 1e-6,
                "{got:?} != {want:?} from the stored normals"
            );
        }
    }

    // ---- §5.4 / §9.5.1 / §9.5.2: the fill's data, kept cell and order ----

    /// A node of a filled face, on the unit lattice [`fill_corners`] spans.
    type Node = (i32, i32);

    /// Corners of a quad or a triangle that puts every node of its fill at
    /// `cuts` on integer coordinates: grid node `g[i][j]` at `(i, j)`, lattice
    /// node `t[i][j]` at `(j, cuts + 1 - i)`.
    fn fill_corners(corner_count: usize, cuts: usize) -> Vec<Vec3> {
        let span = (cuts + 1) as f32;
        match corner_count {
            3 => vec![Vec3::ZERO, Vec3::X * span, Vec3::Y * span],
            _ => vec![
                Vec3::ZERO,
                Vec3::X * span,
                Vec3::new(span, span, 0.0),
                Vec3::Y * span,
            ],
        }
    }

    fn node_of(mesh: &LoopMesh, vert: VertexKey) -> Node {
        let position = mesh.vertex_position(vert).round();
        (position.x as i32, position.y as i32)
    }

    fn cell_nodes(mesh: &LoopMesh, face: FaceKey) -> Vec<Node> {
        let mut nodes: Vec<Node> = mesh
            .face_vert_keys(face)
            .into_iter()
            .map(|vert| node_of(mesh, vert))
            .collect();
        nodes.sort_unstable();
        nodes
    }

    fn ran(result: SubdivideResult) -> SubdivideGeom {
        match result {
            SubdivideResult::Ran(geom) => geom,
            SubdivideResult::Unsupported => panic!("expected Ran"),
        }
    }

    /// §3.3: the values along an edge from `near` to `far`, both included.
    fn cut_run(near: f32, far: f32, cuts: usize, rounds: bool) -> Vec<f32> {
        let mut run = vec![near];
        for index in 1..=cuts {
            let factor = 1.0 / (cuts + 2 - index) as f32;
            let blend = (1.0 - factor) * run[index - 1] + factor * far;
            run.push(if rounds { blend.round() } else { blend });
        }
        run.push(far);
        run
    }

    /// §9.5.1 / §9.5.2: the value at every node of a filled face, each side's
    /// edge being stored in loop order.
    fn fill_values(corners: &[i32], cuts: usize, rounds: bool) -> HashMap<Node, f32> {
        let span = cuts as i32 + 1;
        let ends = match corners.len() {
            3 => vec![(0, 0), (span, 0), (0, span)],
            _ => vec![(0, 0), (span, 0), (span, span), (0, span)],
        };
        let mut values = HashMap::new();
        for side in 0..corners.len() {
            let next = (side + 1) % corners.len();
            let run = cut_run(corners[side] as f32, corners[next] as f32, cuts, rounds);
            let ((x0, y0), (x1, y1)) = (ends[side], ends[next]);
            for (step, value) in run.into_iter().enumerate() {
                let step = step as i32;
                let at = |from: i32, to: i32| from + (to - from) / span * step;
                values.insert((at(x0, x1), at(y0, y1)), value);
            }
        }
        for bar in 1..=cuts as i32 {
            let (node, length): (Box<dyn Fn(i32) -> Node>, i32) = match corners.len() {
                3 => (Box::new(move |step| (step, span - bar)), bar),
                _ => (Box::new(move |step| (bar, step)), span),
            };
            let run = cut_run(
                values[&node(0)],
                values[&node(length)],
                length as usize - 1,
                rounds,
            );
            for (step, value) in run.into_iter().enumerate() {
                values.insert(node(step as i32), value);
            }
        }
        values
    }

    /// Fill one face whose corners hold `corners` in a float and an integer
    /// corner layer and in an integer vertex layer, and compare every node.
    fn assert_fill_blends_at_every_cut(corners: &[i32], cuts: usize, named: &[(Node, i32)]) {
        let mut mesh = LoopMesh::new();
        let face = create_face_from_verts(&mut mesh, &fill_corners(corners.len(), cuts));
        let layer = |name: &'static str, kind| {
            ElementAttributeDesc::numeric(AttributeKey::custom(name), kind)
        };
        let corner_float = mesh
            .register_loop_attribute(layer("corner_float", AttrType::F32))
            .unwrap();
        let corner_int = mesh
            .register_loop_attribute(layer("corner_int", AttrType::I32))
            .unwrap();
        let vert_int = mesh
            .register_vertex_attribute(layer("vert_int", AttrType::I32))
            .unwrap();
        let loops: Vec<LoopKey> = mesh.iter_face_loops(face).collect();
        for (&corner, &value) in loops.iter().zip(corners) {
            let vert = mesh.loop_vertex(corner);
            let corner_layers = mesh.loop_attribs_mut();
            corner_layers.set_f32(corner_float, corner.as_usize(), value as f32);
            corner_layers.set_i32(corner_int, corner.as_usize(), value);
            mesh.vertex_attribs_mut()
                .set_i32(vert_int, vert.as_usize(), value);
        }

        let edges = mesh.edge_keys();
        ran(mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(cuts as u32)));

        let floats = fill_values(corners, cuts, false);
        let ints = fill_values(corners, cuts, true);
        for &(node, value) in named {
            assert_eq!(ints[&node], value as f32, "the guide's value at {node:?}");
        }
        let mut wrong = Vec::new();
        let mut visited = HashSet::new();
        for cell in mesh.face_keys() {
            for corner in mesh.iter_face_loops(cell) {
                let vert = mesh.loop_vertex(corner);
                let node = node_of(&mesh, vert);
                visited.insert(node);
                let got = (
                    mesh.loop_attribs()
                        .get_f32(corner_float, corner.as_usize())
                        .unwrap(),
                    mesh.loop_attribs()
                        .get_i32(corner_int, corner.as_usize())
                        .unwrap(),
                    mesh.vertex_attribs()
                        .get_i32(vert_int, vert.as_usize())
                        .unwrap(),
                );
                let want = (floats[&node], ints[&node] as i32);
                if (got.0 - want.0).abs() > 1e-4 || got.1 != want.1 || got.2 != want.1 {
                    wrong.push((node, got, want));
                }
            }
        }
        let row = cuts + 2;
        let node_count = match corners.len() {
            3 => row * (row + 1) / 2,
            _ => row * row,
        };
        assert_eq!(visited.len(), node_count, "distinct nodes at {cuts} cuts");
        assert!(
            wrong.is_empty(),
            "{} corners at {cuts} cuts, wrong (node, (corner float, corner int, vert int), \
             (float, int)): {wrong:?}",
            corners.len()
        );
    }

    #[test]
    fn multicut_quad_grid_blends_layers_at_every_cut() {
        let corners = [4, 27, 15, 54];
        assert_fill_blends_at_every_cut(&corners, 2, &[]);
        assert_fill_blends_at_every_cut(&corners, 3, &[((1, 0), 10), ((1, 4), 45), ((1, 3), 37)]);
    }

    #[test]
    fn multicut_tri_lattice_blends_layers_at_every_cut() {
        let corners = [24, 10, 48];
        assert_fill_blends_at_every_cut(&corners, 2, &[((0, 1), 32), ((2, 1), 23), ((1, 1), 28)]);
        assert_fill_blends_at_every_cut(&corners, 3, &[]);
    }

    /// §5.4: corners `0, 1, 0, 0` round to 1 and 0 on the bar's ends, and again
    /// to 1 at the centre. One average of the four corners gives 0.
    #[test]
    fn quad_four_cut_centre_blends_the_bar_ends() {
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let layer = mesh
            .register_vertex_attribute(ElementAttributeDesc::numeric("weight", AttrType::I32))
            .unwrap();
        let second = mesh.face_vert_keys(face)[1];
        mesh.vertex_attribs_mut()
            .set_i32(layer, second.as_usize(), 1);
        let edges = mesh.edge_keys();

        ran(mesh.subdivide_edges(&edges, SubdivideParams::default()));

        let centre = find_vert_at(&mesh, Vec3::new(1.0, 1.0, 0.0));
        assert_eq!(
            mesh.vertex_attribs().get_i32(layer, centre.as_usize()),
            Some(1)
        );
    }

    /// The kept cell sits opposite the face's first corner on a quad and at the
    /// first corner on a triangle, wherever the face starts.
    #[test]
    fn fill_keeps_the_source_handle_on_one_cell() {
        for (corner_count, kept_corner) in [(4usize, 2usize), (3, 0)] {
            for (cuts, start) in (1..=4).flat_map(|cuts| (0..corner_count).map(move |s| (cuts, s)))
            {
                let mut corners = fill_corners(corner_count, cuts);
                corners.rotate_left(start);
                let mut mesh = LoopMesh::new();
                let face = create_face_from_verts(&mut mesh, &corners);
                let kept_vert = mesh.face_vert_keys(face)[kept_corner];
                mesh.faces
                    .get_mut(face)
                    .eflags
                    .insert(ElementFlags::SELECTED);
                let edges = mesh.edge_keys();

                let geom =
                    ran(mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(cuts as u32)));

                let cells = mesh.face_keys();
                let outside_inner: Vec<FaceKey> = cells
                    .iter()
                    .copied()
                    .filter(|cell| !geom.inner_faces.contains(cell))
                    .collect();
                let selected: Vec<FaceKey> = cells
                    .iter()
                    .copied()
                    .filter(|&cell| mesh.face_flags(cell).contains(ElementFlags::SELECTED))
                    .collect();
                let what = format!("{corner_count} corners, {cuts} cuts, start {start}");
                assert_eq!(outside_inner, [face], "left out of geom_inner: {what}");
                assert_eq!(selected, [face], "still selected: {what}");
                assert!(
                    mesh.face_vert_keys(face).contains(&kept_vert),
                    "the kept cell is at corner {kept_corner}: {what}"
                );
            }
        }
    }

    /// The verts, edges and faces a fill makes, in storage order, the kept cell
    /// first among the faces.
    fn created_by_fill(
        corner_count: usize,
        cuts: usize,
    ) -> (Vec<Node>, Vec<[Node; 2]>, Vec<Vec<Node>>) {
        let mut mesh = LoopMesh::new();
        create_face_from_verts(&mut mesh, &fill_corners(corner_count, cuts));
        let edges = mesh.edge_keys();
        ran(mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(cuts as u32)));
        let rim = corner_count * (cuts + 1);
        (
            mesh.vert_keys()[rim..]
                .iter()
                .map(|&vert| node_of(&mesh, vert))
                .collect(),
            mesh.edge_keys()[rim..]
                .iter()
                .map(|&edge| mesh.edge_vertices(edge).map(|vert| node_of(&mesh, vert)))
                .collect(),
            mesh.face_keys()
                .into_iter()
                .map(|face| cell_nodes(&mesh, face))
                .collect(),
        )
    }

    fn sorted(mut nodes: Vec<Node>) -> Vec<Node> {
        nodes.sort_unstable();
        nodes
    }

    #[test]
    fn multicut_quad_grid_creation_order() {
        for cuts in [2i32, 3] {
            let span = cuts + 1;
            let cell = |x: i32, y: i32| vec![(x, y), (x, y + 1), (x + 1, y), (x + 1, y + 1)];
            let (mut verts, mut edges) = (Vec::new(), Vec::new());
            let mut faces = vec![cell(cuts, cuts)];
            for bar in 1..=cuts {
                verts.extend((1..=cuts).map(|step| (bar, step)));
                edges.push([(bar, cuts), (bar, span)]);
                edges.extend((0..cuts).map(|step| [(bar, step), (bar, step + 1)]));
                faces.push(cell(bar - 1, cuts));
            }
            for column in 1..=span {
                for step in 1..=cuts {
                    edges.push([(column, step), (column - 1, step)]);
                    faces.push(cell(column - 1, step - 1));
                }
            }
            assert_eq!(created_by_fill(4, cuts as usize), (verts, edges, faces));
        }
    }

    #[test]
    fn multicut_tri_lattice_creation_order() {
        for cuts in [2i32, 3] {
            let span = cuts + 1;
            let node = |row: i32, step: i32| (step, span - row);
            let (mut verts, mut edges) = (Vec::new(), Vec::new());
            let mut faces = vec![sorted(vec![node(span, 0), node(span, 1), node(cuts, 0)])];
            for bar in 1..=cuts {
                verts.extend((1..bar).map(|step| node(bar, step)));
                edges.push([node(bar, bar - 1), node(bar, bar)]);
                edges.extend((0..bar - 1).map(|step| [node(bar, step), node(bar, step + 1)]));
                faces.push(sorted(vec![node(bar - 1, 0), node(bar, 0), node(bar, 1)]));
            }
            for bar in 1..=cuts {
                for step in 0..bar {
                    let (near, far) = (node(bar, step), node(bar, step + 1));
                    let below = node(bar + 1, step + 1);
                    edges.extend([[near, below], [far, below]]);
                    faces.push(sorted(vec![near, far, below]));
                    faces.push(sorted(vec![far, below, node(bar + 1, step + 2)]));
                }
            }
            assert_eq!(created_by_fill(3, cuts as usize), (verts, edges, faces));
        }
    }

    /// §3: the rim is cut in the mesh's edge order, so nothing in the result
    /// depends on how the caller lists the edges.
    #[test]
    fn rim_is_cut_in_mesh_edge_order() {
        let storage = |cuts: u32, reorder: fn(&mut Vec<EdgeKey>)| {
            let (mut mesh, mut edges) = grid_all_edges(2);
            reorder(&mut edges);
            ran(mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(cuts)));
            let verts: Vec<Vec3> = mesh
                .vert_keys()
                .into_iter()
                .map(|vert| mesh.vertex_position(vert))
                .collect();
            let edges: Vec<[VertexKey; 2]> = mesh
                .edge_keys()
                .into_iter()
                .map(|edge| mesh.edge_vertices(edge))
                .collect();
            let faces: Vec<Vec<VertexKey>> = mesh
                .face_keys()
                .into_iter()
                .map(|face| mesh.face_vert_keys(face))
                .collect();
            (verts, edges, faces)
        };
        for cuts in [1, 2] {
            let in_order = storage(cuts, |_| {});
            assert!(
                storage(cuts, |edges| edges.reverse()) == in_order,
                "reversed, {cuts} cuts"
            );
            assert!(
                storage(cuts, |edges| edges.rotate_left(5)) == in_order,
                "rotated, {cuts} cuts"
            );
        }
    }

    /// §1 / §3: an edge listed twice is cut once, wherever the second entry
    /// stands, so its face fills and no slot holds an element twice.
    #[test]
    fn edge_listed_twice_is_cut_once() {
        let cases: [(&[usize], u32, _); 6] = [
            (&[0, 2, 0], 1, (6, 7, 2)),
            (&[0, 0, 2], 2, (8, 10, 3)),
            (&[2, 0, 0], 2, (8, 10, 3)),
            (&[0, 1, 2, 3, 3], 1, (9, 12, 4)),
            (&[1, 0, 1, 2, 3], 2, (16, 24, 9)),
            (&[3, 3, 2, 1, 0], 3, (25, 40, 16)),
        ];
        for (order, cuts, want) in cases {
            let mut mesh = LoopMesh::new();
            unit_quad(&mut mesh);
            let all = mesh.edge_keys();
            let edges: Vec<EdgeKey> = order.iter().map(|&index| all[index]).collect();

            let geom = ran(mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(cuts)));

            let what = format!("{cuts} cuts, listed as {order:?}");
            assert_eq!(counts(&mesh), want, "{what}");
            let cut_edges = edges.len() - 1;
            assert_eq!(
                (geom.split_verts.len(), geom.split_edges.len()),
                (cut_edges * cuts as usize, cut_edges * (cuts as usize + 1)),
                "{what}"
            );
            no_dup(&geom.verts, &what);
            no_dup(&geom.edges, &what);
            no_dup(&geom.faces, &what);
        }
    }

    /// §9.2.3.3: a corner between cut edges takes the displacement of the last
    /// one in the mesh's edge order, however the caller lists them.
    #[test]
    fn fractal_shared_corner_takes_the_last_edge_in_mesh_order() {
        let params = SubdivideParams::default().fractal(1.0).seed(3);
        let orders: [&[usize]; 4] = [&[0, 1, 2, 3], &[3, 2, 1, 0], &[1, 0], &[0, 1]];
        for (cuts, order) in [1, 2].into_iter().flat_map(|c| orders.map(|o| (c, o))) {
            let mut mesh = LoopMesh::new();
            let verts = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
                .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)));
            let all = [[3, 0], [0, 1], [1, 2], [2, 3]].map(|ends: [usize; 2]| {
                mesh.create_edge(ends.map(|end| verts[end]), EdgeCreateFlags::NONE)
            });
            mesh.face_create(
                &verts,
                &[all[1], all[2], all[3], all[0]],
                FaceCreateFlags::NONE,
            );
            mesh.mesh_normals_update();
            let offset = mesh.fractal_offset(&params).unwrap();
            let want = verts.map(|vert| {
                let position = mesh.vertex_position(vert);
                let last = (0..4)
                    .rev()
                    .find(|index| {
                        order.contains(index) && mesh.edge_vert_keys(all[*index]).contains(&vert)
                    })
                    .map(|index| all[index]);
                last.map_or(position, |edge| {
                    let [near, far] = mesh.edge_vert_keys(edge);
                    let ends = mesh.reference_ends(near, far);
                    fractal_displace(position, position, offset, &ends, &params)
                })
            });
            let edges: Vec<EdgeKey> = order.iter().map(|&index| all[index]).collect();

            ran(mesh.subdivide_edges(&edges, params.cuts(cuts)));

            assert_eq!(
                verts.map(|vert| mesh.vertex_position(vert)),
                want,
                "{cuts} cuts, listed as {order:?}"
            );
        }
    }

    /// §6.3: `corner` shares the two edges at `apex` with `refused` and is
    /// re-split first, so its corner triangle already joins the ends of the
    /// triangle's first connect. That one is refused and ends the fill, though a
    /// diagonal of `refused` is free for each of the other two.
    #[test]
    fn tri_three_cut_stops_at_a_refused_first_connect() {
        let mut mesh = LoopMesh::new();
        let [v0, v1, apex, far] = [Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0, Vec3::splat(2.0)]
            .map(|position| mesh.create_vertex(position));
        let [side, right, left, to_far, from_far] =
            [[v0, v1], [v1, apex], [apex, v0], [v1, far], [far, v0]]
                .map(|ends| mesh.create_edge(ends, EdgeCreateFlags::NONE));
        let tri = [v0, v1, apex];
        let placeholder = mesh.face_create(&tri, &[side, right, left], FaceCreateFlags::NONE);
        // The radial order starts at `corner`, but `refused` takes the lower face
        // slot and so is filled last (§4.4).
        mesh.face_create(
            &[v0, apex, v1, far],
            &[left, right, to_far, from_far],
            FaceCreateFlags::NONE,
        );
        mesh.face_kill(placeholder);
        let refused = mesh.face_create(&tri, &[side, right, left], FaceCreateFlags::NONE);

        let geom = ran(mesh.subdivide_edges(
            &[side, right, left],
            SubdivideParams::default().quad_corner_type(QuadCornerType::Path),
        ));

        assert_eq!(mesh.face_len(refused), 6);
        assert_eq!(counts(&mesh), (7, 10, 4), "three pieces of `corner`");
        assert_eq!((geom.inner_edges.len(), geom.inner_faces.len()), (0, 0));
    }

    /// Two quads on the same four edges, all cut. BMesh defines the result only
    /// for opposite windings at an even count, where both fill. Elsewhere one
    /// quad's bars land in the other, pending one, and what is asserted is
    /// loopmesh's own result: one quad fills and the other stays whole.
    #[test]
    fn multicut_coincident_quads_fill_without_a_panic() {
        for (cuts, opposite) in [(2usize, true), (2, false), (3, true), (3, false)] {
            let mut mesh = LoopMesh::new();
            let face = create_face_from_verts(&mut mesh, &fill_corners(4, cuts));
            let mut verts = mesh.face_vert_keys(face);
            let edges = mesh.edge_keys();
            let mut sides = edges.clone();
            if opposite {
                verts.reverse();
                sides = vec![edges[2], edges[1], edges[0], edges[3]];
            }
            mesh.face_create(&verts, &sides, FaceCreateFlags::NONE);

            let geom =
                ran(mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(cuts as u32)));

            mesh.validate_topology();
            let mut lens: Vec<usize> = mesh
                .face_keys()
                .into_iter()
                .map(|cell| mesh.face_len(cell))
                .collect();
            lens.sort_unstable();
            let cells = (cuts + 1) * (cuts + 1);
            let (want_lens, inner_faces) = if opposite && cuts % 2 == 0 {
                (vec![4; 2 * cells], 2 * (cells - 1))
            } else {
                let mut lens = vec![4; cells];
                lens.push(4 * (cuts + 1));
                (lens, cells - 1)
            };
            let filled = inner_faces / (cells - 1);
            let what = format!("{cuts} cuts, opposite windings: {opposite}");
            assert_eq!(lens, want_lens, "face lengths: {what}");
            assert_eq!(
                (
                    geom.inner_verts.len(),
                    geom.inner_edges.len(),
                    geom.inner_faces.len()
                ),
                (
                    4 * cuts + filled * cuts * cuts,
                    filled * 2 * cuts * (cuts + 1),
                    inner_faces
                ),
                "geom_inner: {what}"
            );
            if filled == 2 {
                assert_eq!((cuts, counts(&mesh), inner_faces), (2, (20, 36, 18), 16));
            }
        }
    }

    /// §9.5.2: `filled` lies over `refused` on the same three edges and is
    /// filled first, so its corner cells already join the ends of the other's
    /// first bar. That bar is refused, which stops the fill.
    #[test]
    fn multicut_tri_lattice_stops_at_a_refused_bar() {
        let mut mesh = LoopMesh::new();
        let placeholder = create_face_from_verts(&mut mesh, &fill_corners(3, 2));
        let verts = mesh.face_vert_keys(placeholder);
        let edges = mesh.edge_keys();
        // The radial order of `edges` starts at `filled`, while `refused` takes
        // the lower face slot and so is filled last (§4.4).
        let filled = mesh.face_create(&verts, &edges, FaceCreateFlags::NONE);
        mesh.face_kill(placeholder);
        let back = [verts[1], verts[0], verts[2]];
        let refused = mesh.face_create(
            &back,
            &[edges[0], edges[2], edges[1]],
            FaceCreateFlags::NONE,
        );
        assert!(refused.as_usize() < filled.as_usize());

        ran(mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(2)));

        assert_eq!(counts(&mesh), (10, 18, 10), "nine cells and one whole face");
        assert_eq!(mesh.face_len(refused), 9);
    }

    /// §9.5.1: `template` shares two opposite edges with `grid` and is re-split
    /// first by §9.5.3.4, which joins two of the three pairs of cut verts that
    /// `grid`'s bars need. Those bars are refused, the third is laid and cut, and
    /// of the cross edges only those to the side next to it have both ends.
    #[test]
    fn multicut_quad_grid_skips_refused_bars() {
        let mut mesh = LoopMesh::new();
        let grid_corners = fill_corners(4, 3);
        let verts: Vec<VertexKey> = grid_corners
            .iter()
            .map(|&corner| mesh.create_vertex(corner))
            .collect();
        let [v0, v1, v2, v3] = [verts[0], verts[1], verts[2], verts[3]];
        let shared_near = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let shared_far = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let grid_sides = [[v0, v3], [v2, v1]].map(|e| mesh.create_edge(e, EdgeCreateFlags::NONE));
        let middle = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let uncut = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        mesh.face_create(
            &[v1, v0, v3, v2],
            &[shared_near, grid_sides[0], shared_far, grid_sides[1]],
            FaceCreateFlags::NONE,
        );
        mesh.face_create(
            &[v0, v1, v2, v3],
            &[shared_near, middle, shared_far, uncut],
            FaceCreateFlags::NONE,
        );
        let edges: Vec<EdgeKey> = mesh
            .edge_keys()
            .into_iter()
            .filter(|&e| e != uncut)
            .collect();

        let geom = ran(mesh.subdivide_edges(&edges, SubdivideParams::default().cuts(3)));

        // 4 corners, 15 rim verts, 3 nodes; 7 pieces of `template`, 5 of `grid`.
        // 21 rim edges, 6 template connects, 4 bar pieces, 3 cross edges.
        assert_eq!(counts(&mesh), (22, 34, 12));
        // `template` marks no edge or face inner (§9.5.3.4).
        assert_eq!(
            (
                geom.inner_verts.len(),
                geom.inner_edges.len(),
                geom.inner_faces.len()
            ),
            (18, 7, 4),
            "15 rim verts and 3 nodes, 4 bar pieces and 3 cross edges, 4 new cells"
        );
    }

    // ---- §9.5.3.6: the corner types at any cut count ----

    /// A vert by its name in §9.5.3.6: a corner `v0..v3`, cut `p_i` or `q_i`, or
    /// INNERVERT's `c_i`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum CornerVert {
        V(usize),
        P(usize),
        Q(usize),
        C(usize),
    }
    use CornerVert::{C, P, Q, V};

    const CORNER_TYPES: [QuadCornerType; 3] = [
        QuadCornerType::InnerVert,
        QuadCornerType::Path,
        QuadCornerType::Fan,
    ];

    /// `v0..v3`, with no symmetry that could hide a swapped pair.
    const SKEW_QUAD: [Vec3; 4] = [
        Vec3::ZERO,
        Vec3::new(5.0, 1.0, 0.0),
        Vec3::new(6.0, 5.0, 0.0),
        Vec3::new(1.0, 4.0, 0.0),
    ];

    fn corner_vert_position(name: CornerVert, cuts: usize) -> Vec3 {
        let along = |side: usize, cut: usize| {
            SKEW_QUAD[side].lerp(SKEW_QUAD[side + 1], cut as f32 / (cuts + 1) as f32)
        };
        match name {
            V(corner) => SKEW_QUAD[corner],
            P(cut) => along(0, cut),
            Q(cut) => along(1, cut),
            C(cut) => along(0, cut).lerp(along(1, cuts + 1 - cut), 0.5),
        }
    }

    fn corner_vert_name(mesh: &LoopMesh, vert: VertexKey, cuts: usize) -> CornerVert {
        let position = mesh.vertex_position(vert);
        (0..4)
            .map(V)
            .chain((1..=cuts).flat_map(|cut| [P(cut), Q(cut), C(cut)]))
            .find(|&name| position.distance(corner_vert_position(name, cuts)) < 1.0e-4)
            .unwrap_or_else(|| panic!("no §9.5.3.6 vert at {position:?}"))
    }

    fn corner_piece(mesh: &LoopMesh, face: FaceKey, cuts: usize) -> Vec<CornerVert> {
        let mut names: Vec<CornerVert> = mesh
            .face_vert_keys(face)
            .into_iter()
            .map(|vert| corner_vert_name(mesh, vert, cuts))
            .collect();
        names.sort_unstable();
        names
    }

    /// `SKEW_QUAD` as a face that starts at `v[first_corner]`, and the edges
    /// `v1-v2` and `v0-v1`.
    fn skew_quad(first_corner: usize) -> (LoopMesh, FaceKey, [EdgeKey; 2]) {
        let mut mesh = LoopMesh::new();
        let mut positions = SKEW_QUAD;
        positions.rotate_left(first_corner);
        let face = create_face_from_verts(&mut mesh, &positions);
        let [v0, v1, v2] = [0, 1, 2].map(|corner| find_vert_at(&mesh, SKEW_QUAD[corner]));
        let sides = [[v1, v2], [v0, v1]].map(|[a, b]| mesh.query_edge_exists(a, b).unwrap());
        (mesh, face, sides)
    }

    fn corner_params(corner_type: QuadCornerType, cuts: usize) -> SubdivideParams {
        SubdivideParams::default()
            .cuts(cuts as u32)
            .quad_corner_type(corner_type)
    }

    type CornerElements = (Vec<CornerVert>, Vec<[CornerVert; 2]>, Vec<Vec<CornerVert>>);

    /// §9.5.3.6's creation-order tables: the new verts, the new edges with their
    /// stored ends, and the pieces, the one that keeps the handle first.
    fn guide_corner(corner_type: QuadCornerType, cuts: usize) -> CornerElements {
        let (mut verts, mut edges) = (Vec::new(), Vec::new());
        let opposite = |cut: usize| Q(cuts + 1 - cut);
        let mut pieces;
        match corner_type {
            QuadCornerType::InnerVert => {
                pieces = vec![vec![P(cuts), V(1), Q(1), C(cuts)]];
                for cut in (1..=cuts).rev() {
                    verts.push(C(cut));
                    edges.extend([[C(cut), opposite(cut)], [P(cut), C(cut)]]);
                    pieces.push(match cut {
                        1 => vec![V(3), C(1), Q(cuts), V(2)],
                        _ => vec![C(cut - 1), C(cut), opposite(cut), opposite(cut - 1)],
                    });
                    if cut < cuts {
                        edges.push([C(cut + 1), C(cut)]);
                        pieces.push(vec![P(cut), P(cut + 1), C(cut + 1), C(cut)]);
                    }
                }
                edges.push([C(1), V(3)]);
                pieces.push(vec![V(0), P(1), C(1), V(3)]);
            }
            QuadCornerType::Path => {
                pieces = vec![vec![P(cuts), V(1), Q(1)]];
                for cut in 1..=cuts {
                    edges.push([P(cut), opposite(cut)]);
                    pieces.push(match cut {
                        1 => vec![V(0), P(1), Q(cuts), V(2)],
                        _ => vec![P(cut - 1), P(cut), opposite(cut), opposite(cut - 1)],
                    });
                }
                edges.push([V(0), V(2)]);
                pieces.push(vec![V(0), V(2), V(3)]);
            }
            QuadCornerType::Fan => {
                pieces = vec![vec![V(3), Q(cuts), V(2)]];
                for cut in 1..=cuts {
                    edges.extend([[P(cut), V(3)], [opposite(cut), V(3)]]);
                    pieces.push(match cut {
                        1 => vec![V(3), V(0), P(1)],
                        _ => vec![V(3), P(cut - 1), P(cut)],
                    });
                    pieces.push(match cuts - cut {
                        0 => vec![V(3), P(cuts), V(1), Q(1)],
                        left => vec![V(3), Q(left), Q(left + 1)],
                    });
                }
            }
            QuadCornerType::StraightCut => unreachable!("no corner template"),
        }
        for piece in &mut pieces {
            piece.sort_unstable();
        }
        (verts, edges, pieces)
    }

    fn assert_corner_matches_the_guide(cuts: usize) {
        for corner_type in CORNER_TYPES {
            for first_corner in 0..4 {
                let (mut mesh, source, sides) = skew_quad(first_corner);
                ran(mesh.subdivide_edges(&sides, corner_params(corner_type, cuts)));

                let rim = 4 + 2 * cuts;
                let name = |vert| corner_vert_name(&mesh, vert, cuts);
                let got: CornerElements = (
                    mesh.vert_keys()[rim..].iter().map(|&v| name(v)).collect(),
                    mesh.edge_keys()[rim..]
                        .iter()
                        .map(|&edge| mesh.edge_vertices(edge).map(name))
                        .collect(),
                    mesh.face_keys()
                        .into_iter()
                        .map(|face| corner_piece(&mesh, face, cuts))
                        .collect(),
                );
                let what = format!("{corner_type:?}, {cuts} cuts, first corner {first_corner}");
                assert_eq!(got, guide_corner(corner_type, cuts), "{what}");
                assert_eq!(mesh.face_keys()[0], source, "the kept handle: {what}");
            }
        }
    }

    #[test]
    fn corner_types_creation_order_at_one_cut() {
        assert_corner_matches_the_guide(1);
    }

    #[test]
    fn multicut_corner_types_creation_order() {
        for cuts in [2, 3, 4] {
            assert_corner_matches_the_guide(cuts);
        }
    }

    #[test]
    fn corner_types_mark_only_verts_inner() {
        for corner_type in CORNER_TYPES {
            for cuts in [1, 2, 3] {
                let (mut mesh, source, sides) = skew_quad(0);
                let geom = ran(mesh.subdivide_edges(&sides, corner_params(corner_type, cuts)));

                let pattern_verts = guide_corner(corner_type, cuts).0;
                let inner_verts = 2 * cuts + pattern_verts.len();
                let what = format!("{corner_type:?}, {cuts} cuts");
                let sizes = |slot: SubdivideSlot| (slot.verts.len(), slot.edges.len());
                assert_eq!(sizes(geom.geom_split()), (2 * cuts, 2 * cuts + 2), "{what}");
                assert_eq!(sizes(geom.geom_inner()), (inner_verts, 0), "{what}");
                assert_eq!(sizes(geom.geom()), (inner_verts, 2 * cuts + 2), "{what}");
                assert!(geom.geom_inner().faces.is_empty(), "{what}");
                assert_eq!(geom.geom().faces, [source], "{what}");
                for slot in [geom.geom(), geom.geom_inner()] {
                    let after_rim: Vec<CornerVert> = slot.verts[2 * cuts..]
                        .iter()
                        .map(|&vert| corner_vert_name(&mesh, vert, cuts))
                        .collect();
                    assert_eq!(after_rim, pattern_verts, "{what}");
                }
            }
        }
    }

    /// Each `c_i` blends the values already rounded at `p_i` and `q_{N+1-i}`. A
    /// layer that cannot blend copies `p_i` on the vert, and on the corners the
    /// face's value at `v1` or `v0` by the side of the edge the piece is on.
    #[test]
    fn multicut_inner_verts_take_data_from_the_ends_of_their_own_edges() {
        let (mut mesh, face, sides) = skew_quad(0);
        let blended = ElementAttributeDesc::numeric("blended", AttrType::I32);
        let copied = ElementAttributeDesc::numeric("copied", AttrType::I32)
            .with_interp(InterpPolicy::NoInterp);
        let corner_blended = mesh.register_loop_attribute(blended).unwrap();
        let corner_copied = mesh.register_loop_attribute(copied.clone()).unwrap();
        let vert_copied = mesh.register_vertex_attribute(copied).unwrap();
        let corners: Vec<LoopKey> = mesh.iter_face_loops(face).collect();
        for (&corner, value) in corners.iter().zip([4, 27, 15, 54]) {
            let vert = mesh.loop_vertex(corner);
            for layer in [corner_blended, corner_copied] {
                mesh.loop_attribs_mut()
                    .set_i32(layer, corner.as_usize(), value);
            }
            mesh.vertex_attribs_mut()
                .set_i32(vert_copied, vert.as_usize(), value);
        }

        ran(mesh.subdivide_edges(&sides, corner_params(QuadCornerType::InnerVert, 2)));

        let mut seen = Vec::new();
        for piece in mesh.face_keys() {
            let names = corner_piece(&mesh, piece, 2);
            for corner in mesh.iter_face_loops(piece) {
                let vert = mesh.loop_vertex(corner);
                let C(cut) = corner_vert_name(&mesh, vert, 2) else {
                    continue;
                };
                let at_corner = |layer| mesh.loop_attribs().get_i32(layer, corner.as_usize());
                // The pieces on the `v1` side of `c_i`'s edge hold a vert nearer
                // the shared corner than both of its ends.
                let toward_shared = match cut {
                    2 => names.contains(&V(1)),
                    _ => names.contains(&C(2)),
                };
                let what = format!("c_{cut} in {names:?}");
                assert_eq!(at_corner(corner_blended), Some([16, 22][cut - 1]), "{what}");
                let copied_from = if toward_shared { 27 } else { 4 };
                assert_eq!(at_corner(corner_copied), Some(copied_from), "{what}");
                assert_eq!(
                    mesh.vertex_attribs().get_i32(vert_copied, vert.as_usize()),
                    Some(4),
                    "{what}"
                );
                seen.push(cut);
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, [1, 1, 1, 1, 2, 2, 2]);
    }

    /// §7.0.1: the triangle across both cut edges has fewer corners than the quad
    /// at every step, so it takes all of the quad's connects but the last, which
    /// no face carries.
    #[test]
    fn multicut_inner_vert_corner_can_land_in_a_smaller_neighbour() {
        for (cuts, want) in [(2usize, (10, 14, 5)), (3, (13, 19, 7))] {
            let (mut mesh, [_, _, _, far], e_ab, e_bc) = quad_triangle_shared_two_edges();
            let quad = mesh.face_keys()[0];
            ran(mesh.subdivide_edges(
                &[e_ab, e_bc],
                corner_params(QuadCornerType::InnerVert, cuts),
            ));
            mesh.validate_topology();
            assert_eq!(counts(&mesh), want, "{cuts} cuts");
            assert_eq!(mesh.face_len(quad), 4 + 2 * cuts, "{cuts} cuts");
            assert_eq!(mesh.vertex_disk_count_edges(far), 2, "{cuts} cuts");
        }
    }

    /// §7.0.2: the second quad is re-split first, and the first quad takes its join
    /// `p_2 — q_1` on a corner-count tie. Its `c_2` and `c_1` then share no face, so
    /// their connect is refused, and the pattern still goes on to the spoke.
    #[test]
    fn multicut_inner_vert_corner_carries_on_past_a_refused_chain_connect() {
        let (mut mesh, [v0, v1, v2, _, v4], e01) = quad_quad_shared_two_edges();
        let e12 = mesh.query_edge_exists(v1, v2).unwrap();
        // The middle of the join whose ends lie `t` of the way from `v1`.
        let [at_v0, at_v1, at_v2] = [v0, v1, v2].map(|vert| mesh.vertex_position(vert));
        let middle = |t: f32| at_v1.lerp(at_v0, t).lerp(at_v1.lerp(at_v2, t), 0.5);

        ran(mesh.subdivide_edges(&[e01, e12], corner_params(QuadCornerType::InnerVert, 2)));

        mesh.validate_topology();
        let nearer = find_vert_at(&mesh, middle(1.0 / 3.0));
        let farther = find_vert_at(&mesh, middle(2.0 / 3.0));
        assert!(mesh.query_edge_exists(nearer, farther).is_none());
        assert!(mesh.query_edge_exists(farther, v4).is_some(), "the spoke");
    }

    /// §7.0.2: the triangle is filled first, and its cell at the shared corner
    /// holds the ends of the quad's first connect as neighbours. That connect is
    /// refused, and the pattern ends there.
    #[test]
    fn inner_vert_corner_ends_at_a_refused_corner_cut() {
        for cuts in [1usize, 2, 3] {
            let (mut mesh, [a, _, c, _], e_ab, e_bc) = quad_triangle_shared_two_edges();
            let quad = mesh.face_keys()[0];
            let e_ca = mesh.query_edge_exists(c, a).unwrap();
            let geom = ran(mesh.subdivide_edges(
                &[e_ab, e_bc, e_ca],
                corner_params(QuadCornerType::InnerVert, cuts),
            ));
            mesh.validate_topology();
            assert_eq!(mesh.face_len(quad), 4 + 2 * cuts, "{cuts} cuts");
            let cells = (cuts + 1) * (cuts + 1);
            assert_eq!(mesh.face_count(), cells + 1, "{cuts} cuts");
            let lattice_interior = cuts * (cuts - 1) / 2;
            assert_eq!(geom.inner_verts.len(), 3 * cuts + lattice_interior);
        }
    }

    /// §4.1: a quad `a, b, a, c` has four edges in two parallel pairs, so its opposite
    /// edges share `a`. They are still opposite in the cut mask, and the strip's.
    #[test]
    fn opposite_edges_that_share_a_vert_take_no_corner_type() {
        for corner_type in CORNER_TYPES {
            for cuts in [1, 2] {
                let mut mesh = LoopMesh::new();
                let [a, b, c] =
                    [Vec3::ZERO, Vec3::X, Vec3::Y].map(|position| mesh.create_vertex(position));
                let edges = [[a, b], [b, a], [a, c], [c, a]]
                    .map(|ends| mesh.create_edge(ends, EdgeCreateFlags::NONE));
                mesh.face_create(&[a, b, a, c], &edges, FaceCreateFlags::NONE);

                let sides = [edges[0], edges[2]];
                let geom = ran(mesh.subdivide_edges(&sides, corner_params(corner_type, cuts)));

                let what = format!("{corner_type:?}, {cuts} cuts");
                assert_eq!(
                    counts(&mesh),
                    (3 + 2 * cuts, 4 + 3 * cuts, cuts + 1),
                    "{what}"
                );
                assert_eq!(geom.inner_edges.len(), cuts, "the strip's: {what}");
            }
        }
    }

    // ---- §7.0.3: a template on a rim a neighbour altered ----

    /// §7.0.3's worked example. The first quad's rim has eight corners again, with
    /// the second quad's `b_2` where `v1` was, and its pattern runs on that rim.
    #[test]
    fn inner_vert_runs_on_a_quad_its_neighbour_altered() {
        for (cuts, want) in [(1, (9, 12, 4)), (2, (13, 19, 7)), (3, (17, 27, 11))] {
            let (mut mesh, [v0, v1, v2, v3, v4], e01) = quad_quad_shared_two_edges();
            let e12 = mesh.query_edge_exists(v1, v2).unwrap();
            let altered = mesh.face_keys()[0];

            let params = corner_params(QuadCornerType::InnerVert, cuts);
            let geom = ran(mesh.subdivide_edges(&[e01, e12], params));

            mesh.validate_topology();
            assert_eq!(counts(&mesh), want, "{cuts} cuts");
            if cuts == 2 {
                let [p1, p2, q1, q2, b2, b1, a2, a1] = geom.verts[..] else {
                    panic!("four rim cuts and two inner verts a quad");
                };
                let rim = vec![v0, p1, p2, b2, q1, q2, v2, v3];
                assert_eq!(cycle_from(&mesh, altered, v0), rim);
                expect_fragments(
                    &mesh,
                    &[
                        rim,
                        vec![v1, p2, p1, a1, q2, q1],
                        vec![v1, q1, a2, p2],
                        vec![p2, a2, q1, b2],
                        vec![p1, b1, q2, a1],
                        vec![v0, v4, b1, p1],
                        vec![v2, q2, b1, v4],
                    ],
                );
            }
        }
    }

    /// The corners of `face` in loop order, from `start`.
    fn cycle_from(mesh: &LoopMesh, face: FaceKey, start: VertexKey) -> Vec<VertexKey> {
        let mut verts = mesh.face_vert_keys(face).to_vec();
        let at = verts.iter().position(|&vert| vert == start).unwrap();
        verts.rotate_left(at);
        verts
    }

    /// The quad takes `b` off the triangle's rim and puts `inner` in its place. A
    /// triangle that starts at `b` has then lost its anchor, and its fill starts from
    /// the face's first corner, `m_ab`.
    #[test]
    fn tri_fill_runs_on_an_altered_rim_with_its_anchor_on_or_off_it() {
        for anchor_kept in [true, false] {
            let mut mesh = LoopMesh::new();
            let [a, b, c, d] = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y]
                .map(|position| mesh.create_vertex(position));
            let [e_ab, e_bc, e_ca] =
                [[a, b], [b, c], [c, a]].map(|ends| mesh.create_edge(ends, EdgeCreateFlags::NONE));
            let triangle = if anchor_kept {
                mesh.face_create(&[a, c, b], &[e_ca, e_bc, e_ab], FaceCreateFlags::NONE)
            } else {
                mesh.face_create(&[b, a, c], &[e_ab, e_ca, e_bc], FaceCreateFlags::NONE)
            };
            mesh.face_create_verts(&[a, b, c, d], FaceCreateFlags::NONE);

            let params = corner_params(QuadCornerType::InnerVert, 1);
            let geom = ran(mesh.subdivide_edges(&[e_ab, e_bc, e_ca], params));

            mesh.validate_topology();
            let what = format!("anchor kept: {anchor_kept}");
            assert_eq!(counts(&mesh), (8, 13, 6), "{what}");
            let [m_ab, m_bc, m_ca, inner] = geom.verts[..] else {
                panic!("three rim cuts and the quad's inner vert");
            };
            expect_fragments(
                &mesh,
                &[
                    vec![a, m_ab, b, m_bc, c, d],
                    vec![b, m_ab, m_bc],
                    vec![m_ab, inner, m_bc],
                    vec![a, m_ca, m_ab],
                    vec![c, m_bc, m_ca],
                    vec![m_ab, m_ca, m_bc, inner],
                ],
            );
            let handle = if anchor_kept {
                vec![m_ab, a, m_ca]
            } else {
                vec![m_ab, m_ca, m_bc, inner]
            };
            assert_eq!(cycle_from(&mesh, triangle, m_ab), handle, "{what}");
        }
    }

    /// §7.0.3's shorter-rim example: the second quad has taken `v1` off the first,
    /// whose five corners are `p_1, q_1, v2, v3, v0`. FAN reads positions 0, 2 and 4,
    /// so it runs, on `p_1`, `v2` and `v0`. PATH also reads position 5, so it does not.
    #[test]
    fn a_short_rim_runs_a_template_that_reads_only_positions_it_has() {
        for (corner_type, want) in [
            (QuadCornerType::Fan, (8, 13, 6)),
            (QuadCornerType::Path, (8, 12, 5)),
        ] {
            let (mut mesh, [v0, v1, v2, v3, v4], short, sides) = quads_wound_alike();

            let geom = ran(mesh.subdivide_edges(&sides, corner_params(corner_type, 1)));

            mesh.validate_topology();
            assert_eq!(counts(&mesh), want, "{corner_type:?}");
            let [p1, q1, r] = geom.verts[..] else {
                panic!("three rim cuts");
            };
            let mut pieces = vec![
                vec![v1, p1, r, q1],
                vec![v1, q1, p1],
                vec![v0, r, p1],
                vec![v2, q1, r, v4],
            ];
            if corner_type == QuadCornerType::Fan {
                assert_eq!(cycle_from(&mesh, short, v0), [v0, v2, v3]);
                pieces.extend([vec![v0, v2, v3], vec![v0, p1, q1, v2]]);
            } else {
                assert_eq!(cycle_from(&mesh, short, v0), [v0, p1, q1, v2, v3]);
                pieces.push(vec![v0, p1, q1, v2, v3]);
            }
            expect_fragments(&mesh, &pieces);
        }
    }

    /// Quads `(v0, v1, v2, v3)` and `(v4, v2, v1, v0)`, the edges `v0-v1`, `v1-v2` and
    /// `v0-v4`, and the first quad.
    fn quads_wound_alike() -> (LoopMesh, [VertexKey; 5], FaceKey, [EdgeKey; 3]) {
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::Y,
            Vec3::new(0.2, 0.0, 0.0),
            Vec3::NEG_Y,
            Vec3::NEG_X,
            Vec3::X,
        ]
        .map(|position| mesh.create_vertex(position));
        let [v0, v1, v2, v3, v4] = verts;
        let first = mesh.face_create_verts(&[v0, v1, v2, v3], FaceCreateFlags::NONE);
        mesh.face_create_verts(&[v4, v2, v1, v0], FaceCreateFlags::NONE);
        let sides =
            [[v0, v1], [v1, v2], [v0, v4]].map(|[a, b]| mesh.query_edge_exists(a, b).unwrap());
        (mesh, verts, first, sides)
    }

    /// The quad `(v0, v1, v2, v3)` and a second face on `neighbour`'s verts, each ring
    /// turned by `start`.
    fn quad_beside(neighbour: &[usize], start: usize, quad_first: bool) -> LoopMesh {
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::Y,
            Vec3::new(0.2, 0.0, 0.0),
            Vec3::NEG_Y,
            Vec3::NEG_X,
            Vec3::X,
            Vec3::new(1.0, -1.0, 0.5),
            Vec3::new(0.5, -2.0, 1.0),
        ]
        .map(|position| mesh.create_vertex(position));
        let mut rings = [&[0, 1, 2, 3][..], neighbour].map(|ring| {
            let mut ring: Vec<VertexKey> = ring.iter().map(|&index| verts[index]).collect();
            let first = start % ring.len();
            ring.rotate_left(first);
            ring
        });
        if !quad_first {
            rings.swap(0, 1);
        }
        for ring in &rings {
            mesh.face_create_verts(ring, FaceCreateFlags::NONE);
        }
        mesh
    }

    /// Two faces on the edges `v0-v1` and `v1-v2`, in every winding, first corner and
    /// set of cut edges: no altered, short or refused rim may panic.
    #[test]
    fn templates_never_panic_on_an_altered_rim() {
        let neighbours: [&[usize]; 4] = [&[1, 0, 4, 2], &[2, 4, 0, 1], &[1, 0, 2], &[2, 0, 1]];
        let [inner_vert, path, fan] = CORNER_TYPES;
        let corner_types = [inner_vert, path, fan, QuadCornerType::StraightCut];
        let mut runs = 0;
        for neighbour in neighbours {
            for (quad_first, start) in (0..4).flat_map(|start| [(true, start), (false, start)]) {
                let edge_count = quad_beside(neighbour, start, quad_first).edge_count();
                for cut_set in 1u32..1 << edge_count {
                    for corner_type in corner_types {
                        for cuts in 1..=3 {
                            let mut mesh = quad_beside(neighbour, start, quad_first);
                            let mut sides = mesh.edge_keys();
                            let mut bit = 0;
                            sides.retain(|_| {
                                bit += 1;
                                cut_set & (1 << (bit - 1)) != 0
                            });
                            ran(mesh.subdivide_edges(&sides, corner_params(corner_type, cuts)));
                            mesh.validate_topology();
                            runs += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(
            runs,
            2 * 8 * 12 * (63 + 31),
            "every edge is in some cut set"
        );
    }

    // ---- §7.1: the strip on a rim a neighbour altered ----

    /// Adds `copies` of an octagon that touches nothing else, on the same corners, and
    /// returns two of its edges to cut. Its rim is longer than any other here. A lone
    /// copy is stripped, and two drop each other's connects.
    fn add_spare_strip(mesh: &mut LoopMesh, copies: usize) -> Vec<EdgeKey> {
        if copies == 0 {
            return Vec::new();
        }
        let ring: Vec<VertexKey> = (0..8)
            .map(|corner| {
                let (sin, cos) = (corner as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                mesh.create_vertex(Vec3::new(10.0 + cos, sin, 0.0))
            })
            .collect();
        for _ in 0..copies {
            mesh.face_create_verts(&ring, FaceCreateFlags::NONE);
        }
        [[0, 1], [4, 5]]
            .map(|[a, b]| mesh.query_edge_exists(ring[a], ring[b]).unwrap())
            .to_vec()
    }

    /// §7.1's worked example after the call.
    struct CarvedTriangle {
        mesh: LoopMesh,
        corners: [VertexKey; 4],
        p: Vec<VertexKey>,
        q: Vec<VertexKey>,
        /// The strip's connects on the triangle, in the order they were laid.
        connects: Vec<[VertexKey; 2]>,
    }

    /// The triangle `(v0, v1, v2)`, its ring starting at corner `first`, then the quad
    /// `(v0, v1, v2, v3)`, with `v0-v1`, `v1-v2` and `v3-v0` cut. The quad goes first and
    /// cuts `v1` off the triangle. Spare strips built `after` the quad have their turn
    /// before the triangle's, and those built `before` it after.
    fn carved_triangle(first: usize, cuts: usize, [before, after]: [usize; 2]) -> CarvedTriangle {
        let mut mesh = LoopMesh::new();
        let corners = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y]
            .map(|position| mesh.create_vertex(position));
        let [v0, v1, v2, v3] = corners;
        let [e01, e12, _, _, e30] = [[v0, v1], [v1, v2], [v2, v0], [v2, v3], [v3, v0]]
            .map(|ends| mesh.create_edge(ends, EdgeCreateFlags::NONE));

        let mut sides = vec![e01, e12, e30];
        sides.extend(add_spare_strip(&mut mesh, before));
        let mut ring = [v0, v1, v2];
        ring.rotate_left(first);
        mesh.face_create_verts(&ring, FaceCreateFlags::NONE);
        mesh.face_create_verts(&corners, FaceCreateFlags::NONE);
        sides.extend(add_spare_strip(&mut mesh, after));

        let geom = ran(mesh.subdivide_edges(&sides, SubdivideParams::default().cuts(cuts as u32)));
        mesh.validate_topology();

        let p = geom.verts[..cuts].to_vec();
        let q = geom.verts[cuts..2 * cuts].to_vec();
        let on_triangle =
            |vert: &VertexKey| corners.contains(vert) || p.contains(vert) || q.contains(vert);
        let connects = geom
            .inner_edges
            .iter()
            .map(|&edge| mesh.edge_vert_keys(edge))
            .filter(|ends| ends.iter().all(on_triangle))
            .collect();
        CarvedTriangle {
            mesh,
            corners,
            p,
            q,
            connects,
        }
    }

    fn expect_pieces(mesh: &LoopMesh, pieces: &[Vec<VertexKey>]) {
        let faces = fragment_sets(mesh);
        for piece in pieces {
            let mut piece: Vec<usize> = piece.iter().map(|vert| vert.as_usize()).collect();
            piece.sort_unstable();
            assert!(faces.contains(&piece), "{piece:?} is not among {faces:?}");
        }
    }

    /// §7.1's worked examples: the rim holds one run of cut verts, and at three cuts the
    /// search for a second comes back to it.
    #[test]
    fn strip_runs_on_a_rim_a_neighbour_cut_short() {
        let two = carved_triangle(0, 2, [0, 0]);
        let ([v0, _, v2, _], &[p1, p2], &[q1, q2]) = (two.corners, &two.p[..], &two.q[..]) else {
            panic!("two cuts an edge");
        };
        assert_eq!(two.connects, [[p1, v2], [p2, q2]]);
        assert_eq!(counts(&two.mesh), (10, 17, 8));
        expect_pieces(
            &two.mesh,
            &[vec![v0, p1, v2], vec![p1, p2, q2, v2], vec![p2, q1, q2]],
        );

        let three = carved_triangle(0, 3, [0, 0]);
        let ([v0, _, v2, _], &[p1, p2, _], &[_, q2, q3]) =
            (three.corners, &three.p[..], &three.q[..])
        else {
            panic!("three cuts an edge");
        };
        assert_eq!(three.connects, [[p1, q2]]);
        assert_eq!(counts(&three.mesh), (13, 21, 9));
        expect_pieces(&three.mesh, &[vec![p1, p2, q2], vec![v0, p1, q2, q3, v2]]);
    }

    /// The same rims read from another corner. At two cuts the rim is `q_1, q_2, v2, v0,
    /// p_1, p_2` and its one run goes round the end; at three it is `v2, v0, p_1, p_2,
    /// q_2, q_3` and the search does.
    #[test]
    fn strip_follows_a_run_round_the_end_of_the_rim() {
        let two = carved_triangle(1, 2, [0, 0]);
        assert_eq!(
            two.connects,
            [[two.p[0], two.corners[2]], [two.p[1], two.q[1]]]
        );
        assert_eq!(counts(&two.mesh), (10, 17, 8));

        let three = carved_triangle(2, 3, [0, 0]);
        assert_eq!(three.connects, [[three.p[0], three.q[1]]]);
        assert_eq!(counts(&three.mesh), (13, 21, 9));
    }

    /// §7.1's exception. The rim is `v2, v0, p_1, p_2, q_1, q_2`, so pair 1 ends one
    /// position past it. Pair 2 is laid if a longer strip face went first, even one that
    /// got no connect.
    #[test]
    fn strip_leaves_out_a_pair_off_the_rim_after_a_longer_strip() {
        for copies in [1, 2] {
            let carved = carved_triangle(2, 2, [0, copies]);
            let ([v0, _, v2, _], &[p1, p2], &[q1, q2]) =
                (carved.corners, &carved.p[..], &carved.q[..])
            else {
                panic!("two cuts an edge");
            };
            assert_eq!(carved.connects, [[p2, q2]], "{copies} longer");
            expect_pieces(&carved.mesh, &[vec![p2, q1, q2], vec![v0, p1, p2, q2, v2]]);
        }
    }

    /// §7.1's undefined results: one position past the rim with no longer strip face
    /// before, and two past it whatever went before.
    #[test]
    fn strip_lays_nothing_when_its_second_run_passes_the_end_of_the_rim() {
        for (first, cuts, spares) in [
            (2, 2, [0, 0]),
            (2, 2, [1, 0]),
            (1, 3, [0, 0]),
            (1, 3, [0, 1]),
        ] {
            let carved = carved_triangle(first, cuts, spares);
            let what = format!("first corner {first}, {cuts} cuts, spares {spares:?}");
            assert!(carved.connects.is_empty(), "{what}");
            if spares == [0, 0] {
                let want = if cuts == 2 { (10, 15, 6) } else { (13, 20, 8) };
                assert_eq!(counts(&carved.mesh), want, "{what}");
            }
        }
    }

    /// The triangle `(v2, v1, v0)`, last to have its turn, after two quads that leave it
    /// a rim of four cut verts. With `after_hexagon`, a longer strip face goes before
    /// them all. Two cuts and `INNERVERT`. Returns the triangle too.
    fn triangle_of_cut_verts(after_hexagon: bool) -> (LoopMesh, SubdivideGeom, FaceKey) {
        let mut mesh = LoopMesh::new();
        let mut verts: Vec<VertexKey> = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
        ]
        .map(|position| mesh.create_vertex(position))
        .to_vec();
        let mut rings: Vec<&[usize]> = vec![&[2, 1, 0], &[2, 0, 1, 3], &[2, 4, 1, 0]];
        let mut cut = vec![[0, 1], [2, 0]];
        if after_hexagon {
            verts.extend((0..6).map(|corner| {
                let (sin, cos) = (corner as f32 * std::f32::consts::FRAC_PI_3).sin_cos();
                mesh.create_vertex(Vec3::new(10.0 + cos, sin, 0.0))
            }));
            rings.push(&[5, 6, 7, 8, 9, 10]);
            cut.extend([[5, 6], [8, 9]]);
        }
        for ring in rings {
            let ring: Vec<VertexKey> = ring.iter().map(|&index| verts[index]).collect();
            mesh.face_create_verts(&ring, FaceCreateFlags::NONE);
        }
        let triangle = mesh.face_keys()[0];
        let sides: Vec<EdgeKey> = cut
            .iter()
            .map(|&[a, b]| mesh.query_edge_exists(verts[a], verts[b]).unwrap())
            .collect();
        let geom = ran(mesh.subdivide_edges(&sides, corner_params(QuadCornerType::InnerVert, 2)));
        mesh.validate_topology();
        (mesh, geom, triangle)
    }

    /// §7.1 step 5: a strip pair splits between the corners at its two positions. The rim
    /// is `w, v0, p_1, p_2, q_1, q_2, w, x` with the run starts at 2 and 5, so pair 1 ends
    /// on the second `w`.
    #[test]
    fn strip_splits_at_the_corners_of_its_positions() {
        let mut mesh = LoopMesh::new();
        let verts: Vec<VertexKey> = (0..7u8)
            .map(|index| mesh.create_vertex(Vec3::new(f32::from(index), 0.0, 0.0)))
            .collect();
        let ring = [0, 1, 2, 3, 4, 5, 0, 6].map(|index| verts[index]);
        let face = create_face_with_own_edges(&mut mesh, &ring, 0);
        let second_visit = mesh.face_loop_keys(face)[6];
        let layer = mesh.push_vert_op_flag_layer();
        for &cut in &verts[2..6] {
            mesh.vert_op_flag_set(layer, cut, CUT_VERT);
        }
        let mut geom = GeomRecorder::new(
            mesh.push_edge_op_flag_layer(),
            mesh.push_face_op_flag_layer(),
        );

        mesh.two_edge_strip(face, 2, layer, &mut 0, &mut geom);

        mesh.validate_topology();
        let laid: Vec<[VertexKey; 2]> = geom
            .geom
            .inner_edges
            .iter()
            .map(|&edge| mesh.edge_vertices(edge))
            .collect();
        assert_eq!(laid, [[verts[2], verts[0]], [verts[3], verts[5]]]);
        // `(w, x, w, v0, p_1)`: the split at the first `w` would leave `(w, v0, p_1)`.
        assert_eq!(mesh.face_len(mesh.loop_face(second_visit)), 5);
        let mut sizes: Vec<usize> = mesh
            .face_keys()
            .into_iter()
            .map(|piece| mesh.face_len(piece))
            .collect();
        sizes.sort_unstable();
        assert_eq!(sizes, [3, 4, 5]);
    }

    // ---- §7.0.2: a carrier that visits an endpoint twice ----

    /// The first table: `(a, b, a, c)`, cut at `m` between `b` and the second `a`. `m - a`
    /// is laid beside the side from `m` to that `a`, unless it is the `a` the search from
    /// the face's first corner finds.
    #[test]
    fn connect_ends_on_the_first_corner_of_its_second_vert() {
        for (first, want) in [
            (0, (4, 7, 3)),
            (1, (4, 6, 2)),
            (2, (4, 6, 2)),
            (3, (4, 7, 3)),
        ] {
            let mut mesh = LoopMesh::new();
            let [a, b, c] =
                [Vec3::ZERO, Vec3::X, Vec3::Y].map(|position| mesh.create_vertex(position));
            let mut ring = [a, b, a, c];
            ring.rotate_left(first);
            let face = create_face_with_own_edges(&mut mesh, &ring, 0);
            let side = mesh.face_edge_keys(face)[(5 - first) % 4];

            ran(mesh.subdivide_edges(&[side], SubdivideParams::default()));

            mesh.validate_topology();
            assert_eq!(counts(&mesh), want, "first corner {first}");
        }
    }

    /// The second table, and its mirror: `PATH`'s last connect, `a - v2`, lands on a
    /// pentagon that visits `a` twice. It starts at the `a` the fan meets first, which is
    /// the one whose side was made first.
    #[test]
    fn connect_starts_at_the_corner_the_fan_meets_first() {
        const A: usize = 0;
        const V2: usize = 2;
        const X: usize = 4;
        const Y: usize = 5;
        let ends_before_first = [A, X, A, Y, V2];
        let starts_after_second = [A, X, A, V2, Y];
        // The pentagon keeps the corners from the split's first to its second.
        for (pentagon, first_side, carrier_len) in [
            (ends_before_first, 2, 3),
            (ends_before_first, 0, 5),
            (starts_after_second, 2, 5),
            (starts_after_second, 0, 4),
        ] {
            let mut mesh = LoopMesh::new();
            let verts: Vec<VertexKey> = SKEW_QUAD
                .into_iter()
                .chain([Vec3::new(3.0, 2.0, 4.0), Vec3::new(4.0, 7.0, 2.0)])
                .map(|position| mesh.create_vertex(position))
                .collect();
            let ring = pentagon.map(|index| verts[index]);
            let carrier = create_face_with_own_edges(&mut mesh, &ring, first_side);
            let first_met = mesh.face_loop_keys(carrier)[first_side];
            let quad = create_face_with_own_edges(&mut mesh, &verts[..4], 0);
            let sides = mesh.face_edge_keys(quad);

            ran(mesh.subdivide_edges(&sides[..2], corner_params(QuadCornerType::Path, 1)));

            mesh.validate_topology();
            let what = format!("{pentagon:?} from side {first_side}");
            let dropped = carrier_len == pentagon.len();
            let want = if dropped { (8, 12, 3) } else { (8, 13, 4) };
            assert_eq!(counts(&mesh), want, "{what}");
            assert_eq!(mesh.loop_face(first_met), carrier, "{what}");
            assert_eq!(mesh.face_len(carrier), carrier_len, "{what}");
        }
    }

    /// On `(a, b, a, c)` cut on both sides of `b`, `PATH`'s last connect names `a` twice.
    #[test]
    fn connect_that_names_one_vert_twice_lays_nothing() {
        let mut mesh = LoopMesh::new();
        let [a, b, c] = [Vec3::ZERO, Vec3::X, Vec3::Y].map(|position| mesh.create_vertex(position));
        let face = create_face_with_own_edges(&mut mesh, &[a, b, a, c], 0);
        let sides = mesh.face_edge_keys(face);

        ran(mesh.subdivide_edges(&sides[..2], corner_params(QuadCornerType::Path, 1)));

        mesh.validate_topology();
        assert_eq!(counts(&mesh), (5, 7, 2));
        assert!(mesh.template_connect(a, a).is_none());
        assert_eq!(counts(&mesh), (5, 7, 2));
    }

    /// §7.1: no run starts on a rim of cut verts alone. After a longer strip face pair 1
    /// is left out, and pair 2 joins positions 1 and 3, an inner vert of each quad.
    #[test]
    fn strip_runs_on_a_rim_of_cut_verts_after_a_longer_strip() {
        let (mesh, geom, _) = triangle_of_cut_verts(true);
        assert_eq!(counts(&mesh), (23, 33, 12));
        // The hexagon was first, and got both of its connects.
        assert_eq!(geom.inner_edges.len(), 3);
        // Eight rim cuts, then two inner verts a quad.
        let ends = [geom.verts[8], geom.verts[10]];
        assert_eq!(mesh.edge_vert_keys(geom.inner_edges[2]), ends);
    }

    #[test]
    fn strip_lays_nothing_on_a_rim_of_cut_verts_with_no_longer_strip_before() {
        let (mesh, geom, triangle) = triangle_of_cut_verts(false);
        assert_eq!(counts(&mesh), (13, 20, 8));
        assert!(geom.inner_edges.is_empty());
        let rim = mesh.face_vert_keys(triangle);
        assert_eq!(rim.len(), 4);
        assert!(rim.iter().all(|vert| geom.verts.contains(vert)));
    }

    /// The fill of `(v0, v1, v2, v3)` lays its first bar across the other quad and cuts it
    /// at `a_1, a_2, a_3`. The rim is then `v0, v2, r_3, r_2, r_1, a_3, a_2, a_1, p_1`, and
    /// the second run starts at `a_2` only because the fill's verts count as cut verts.
    #[test]
    fn strip_counts_the_verts_of_a_grid_fill_as_cut_verts() {
        let mut mesh = LoopMesh::new();
        let corners = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y]
            .map(|position| mesh.create_vertex(position));
        let [v0, v1, v2, v3] = corners;
        mesh.face_create_verts(&[v0, v2, v3, v1], FaceCreateFlags::NONE);
        mesh.face_create_verts(&corners, FaceCreateFlags::NONE);
        let sides = [[v0, v1], [v1, v2], [v2, v3], [v3, v0]]
            .map(|[a, b]| mesh.query_edge_exists(a, b).unwrap());

        let geom = ran(mesh.subdivide_edges(&sides, SubdivideParams::default().cuts(3)));

        mesh.validate_topology();
        assert_eq!(counts(&mesh), (25, 38, 13));
        let [p1, r2, r3, a1] = [[0.25, 0.0], [0.5, 1.0], [0.75, 1.0], [0.25, 0.25]]
            .map(|[x, y]| find_vert_at(&mesh, Vec3::new(x, y, 0.0)));
        // The third pair, `r_1` and `a_2`, is dropped: the bar's other side holds both.
        let laid: Vec<[VertexKey; 2]> = geom.inner_edges[geom.inner_edges.len() - 2..]
            .iter()
            .map(|&edge| mesh.edge_vert_keys(edge))
            .collect();
        assert_eq!(laid, [[r3, p1], [r2, a1]]);
    }

    /// As `templates_never_panic_on_an_altered_rim`, with a strip face of five or six
    /// corners beside the quad, alone or after a longer strip face. No corner type is
    /// tried: a quad with two cuts has fewer corners than the strip face, so all its
    /// connects stay on it.
    #[test]
    fn strips_never_panic_on_an_altered_rim() {
        let neighbours: [&[usize]; 4] = [
            &[1, 0, 4, 5, 2],
            &[2, 5, 4, 0, 1],
            &[1, 0, 4, 5, 6, 2],
            &[2, 6, 5, 4, 0, 1],
        ];
        let mut runs = 0;
        for neighbour in neighbours {
            for (quad_first, start) in
                (0..neighbour.len()).flat_map(|start| [(true, start), (false, start)])
            {
                let intact = quad_beside(neighbour, start, quad_first);
                let edges = intact.edge_keys();
                let strip_face = intact.face_keys()[usize::from(quad_first)];
                let on_strip_face: u32 = (0..edges.len())
                    .filter(|&index| intact.face_edge_keys(strip_face).contains(&edges[index]))
                    .map(|index| 1 << index)
                    .sum();
                for cut_set in 1u32..1 << edges.len() {
                    if (cut_set & on_strip_face).count_ones() != 2 {
                        continue;
                    }
                    for cuts in 1..=3 {
                        for longer in [0, 1] {
                            let mut mesh = quad_beside(neighbour, start, quad_first);
                            let mut sides = edges.clone();
                            let mut bit = 0;
                            sides.retain(|_| {
                                bit += 1;
                                cut_set & (1 << (bit - 1)) != 0
                            });
                            sides.extend(add_spare_strip(&mut mesh, longer));
                            ran(mesh.subdivide_edges(&sides, SubdivideParams::default().cuts(cuts)));
                            mesh.validate_topology();
                            runs += 1;
                        }
                    }
                }
            }
        }
        let cut_sets = 5 * 10 * 4 + 6 * 15 * 4;
        assert_eq!(runs, 2 * 2 * cut_sets * 3 * 2);
    }

    /// §9.5.3.4's table: each connect's edge names the flanking run's vert first, and
    /// each piece in creation order, after the one that keeps the handle.
    #[test]
    fn quad_three_edges_creation_order() {
        for cuts in [1usize, 2, 3] {
            let (mesh, _, _, [v0, v1, v2, v3], [a, b, c]) =
                quad_three_edge_template_at(cuts as u32);
            let (edges, pieces) = match cuts {
                1 => (
                    vec![[a[0], b[0]], [c[0], b[0]], [a[0], c[0]]],
                    vec![
                        vec![a[0], v1, b[0]],
                        vec![a[0], b[0], c[0]],
                        vec![b[0], v2, c[0]],
                        vec![v0, a[0], c[0], v3],
                    ],
                ),
                2 => (
                    vec![[a[1], b[0]], [c[0], b[1]], [a[0], c[1]], [a[1], c[0]]],
                    vec![
                        vec![a[1], v1, b[0]],
                        vec![a[1], b[0], b[1], c[0]],
                        vec![b[1], v2, c[0]],
                        vec![v0, a[0], c[1], v3],
                        vec![a[0], a[1], c[0], c[1]],
                    ],
                ),
                _ => (
                    vec![
                        [a[2], b[0]],
                        [a[1], b[1]],
                        [c[1], b[1]],
                        [c[0], b[2]],
                        [a[0], c[2]],
                        [a[1], c[1]],
                    ],
                    vec![
                        vec![a[2], v1, b[0]],
                        vec![a[1], a[2], b[0], b[1]],
                        vec![a[1], b[1], c[1]],
                        vec![b[1], b[2], c[0], c[1]],
                        vec![b[2], v2, c[0]],
                        vec![v0, a[0], c[2], v3],
                        vec![a[0], a[1], c[1], c[2]],
                    ],
                ),
            };
            let got_edges: Vec<[VertexKey; 2]> = mesh.edge_keys()[4 + 3 * cuts..]
                .iter()
                .map(|&edge| mesh.edge_vertices(edge))
                .collect();
            assert_eq!(got_edges, edges, "{cuts} cuts");
            let sorted = |mut verts: Vec<VertexKey>| {
                verts.sort_unstable_by_key(|vert| vert.as_usize());
                verts
            };
            let got_pieces: Vec<Vec<VertexKey>> = mesh
                .face_keys()
                .into_iter()
                .map(|face| sorted(mesh.face_vert_keys(face).to_vec()))
                .collect();
            let pieces: Vec<Vec<VertexKey>> = pieces.into_iter().map(sorted).collect();
            assert_eq!(got_pieces, pieces, "{cuts} cuts");
        }
    }

    // ---- §9.0: which verts `smooth`, `fractal` and `use_sphere` move ----

    /// A reference end of §9.0. The `guide_*` functions evaluate §9 in `f64`,
    /// with the arc in closed form, so that expected positions do not come from
    /// the code under test. They share only the §9.2 noise with it.
    #[derive(Clone, Copy)]
    struct GuideEnd {
        co: DVec3,
        no: DVec3,
    }

    /// §9.1.2: the arc keyed to one end's normal is the circle through both ends
    /// that meets that normal at a right angle. With `lean` the sine of the
    /// normal's lean away from the other end, its half angle is `asin(lean)` and
    /// its radius the half chord over `lean`.
    fn guide_arc(ends: [GuideEnd; 2], keyed: usize, t: f64) -> DVec3 {
        let [start, end] = ends.map(|end| end.co);
        let along = (end - start).normalize();
        let normal = ends[keyed].no;
        let lean = normal.dot(if keyed == 0 { -along } else { along });
        let half_angle = lean.clamp(-1.0, 1.0).asin();
        if (2.0 * half_angle).cos() >= 1.0 - 1.0e-4 {
            return start.lerp(end, t);
        }
        let up = (normal - along * normal.dot(along)).normalize();
        let radius = 0.5 * start.distance(end) / lean;
        let angle = (2.0 * t - 1.0) * half_angle;
        start.lerp(end, 0.5)
            + along * (radius * angle.sin())
            + up * (radius * (angle.cos() - half_angle.cos()))
    }

    /// §9.0's `placed_position`.
    fn guide_position(
        chord: DVec3,
        t: f64,
        ends: [GuideEnd; 2],
        params: &SubdivideParams,
        offset: Option<Vec3>,
    ) -> DVec3 {
        let average = (ends[0].no + ends[1].no) * 0.5;
        let smooth = f64::from(params.smooth);
        let mut position = chord;
        if params.use_sphere {
            position = chord.normalize() * smooth;
        } else if smooth != 0.0 {
            let curved = guide_arc(ends, 0, t).lerp(guide_arc(ends, 1, t), t);
            let tent = 1.0 - 2.0 * (0.5 - t).abs();
            let mut factor = match params.smooth_falloff {
                SmoothFalloff::Linear => 1.0,
                SmoothFalloff::Smooth => 1.0 + 3.0 * tent * tent - 2.0 * tent * tent * tent,
                SmoothFalloff::Sphere => 1.0 + (2.0 * tent - tent * tent).max(0.0).sqrt(),
                SmoothFalloff::Root => 1.0 + tent.max(0.0).sqrt(),
                SmoothFalloff::Sharp => 1.0 + tent * tent,
                SmoothFalloff::InverseSquare => 1.0 + tent * (2.0 - tent),
            };
            if params.use_smooth_even {
                factor /= average.length();
            }
            position = ends[0].co.lerp(ends[1].co, t).lerp(curved, factor * smooth);
        }
        if let Some(offset) = offset {
            let sample = (chord.as_vec3() + offset) * 10.0;
            let scale = f64::from(params.fractal) * ends[0].co.distance(ends[1].co);
            let noise = |x, y, z| scale * (f64::from(fractal_noise::turbulence(x, y, z)) - 0.5);
            let across = DVec3::new(average.y, -average.x, 0.0);
            let (base1, base2) = if across.length_squared() > f64::from(f32::EPSILON) {
                (across.normalize(), average.cross(across.normalize()))
            } else {
                (DVec3::X * average.z.signum(), DVec3::Y)
            };
            let tangential = 1.0 - f64::from(params.along_normal);
            position += average * noise(sample.x, sample.y, sample.z)
                + base1 * noise(sample.y, sample.x, sample.z) * tangential
                + base2 * noise(sample.y, sample.z, sample.x) * tangential;
        }
        position
    }

    /// The `cuts` verts cut into the edge between `ends`, placed, each with the
    /// blended normal §9.0 stores on it.
    fn guide_run(
        ends: [GuideEnd; 2],
        cuts: usize,
        params: &SubdivideParams,
        offset: Option<Vec3>,
    ) -> Vec<GuideEnd> {
        (1..=cuts)
            .map(|index| {
                let t = index as f64 / (cuts + 1) as f64;
                let chord = ends[0].co.lerp(ends[1].co, t);
                GuideEnd {
                    co: guide_position(chord, t, ends, params, offset),
                    no: ends[0].no.lerp(ends[1].no, t).normalize_or_zero(),
                }
            })
            .collect()
    }

    fn guide_end(mesh: &LoopMesh, vert: VertexKey) -> GuideEnd {
        GuideEnd {
            co: mesh.vertex_position(vert).as_dvec3(),
            no: mesh.vertex_normal(vert).as_dvec3(),
        }
    }

    /// Positions after every side of the face at `corners` is cut and the face is
    /// filled: the corners, then the new verts in creation order. Side `k` is
    /// stored from corner `k`, and the sides are in mesh order.
    fn guide_fill(
        mesh: &LoopMesh,
        corners: &[VertexKey],
        params: &SubdivideParams,
    ) -> (Vec<DVec3>, Vec<DVec3>) {
        let cuts = params.cuts as usize;
        let offset = mesh.fractal_offset(params);
        let ends: Vec<GuideEnd> = corners.iter().map(|&v| guide_end(mesh, v)).collect();
        let mut moved: Vec<DVec3> = ends.iter().map(|end| end.co).collect();
        let mut sides = Vec::new();
        for side in 0..ends.len() {
            let next = (side + 1) % ends.len();
            let pair = [ends[side], ends[next]];
            sides.push(guide_run(pair, cuts, params, offset));
            moved[side] = guide_position(pair[0].co, 0.0, pair, params, offset);
            moved[next] = guide_position(pair[1].co, 1.0, pair, params, offset);
        }
        let mut created: Vec<DVec3> = sides.iter().flatten().map(|end| end.co).collect();
        for bar in 1..=cuts {
            let (pair, bar_cuts) = match ends.len() {
                3 => ([sides[2][bar - 1], sides[1][cuts - bar]], bar - 1),
                _ => ([sides[0][bar - 1], sides[2][cuts - bar]], cuts),
            };
            created.extend(
                guide_run(pair, bar_cuts, params, offset)
                    .iter()
                    .map(|e| e.co),
            );
        }
        (moved, created)
    }

    /// A unit quad or a right triangle, off the origin, with a triangle folded up
    /// along its second side. Returns the face's corners and its sides, stored in
    /// loop order.
    fn folded_fill_face(corner_count: usize) -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        let mut mesh = LoopMesh::new();
        let base = Vec3::new(0.3, 0.2, 0.5);
        let corners: Vec<VertexKey> = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y]
            .into_iter()
            .filter(|corner| corner_count == 4 || corner.x + corner.y < 2.0)
            .map(|corner| mesh.create_vertex(base + corner))
            .collect();
        let sides: Vec<EdgeKey> = (0..corner_count)
            .map(|side| {
                let ends = [corners[side], corners[(side + 1) % corner_count]];
                mesh.create_edge(ends, EdgeCreateFlags::NONE)
            })
            .collect();
        mesh.face_create(&corners, &sides, FaceCreateFlags::NONE);
        let apex = mesh.create_vertex(base + Vec3::new(1.3, 0.9, 0.8));
        let flap = [corners[2], corners[1], apex];
        mesh.face_create_verts(&flap, FaceCreateFlags::NO_DUPLICATE);
        mesh.mesh_normals_update();
        (mesh, corners, sides)
    }

    fn assert_positions(mesh: &LoopMesh, verts: &[VertexKey], want: &[DVec3], what: &str) {
        assert_eq!(verts.len(), want.len(), "{what}");
        for (index, (&vert, want)) in verts.iter().zip(want).enumerate() {
            let got = mesh.vertex_position(vert);
            assert!(
                got.as_dvec3().distance(*want) < 1.0e-4,
                "{what}, vert {index}: got {got:?}, want {want:?}"
            );
        }
    }

    /// Fill a folded face under `params` and compare every vert with §9.0.
    fn assert_fill_is_displaced(corner_count: usize, params: SubdivideParams) {
        let (mut mesh, corners, mut sides) = folded_fill_face(corner_count);
        let what = format!("{corner_count} corners, {params:?}");
        let (moved, created) = guide_fill(&mesh, &corners, &params);
        let apex = mesh.vert_keys()[corner_count];
        let apex_position = mesh.vertex_position(apex);
        sides.reverse();

        ran(mesh.subdivide_edges(&sides, params));

        let new_verts = &mesh.vert_keys()[corner_count + 1..];
        assert_positions(&mesh, &corners, &moved, &format!("corners, {what}"));
        assert_positions(&mesh, new_verts, &created, &format!("new verts, {what}"));
        assert_eq!(mesh.vertex_position(apex), apex_position, "{what}");
    }

    const FILLS: [(usize, u32); 5] = [(4, 1), (4, 2), (4, 3), (3, 2), (3, 3)];

    #[test]
    fn smooth_displaces_a_fill_from_the_displaced_rim() {
        for (corner_count, cuts) in FILLS {
            for falloff in [
                SmoothFalloff::Smooth,
                SmoothFalloff::Sphere,
                SmoothFalloff::Root,
                SmoothFalloff::Sharp,
                SmoothFalloff::Linear,
                SmoothFalloff::InverseSquare,
            ] {
                let smooth = SubdivideParams::default()
                    .cuts(cuts)
                    .smooth(0.8)
                    .smooth_falloff(falloff);
                assert_fill_is_displaced(corner_count, smooth);
                assert_fill_is_displaced(corner_count, smooth.use_smooth_even(true));
            }
        }
    }

    #[test]
    fn fractal_displaces_a_fill_from_the_displaced_rim() {
        for (corner_count, cuts) in FILLS {
            let fractal = SubdivideParams::default().cuts(cuts).fractal(0.4).seed(5);
            assert_fill_is_displaced(corner_count, fractal);
            assert_fill_is_displaced(corner_count, fractal.along_normal(0.7));
        }
    }

    #[test]
    fn use_sphere_projects_a_fill_from_the_projected_rim() {
        for (corner_count, cuts) in FILLS {
            let sphere = SubdivideParams::default().cuts(cuts).use_sphere(true);
            assert_fill_is_displaced(corner_count, sphere.smooth(1.5));
        }
    }

    #[test]
    fn fractal_roughens_a_smoothed_or_projected_fill() {
        for (corner_count, cuts) in FILLS {
            let both = SubdivideParams::default()
                .cuts(cuts)
                .smooth(0.8)
                .fractal(0.4)
                .seed(5);
            assert_fill_is_displaced(corner_count, both);
            assert_fill_is_displaced(corner_count, both.smooth(1.5).use_sphere(true));
        }
    }

    /// §9.0's worked example: on a unit quad folded by 60° along one side, the
    /// centre lands 0.134 below the quad's plane, where a blend of the corners
    /// would stay in it.
    #[test]
    fn smooth_centre_of_a_folded_quad_leaves_its_plane() {
        let (mut mesh, [v0, v1, v2, v3, ..], _) = folded_two_quads(FRAC_PI_3);
        let sides = [[v0, v1], [v1, v2], [v2, v3], [v3, v0]]
            .map(|[a, b]| mesh.query_edge_exists(a, b).unwrap());
        ran(mesh.subdivide_edges(&sides, SubdivideParams::default().smooth(1.0)));
        let centre = mesh.vertex_position(*mesh.vert_keys().last().unwrap());
        assert!((centre.z + 0.134).abs() < 5.0e-4, "{centre:?}");
    }

    /// §9.0: each of INNERVERT's verts is displaced from the two rim verts its own
    /// edge joins.
    fn assert_inner_verts_are_displaced(cuts: usize) {
        let base = SubdivideParams::default()
            .cuts(cuts as u32)
            .quad_corner_type(QuadCornerType::InnerVert);
        for params in [
            base.smooth(0.8),
            base.fractal(0.4).seed(5),
            base.smooth(1.5).use_sphere(true),
            base.smooth(0.8).fractal(0.4).seed(5),
        ] {
            let (mut mesh, corners, sides) = folded_fill_face(4);
            let offset = mesh.fractal_offset(&params);
            let ends: Vec<GuideEnd> = corners.iter().map(|&v| guide_end(&mesh, v)).collect();
            let [first, second] =
                [0, 1].map(|side| guide_run([ends[side], ends[side + 1]], cuts, &params, offset));
            let mut want: Vec<DVec3> = first.iter().chain(&second).map(|end| end.co).collect();
            for index in (0..cuts).rev() {
                let across = [first[index], second[cuts - 1 - index]];
                want.push(guide_run(across, 1, &params, offset)[0].co);
            }

            ran(mesh.subdivide_edges(&sides[..2], params));

            assert_positions(&mesh, &mesh.vert_keys()[5..], &want, &format!("{params:?}"));
        }
    }

    #[test]
    fn inner_vert_is_displaced_from_the_ends_of_its_corner_cut() {
        assert_inner_verts_are_displaced(1);
    }

    #[test]
    fn multicut_inner_verts_are_displaced_from_the_ends_of_their_own_edges() {
        for cuts in [2, 3] {
            assert_inner_verts_are_displaced(cuts);
        }
    }

    /// §9.4.2: the ends of a cut edge are projected, a corner on no cut edge is
    /// not.
    #[test]
    fn use_sphere_projects_the_ends_of_cut_edges_only() {
        for cuts in [1, 2] {
            let mut mesh = LoopMesh::new();
            let positions = [
                Vec3::new(1.3, 1.2, 1.0),
                Vec3::new(1.2, -0.9, 0.8),
                Vec3::new(1.4, -1.0, -1.1),
                Vec3::new(1.1, 0.7, -1.2),
            ];
            let face = create_face_from_verts(&mut mesh, &positions);
            let verts = mesh.face_vert_keys(face);
            let first = mesh.edge_keys()[0];
            let params = SubdivideParams::default().smooth(1.5).use_sphere(true);

            ran(mesh.subdivide_edges(&[first], params.cuts(cuts)));

            let at = |index: usize| mesh.vertex_position(verts[index]);
            let want = Vec3::new(0.960, 0.886, 0.738);
            assert!(at(0).distance(want) < 1.0e-3, "{cuts} cuts: {:?}", at(0));
            assert!((at(1).length() - 1.5).abs() < 1.0e-6, "{cuts} cuts");
            assert_eq!([at(2), at(3)], [positions[2], positions[3]], "{cuts} cuts");
            // The chords run between the input ends, not the projected ones.
            for (index, &vert) in mesh.vert_keys()[4..].iter().enumerate() {
                let t = (index + 1) as f32 / (cuts + 1) as f32;
                let chord = positions[0].lerp(positions[1], t);
                let got = mesh.vertex_position(vert);
                assert!(got.distance(chord.normalize() * 1.5) < 1.0e-6, "{got:?}");
            }
        }
    }

    /// §9.2.6: the displacement of a rim vert is the same whichever branch placed
    /// it, because the noise is sampled at the chord position.
    #[test]
    fn fractal_displacement_does_not_depend_on_the_base_position() {
        let plain = SubdivideParams::default();
        for base in [plain.smooth(0.8), plain.smooth(1.5).use_sphere(true)] {
            let placed = |params: SubdivideParams| {
                let (mut mesh, corners, sides) = folded_fill_face(4);
                ran(mesh.subdivide_edges(&sides[..1], params));
                let mut verts = vec![corners[0], corners[1]];
                verts.extend_from_slice(&mesh.vert_keys()[5..]);
                verts
                    .into_iter()
                    .map(|vert| mesh.vertex_position(vert))
                    .collect::<Vec<Vec3>>()
            };
            let rough = |params: SubdivideParams| {
                let (without, with) = (placed(params), placed(params.fractal(0.4).seed(5)));
                without
                    .into_iter()
                    .zip(with)
                    .map(|(without, with)| with - without)
                    .collect::<Vec<Vec3>>()
            };
            for (got, want) in rough(base.cuts(2)).iter().zip(rough(plain.cuts(2))) {
                assert!(want.length() > 1.0e-3);
                assert!(got.distance(want) < 1.0e-5, "{got:?}, want {want:?}");
            }
        }
    }

    /// §9.0: a new vert's normal is the blend of its ends', read here before the
    /// enclosing operator's refresh replaces it.
    #[test]
    fn placed_verts_store_the_blend_of_their_ends_normals() {
        for cuts in [1usize, 2] {
            let (mut mesh, corners, sides) = folded_fill_face(4);
            let params = SubdivideParams::default().cuts(cuts as u32).smooth(0.8);
            let ends: Vec<GuideEnd> = corners.iter().map(|&v| guide_end(&mesh, v)).collect();
            let runs: Vec<Vec<GuideEnd>> = (0..4)
                .map(|side| guide_run([ends[side], ends[(side + 1) % 4]], cuts, &params, None))
                .collect();
            let mut want: Vec<DVec3> = runs.iter().flatten().map(|end| end.no).collect();
            for bar in 0..cuts {
                let pair = [runs[0][bar], runs[2][cuts - 1 - bar]];
                want.extend(
                    guide_run(pair, cuts, &params, None)
                        .iter()
                        .map(|end| end.no),
                );
            }

            let got = mesh.run_operator_refreshing_normals(|mesh| {
                ran(mesh.subdivide_edges(&sides, params));
                let verts = mesh.vert_keys();
                verts[5..]
                    .iter()
                    .map(|&vert| mesh.vertex_normal(vert).as_dvec3())
                    .collect::<Vec<DVec3>>()
            });

            assert_eq!(got.len(), want.len());
            for (got, want) in got.iter().zip(&want) {
                assert!(
                    got.distance(*want) < 1.0e-6,
                    "{cuts} cuts: {got:?}, want {want:?}"
                );
            }
        }
    }

    /// §9.1.2: a lean of 0.006 radians is under the small-arc threshold and gives
    /// no bow, while 0.008 is over it. The centre of so flat an arc is far away,
    /// which leaves a few 1e-5 of rounding (§9.1.4).
    #[test]
    fn smooth_lays_a_small_arc_straight() {
        for (lean, bows) in [(0.004f32, false), (0.006, false), (0.008, true)] {
            for cuts in [1, 2] {
                let mut mesh = LoopMesh::new();
                let face = unit_quad(&mut mesh);
                let verts = mesh.face_vert_keys(face);
                let first = mesh.edge_keys()[0];
                mesh.set_vertex_normal(verts[0], Vec3::new(-lean.sin(), 0.0, lean.cos()));
                mesh.set_vertex_normal(verts[1], Vec3::new(lean.sin(), 0.0, lean.cos()));

                let params = SubdivideParams::default().cuts(cuts).smooth(1.0);
                ran(mesh.subdivide_edges(&[first], params));

                for &vert in &mesh.vert_keys()[4..] {
                    let height = mesh.vertex_position(vert).z;
                    assert_eq!(height.abs() > 1.0e-3, bows, "lean {lean}: {height}");
                    assert!(bows || height.abs() < 1.0e-4, "lean {lean}: {height}");
                }
            }
        }
    }

    // ---- §3.2: a cut position per edge ----

    /// §3.2: each position runs from its own edge's first stored end, and no
    /// position changes how the face fills.
    #[test]
    fn position_places_each_cut_from_its_edges_first_stored_end() {
        for t in [0.25, 0.1, 0.0, 1.0, -0.5, 1.5] {
            let mut mesh = LoopMesh::new();
            let verts = [(0.1, 0.2), (2.3, 0.0), (2.0, 1.9), (0.0, 2.1)]
                .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.3)));
            let stored = [[0, 1], [2, 1], [2, 3], [0, 3]];
            let edges = stored.map(|ends| {
                mesh.create_edge(ends.map(|end: usize| verts[end]), EdgeCreateFlags::NONE)
            });
            mesh.face_create(&verts, &edges, FaceCreateFlags::NONE);
            // The last edge has no entry.
            let at = [t, 0.75, t, 0.5];
            let want: Vec<Vec3> = stored
                .iter()
                .zip(at)
                .map(|(ends, t)| {
                    let [from, to] = ends.map(|end| mesh.vertex_position(verts[end]));
                    from + (to - from) * t
                })
                .collect();
            let positions = edges.into_iter().zip(at).take(3).collect();

            let geom = ran(mesh.subdivide_edges_at(&edges, SubdivideParams::default(), &positions));

            assert_eq!(counts(&mesh), (9, 12, 4), "t = {t}");
            let got: Vec<Vec3> = geom
                .split_verts
                .iter()
                .map(|&vert| mesh.vertex_position(vert))
                .collect();
            assert_eq!(got, want, "t = {t}");
        }
    }

    #[test]
    fn position_blends_corner_layers_and_copies_vertex_layers_past_the_ends() {
        for (t, vertex_number, corner_numbers) in [
            (0.25, 13, [13, 50]),
            (0.0, 10, [10, 40]),
            (1.0, 20, [20, 80]),
            (-0.5, 10, [5, 20]),
            (1.5, 20, [25, 100]),
        ] {
            let mut fixture = OpposedTriangles::new();
            let desc = ElementAttributeDesc::numeric("number", AttrType::I32);
            let on_verts = fixture
                .mesh
                .register_vertex_attribute(desc.clone())
                .unwrap();
            let on_corners = fixture.mesh.register_loop_attribute(desc).unwrap();
            for (vertex, number, numbers) in
                [(fixture.start, 10, [10, 40]), (fixture.end, 20, [20, 80])]
            {
                let corners = fixture.corners_at(vertex);
                let mesh = &mut fixture.mesh;
                mesh.vertex_attribs_mut()
                    .set_i32(on_verts, vertex.as_usize(), number);
                for (corner, number) in corners.into_iter().zip(numbers) {
                    mesh.loop_attribs_mut()
                        .set_i32(on_corners, corner.as_usize(), number);
                }
            }
            let (mut mesh, edge) = (fixture.mesh, fixture.edge);

            let geom = ran(mesh.subdivide_edges_at(
                &[edge],
                SubdivideParams::default(),
                &HashMap::from([(edge, t)]),
            ));

            let cut = geom.split_verts[0];
            assert_eq!(
                mesh.vertex_attribs().get_i32(on_verts, cut.as_usize()),
                Some(vertex_number),
                "t = {t}"
            );
            // Each triangle is halved, and both halves keep the corner value.
            let mut got: Vec<i32> = mesh
                .face_keys()
                .into_iter()
                .flat_map(|face| mesh.face_loop_keys(face))
                .filter(|&corner| mesh.loop_vertex(corner) == cut)
                .map(|corner| {
                    let attribs = mesh.loop_attribs();
                    attribs.get_i32(on_corners, corner.as_usize()).unwrap()
                })
                .collect();
            got.sort_unstable();
            let [low, high] = corner_numbers;
            assert_eq!(got, [low, low, high, high], "t = {t}");
        }
    }

    /// §3.2: nothing but the entry of an edge cut once is read, and an edge listed
    /// twice is still cut once.
    #[test]
    fn position_is_read_only_for_an_edge_cut_once() {
        let cut = |cuts: u32, positions: fn(&[EdgeKey], EdgeKey) -> HashMap<EdgeKey, f32>| {
            let mut mesh = LoopMesh::new();
            unit_quad(&mut mesh);
            let edges = mesh.edge_keys();
            let [a, b] = [5.0, 6.0].map(|x| mesh.create_vertex(Vec3::new(x, 0.0, 0.0)));
            let stale = mesh.create_edge([a, b], EdgeCreateFlags::NONE);
            mesh.edge_kill(stale);
            let positions = positions(&edges, stale);
            let params = SubdivideParams::default().cuts(cuts);
            let listed = [edges[0], edges[0]];
            let geom = ran(mesh.subdivide_edges_at(&listed, params, &positions));
            inserted_positions(&mesh, &geom)
        };
        let none = |_: &[EdgeKey], _| HashMap::new();
        let first = |edges: &[EdgeKey], _| HashMap::from([(edges[0], 0.25)]);
        let others = |edges: &[EdgeKey], stale| {
            HashMap::from([
                (edges[0], 0.25),
                (edges[1], 0.75),
                (stale, 0.75),
                (EdgeKey(9999), 0.75),
                (EdgeKey::NULL, 0.75),
            ])
        };
        assert_eq!(cut(2, first), cut(2, none));
        assert_eq!(cut(1, first), [Vec3::new(0.5, 0.0, 0.0)]);
        assert_eq!(cut(1, others), cut(1, first));
    }

    /// §9.0: an edge with an entry is displaced at `t = 0` from the chord position
    /// the entry gives, whatever the entry, and the vert's normal is the first
    /// end's. The centre reads both from the rim.
    #[test]
    fn position_displaces_a_cut_as_its_edges_first_end() {
        let base = SubdivideParams::default();
        let falloffs = [
            SmoothFalloff::Smooth,
            SmoothFalloff::Root,
            SmoothFalloff::Linear,
        ];
        let mut runs = falloffs
            .map(|falloff| base.smooth(0.8).smooth_falloff(falloff))
            .to_vec();
        runs.extend([
            base.fractal(0.4).seed(5),
            base.smooth(1.5).use_sphere(true),
            base.smooth(0.8).fractal(0.4).seed(5),
            base.smooth(1.5).use_sphere(true).fractal(0.4).seed(5),
        ]);
        for params in runs {
            let (mut mesh, corners, sides) = folded_fill_face(4);
            let offset = mesh.fractal_offset(&params);
            let ends: Vec<GuideEnd> = corners.iter().map(|&v| guide_end(&mesh, v)).collect();
            // The last side has no entry.
            let entries = [0.25, 0.5, 1.25];
            let rim: Vec<GuideEnd> = (0..4)
                .map(|side| {
                    let pair = [ends[side], ends[(side + 1) % 4]];
                    let (at, t) = entries.get(side).map_or((0.5, 0.5), |&at| (at, 0.0));
                    let chord = pair[0].co.lerp(pair[1].co, at);
                    GuideEnd {
                        co: guide_position(chord, t, pair, &params, offset),
                        no: pair[0].no.lerp(pair[1].no, t).normalize_or_zero(),
                    }
                })
                .collect();
            let centre = guide_run([rim[0], rim[2]], 1, &params, offset)[0];
            let want: Vec<DVec3> = rim.iter().chain([&centre]).map(|end| end.co).collect();
            let positions = sides
                .iter()
                .zip(entries)
                .map(|(&side, at)| (side, at as f32))
                .collect();

            ran(mesh.subdivide_edges_at(&sides, params, &positions));

            let new_verts = mesh.vert_keys()[5..].to_vec();
            assert_positions(&mesh, &new_verts, &want, &format!("{params:?}"));
            if !params.use_sphere && params.fractal == 0.0 {
                for side in 0..3 {
                    let got = mesh.vertex_position(new_verts[side]).as_dvec3();
                    assert!(got.distance(ends[side].co) < 1.0e-6, "{params:?}, {side}");
                }
            }
        }
    }

    /// §9.0: `smooth` moves a placed cut to the first end on flat geometry too,
    /// where it leaves an evenly spaced cut on its chord.
    #[test]
    fn smooth_moves_a_placed_cut_to_the_first_end_of_a_flat_edge() {
        for (at, smooth) in [(0.5, 0.01), (0.5, 1.0), (0.25, 1.0), (1.5, 0.3)] {
            let mut mesh = LoopMesh::new();
            unit_quad(&mut mesh);
            let edges = mesh.edge_keys();
            let [placed, even] = [edges[1], edges[3]];
            let params = SubdivideParams::default().smooth(smooth);
            let positions = HashMap::from([(placed, at)]);

            let geom = ran(mesh.subdivide_edges_at(&[placed, even], params, &positions));

            let got: Vec<Vec3> = geom
                .split_verts
                .iter()
                .map(|&vert| mesh.vertex_position(vert))
                .collect();
            let want = [Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)];
            for (got, want) in got.iter().zip(want) {
                assert!(got.distance(want) < 1.0e-6, "{at}, {smooth}: {got:?}");
            }
        }
    }

    #[test]
    fn non_finite_positions_do_not_panic() {
        for t in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (mut mesh, _, sides) = folded_fill_face(4);
            let positions: HashMap<EdgeKey, f32> = sides.iter().map(|&side| (side, t)).collect();
            let bisected = mesh.bisect_edges_at(&sides, 1, &positions);
            assert_eq!(bisected.verts.len(), 4, "{t}");

            let base = SubdivideParams::default().fractal(0.4).seed(5);
            for params in [base, base.smooth(0.8), base.smooth(1.5).use_sphere(true)] {
                let (mut mesh, _, sides) = folded_fill_face(4);
                let positions = sides.iter().map(|&side| (side, t)).collect();
                ran(mesh.subdivide_edges_at(&sides, params, &positions));
                // The quad's four cells and the flap's two halves.
                assert_eq!(mesh.face_count(), 6, "{t}, {params:?}");
            }
        }
    }
}
