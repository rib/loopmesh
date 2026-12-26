//! Shared fixtures for the unit tests in the `loopmesh` child modules —
//! `euler` / `mid` / `ops` (operators) and `radial` / `normals` / `index`
//! (kernel). Compiled only under `#[cfg(test)]`.

use glam::Vec3;

use crate::loopmesh::*;

/// Build a single n-gon face from a ring of positions, creating the
/// perimeter verts and edges. Returns the face key.
pub(crate) fn create_face_from_verts(mesh: &mut LoopMesh, coords: &[Vec3]) -> FaceKey {
    let mut verts = vec![];
    for v in coords {
        verts.push(mesh.create_vertex(*v));
    }
    let mut edges = vec![];
    for i in 0..(verts.len() - 1) {
        edges.push(mesh.create_edge([verts[i], verts[i + 1]], EdgeCreateFlags::NONE));
    }
    edges.push(mesh.create_edge([verts[verts.len() - 1], verts[0]], EdgeCreateFlags::NONE));

    mesh.face_create(&verts, &edges, FaceCreateFlags::NONE)
}

/// A face around `verts` whose every side is a new edge, so it can visit a vertex
/// more than once. The edges are made in ring order from side `first_side`, and a
/// vertex's fan starts from the first of them at it.
pub(crate) fn create_face_with_own_edges(
    mesh: &mut LoopMesh,
    verts: &[VertexKey],
    first_side: usize,
) -> FaceKey {
    let len = verts.len();
    let mut edges = vec![EdgeKey::NULL; len];
    for side in (0..len).map(|offset| (first_side + offset) % len) {
        let ends = [verts[side], verts[(side + 1) % len]];
        edges[side] = mesh.create_edge(ends, EdgeCreateFlags::NONE);
    }
    mesh.face_create(verts, &edges, FaceCreateFlags::NONE)
}

/// Build a unit cube (8 verts, 12 edges, 6 quad faces). Used by tests that
/// need a closed manifold solid.
pub(crate) fn mesh_add_cube(mesh: &mut LoopMesh) {
    let v0 = mesh.create_vertex(Vec3::new(1.0, -1.0, -1.0));
    let v1 = mesh.create_vertex(Vec3::new(-1.0, -1.0, -1.0));
    let v2 = mesh.create_vertex(Vec3::new(-1.0, 1.0, -1.0));
    let v3 = mesh.create_vertex(Vec3::new(1.0, 1.0, -1.0));
    let v4 = mesh.create_vertex(Vec3::new(1.0, -1.0, 1.0));
    let v5 = mesh.create_vertex(Vec3::new(-1.0, -1.0, 1.0));
    let v6 = mesh.create_vertex(Vec3::new(-1.0, 1.0, 1.0));
    let v7 = mesh.create_vertex(Vec3::new(1.0, 1.0, 1.0));

    let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
    let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
    let e2 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
    let e3 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);

    let e4 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
    let e5 = mesh.create_edge([v5, v6], EdgeCreateFlags::NONE);
    let e6 = mesh.create_edge([v6, v7], EdgeCreateFlags::NONE);
    let e7 = mesh.create_edge([v7, v4], EdgeCreateFlags::NONE);

    let e8 = mesh.create_edge([v0, v4], EdgeCreateFlags::NONE);
    let e9 = mesh.create_edge([v1, v5], EdgeCreateFlags::NONE);
    let e10 = mesh.create_edge([v2, v6], EdgeCreateFlags::NONE);
    let e11 = mesh.create_edge([v3, v7], EdgeCreateFlags::NONE);

    mesh.face_create(&[v0, v1, v2, v3], &[e0, e1, e2, e3], FaceCreateFlags::NONE); // Front
    mesh.face_create(&[v1, v5, v6, v2], &[e9, e5, e10, e1], FaceCreateFlags::NONE); // Right
    mesh.face_create(&[v5, v4, v7, v6], &[e4, e7, e6, e5], FaceCreateFlags::NONE); // Back
    mesh.face_create(&[v4, v0, v3, v7], &[e8, e3, e11, e7], FaceCreateFlags::NONE); // Left
    mesh.face_create(
        &[v3, v2, v6, v7],
        &[e2, e10, e6, e11],
        FaceCreateFlags::NONE,
    ); // Top
    mesh.face_create(&[v0, v4, v5, v1], &[e8, e4, e9, e0], FaceCreateFlags::NONE);
    // Bottom
}

/// Every live face's stored normal equals the one computed from its corners,
/// as a flagged operator leaves the mesh on return (`BMESH.md` §11.3).
pub(crate) fn assert_face_normals_refreshed(mesh: &LoopMesh) {
    let mut faces = mesh.mesh_faces();
    while let Some(face) = faces.next(mesh) {
        assert_eq!(
            mesh.face_normal(face),
            mesh.face_compute_normal(face),
            "face {face:?} stored normal is not the refreshed one"
        );
    }
}

/// The value [`distinct_corner_mesh`] gives source face `face`'s corner at
/// vertex `vertex`.
pub(crate) fn corner_id(face: usize, vertex: usize) -> i32 {
    100 * (face as i32 + 1) + vertex as i32
}

/// The material [`distinct_corner_mesh`] gives source face `face`.
pub(crate) fn source_material(face: usize) -> i32 {
    face as i32 + 1
}

/// A mesh whose sources can be told apart: every face outside `destinations`
/// has its own material and a distinct integer loop value on each corner, so a
/// copied value names the corner it came from. Destinations keep the defaults.
pub(crate) struct DistinctCornerMesh {
    pub(crate) mesh: LoopMesh,
    pub(crate) verts: Vec<VertexKey>,
    pub(crate) faces: Vec<FaceKey>,
    pub(crate) corner_layer: ElementAttributeKey,
}

pub(crate) fn distinct_corner_mesh(
    positions: &[[f32; 3]],
    face_verts: &[&[usize]],
    destinations: &[usize],
) -> DistinctCornerMesh {
    let mut mesh = LoopMesh::new();
    let corner_layer = mesh
        .register_loop_attribute(ElementAttributeDesc::numeric(
            AttributeKey::custom("corner_id"),
            AttrType::I32,
        ))
        .expect("corner layer registers");
    let verts: Vec<VertexKey> = positions
        .iter()
        .map(|&position| mesh.create_vertex(Vec3::from(position)))
        .collect();
    let mut faces = Vec::with_capacity(face_verts.len());
    for (index, ring) in face_verts.iter().enumerate() {
        let ring_keys: Vec<VertexKey> = ring.iter().map(|&vertex| verts[vertex]).collect();
        let face = mesh.face_create_verts(&ring_keys, FaceCreateFlags::NO_DUPLICATE);
        faces.push(face);
        if destinations.contains(&index) {
            continue;
        }
        mesh.set_face_material_index(face, source_material(index));
        for (face_loop, &vertex) in mesh.face_loop_keys(face).into_iter().zip(ring.iter()) {
            mesh.loop_attribs_mut().set_i32(
                corner_layer,
                face_loop.as_usize(),
                corner_id(index, vertex),
            );
        }
    }
    DistinctCornerMesh {
        mesh,
        verts,
        faces,
        corner_layer,
    }
}

impl DistinctCornerMesh {
    /// `face`'s material and its corner values at `ring`'s vertices, in the
    /// order `ring` lists them. `ring` must name all of `face`'s vertices.
    pub(crate) fn face_data(&self, face: FaceKey, ring: &[usize]) -> (i32, Vec<i32>) {
        let face_loops = self.mesh.face_loop_keys(face);
        assert_eq!(face_loops.len(), ring.len(), "the ring names every corner");
        let values = ring
            .iter()
            .map(|&vertex| {
                let corner = face_loops
                    .iter()
                    .find(|&&face_loop| self.mesh.loop_vertex(face_loop) == self.verts[vertex])
                    .expect("the face has a corner at the vertex");
                self.mesh
                    .loop_attribs()
                    .get_i32(self.corner_layer, corner.as_usize())
                    .expect("corner value read-back")
            })
            .collect();
        (self.mesh.face_material_index(face), values)
    }
}

/// One dense layer of each kind no blend writes: the three types that define no
/// interpolation, and a float layer opted out of its own.
pub(crate) struct UnblendedLayers {
    label: ElementAttributeKey,
    byte: ElementAttributeKey,
    bytes: ElementAttributeKey,
    opted_out: ElementAttributeKey,
}

/// What an element holds in [`UnblendedLayers`], in declaration order.
pub(crate) type UnblendedValues = (Option<String>, u8, [u8; 4], f32);

/// The values [`UnblendedLayers::write`] gives the element numbered `id`, none
/// of them a layer default for `id > 0`.
pub(crate) fn unblended_values(id: u8) -> UnblendedValues {
    (
        Some(format!("element {id}")),
        id,
        [id, id + 1, id + 2, id + 3],
        f32::from(id) + 0.5,
    )
}

impl UnblendedLayers {
    pub(crate) fn register(
        mut register: impl FnMut(ElementAttributeDesc) -> anyhow::Result<ElementAttributeKey>,
    ) -> Self {
        Self {
            label: register(ElementAttributeDesc::string("label")).unwrap(),
            byte: register(ElementAttributeDesc::numeric("byte", AttrType::U8)).unwrap(),
            bytes: register(ElementAttributeDesc::numeric("bytes", AttrType::Vec4U8)).unwrap(),
            opted_out: register(
                ElementAttributeDesc::numeric("opted_out", AttrType::F32)
                    .with_interp(InterpPolicy::NoInterp),
            )
            .unwrap(),
        }
    }

    pub(crate) fn write(&self, attribs: &mut ElementAttributes, slot: usize, id: u8) {
        let (label, byte, bytes, opted_out) = unblended_values(id);
        assert!(attribs.set_string(self.label, slot, label));
        assert!(attribs.set_u8(self.byte, slot, byte));
        assert!(attribs.set_vec4u8(self.bytes, slot, bytes));
        assert!(attribs.set_f32(self.opted_out, slot, opted_out));
    }

    pub(crate) fn read(&self, attribs: &ElementAttributes, slot: usize) -> UnblendedValues {
        (
            attribs.get_string(self.label, slot).map(str::to_string),
            attribs.get_u8(self.byte, slot).unwrap(),
            attribs.get_vec4u8(self.bytes, slot).unwrap(),
            attribs.get_f32(self.opted_out, slot).unwrap(),
        )
    }
}

/// Two triangles on one edge, the first running along it from `start` to `end`
/// and the second from `end` to `start`, with [`UnblendedLayers`] on vertices,
/// edges and corners. Every vertex, edge and corner holds its own id.
pub(crate) struct OpposedTriangles {
    pub(crate) mesh: LoopMesh,
    pub(crate) start: VertexKey,
    pub(crate) end: VertexKey,
    pub(crate) edge: EdgeKey,
    pub(crate) faces: [FaceKey; 2],
    pub(crate) vertex_layers: UnblendedLayers,
    pub(crate) edge_layers: UnblendedLayers,
    pub(crate) corner_layers: UnblendedLayers,
}

impl OpposedTriangles {
    pub(crate) const START_ID: u8 = 1;
    pub(crate) const END_ID: u8 = 2;
    pub(crate) const EDGE_ID: u8 = 50;
    /// The id of each face's corner where its run along the edge starts.
    pub(crate) const RUN_START_IDS: [u8; 2] = [101, 111];

    pub(crate) fn new() -> Self {
        let mut mesh = LoopMesh::new();
        let start = mesh.create_vertex(Vec3::ZERO);
        let end = mesh.create_vertex(Vec3::X);
        let above = mesh.create_vertex(Vec3::Y);
        let below = mesh.create_vertex(-Vec3::Y);
        let edge = mesh.create_edge([start, end], EdgeCreateFlags::NONE);
        let faces = [[start, end, above], [end, start, below]]
            .map(|cycle| mesh.face_create_verts(&cycle, FaceCreateFlags::NONE));

        let vertex_layers = UnblendedLayers::register(|desc| mesh.register_vertex_attribute(desc));
        let edge_layers = UnblendedLayers::register(|desc| mesh.register_edge_attribute(desc));
        let corner_layers = UnblendedLayers::register(|desc| mesh.register_loop_attribute(desc));
        for (vertex, id) in [
            (start, Self::START_ID),
            (end, Self::END_ID),
            (above, 3),
            (below, 4),
        ] {
            vertex_layers.write(&mut mesh.vertex_attribs, vertex.as_usize(), id);
        }
        for (other, id) in mesh.edge_keys().into_iter().zip(60..) {
            let id = if other == edge { Self::EDGE_ID } else { id };
            edge_layers.write(&mut mesh.edge_attribs, other.as_usize(), id);
        }
        for ((face, run_start), first_id) in
            faces.into_iter().zip([start, end]).zip(Self::RUN_START_IDS)
        {
            let mut corner = mesh
                .iter_face_loops(face)
                .find(|&corner| mesh.loop_vertex(corner) == run_start)
                .unwrap();
            for id in first_id..first_id + 3 {
                corner_layers.write(&mut mesh.loop_attribs, corner.as_usize(), id);
                corner = mesh.loop_next(corner);
            }
        }

        Self {
            mesh,
            start,
            end,
            edge,
            faces,
            vertex_layers,
            edge_layers,
            corner_layers,
        }
    }

    pub(crate) fn corners_at(&self, vertex: VertexKey) -> [LoopKey; 2] {
        self.faces.map(|face| {
            self.mesh
                .iter_face_loops(face)
                .find(|&corner| self.mesh.loop_vertex(corner) == vertex)
                .unwrap()
        })
    }

    pub(crate) fn vertex_values(&self, vertex: VertexKey) -> UnblendedValues {
        self.vertex_layers
            .read(&self.mesh.vertex_attribs, vertex.as_usize())
    }

    pub(crate) fn edge_values(&self, edge: EdgeKey) -> UnblendedValues {
        self.edge_layers
            .read(&self.mesh.edge_attribs, edge.as_usize())
    }

    pub(crate) fn corner_values(&self, vertex: VertexKey) -> [UnblendedValues; 2] {
        self.corners_at(vertex).map(|corner| {
            self.corner_layers
                .read(&self.mesh.loop_attribs, corner.as_usize())
        })
    }
}
