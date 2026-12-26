use crate::loopmesh::math::lerp_one_term;
use crate::loopmesh::*;

impl LoopMesh {
    /// Parameterized edge split. Splits `edge` at a vertex positioned at
    /// `lerp(near_vertex.pos, far_endpoint.pos, fac)`, where `fac == 0`
    /// places the new vertex on top of `near_vertex` and `fac == 1` on
    /// top of the far endpoint. Returns `(new_vertex, new_edge)` — same
    /// shape as the underlying SEMV call.
    ///
    /// Layers that interpolate are blended at `fac` on the new vertex and
    /// loops. The rest keep the raw split's copy
    /// (`bmesh-guides/RADIAL_EDGE_STRUCTURE.md` §10.1), except that at
    /// `fac >= 1` the vertex copies every layer of the far endpoint.
    ///
    /// The new vertex's stored normal and flags are `near_vertex`'s at every
    /// `fac`, bar selection: it comes out unselected. The new edge copies every
    /// flag of `edge`, selection included, which the raw split leaves clear
    /// (§10).
    pub fn edge_split(
        &mut self,
        edge: EdgeKey,
        near_vertex: VertexKey,
        fac: f32,
    ) -> (VertexKey, EdgeKey) {
        let far = self
            .edges
            .get(edge)
            .other_vertex(near_vertex)
            .expect("near_vertex must belong to edge");
        let p_near = self.vertex_position(near_vertex);
        let p_far = self.vertex_position(far);

        let (v_new, e_new) = self.euler_split_edge_make_vert(near_vertex, edge);
        self.set_vertex_position(v_new, lerp_one_term(p_near, p_far, fac));
        self.edges.get_mut(e_new).eflags = self.edges.get(edge).eflags;

        // The raw split has already copied every layer, the vertex's from
        // `near_vertex`, which is all a vertex at `fac <= 0` takes. What follows
        // writes over the copy in the layers that interpolate, and in every
        // vertex layer at `fac >= 1`.
        if fac > 0.0 || fac.is_nan() {
            self.interpolate_vertex_pair(v_new, near_vertex, far, fac);
        }
        if !self.loop_attribs.is_empty() {
            // Each face's run along the old edge has one loop on `edge` now:
            // the new loop, or the one before it.
            let mut it = self.radial_loops(edge);
            while let Some(l) = it.next(self) {
                let l_new = if self.loops.get(l).vertex == v_new {
                    l
                } else {
                    self.loops.get(l).face_loop_links.next
                };
                let DoubleLinks {
                    next: l_after,
                    prev: l_before,
                } = self.loops.get(l_new).face_loop_links;
                let (w_before, w_after) = if self.loops.get(l_before).vertex == near_vertex {
                    (1.0 - fac, fac)
                } else {
                    (fac, 1.0 - fac)
                };
                let sources = [
                    (w_before, l_before.as_usize()),
                    (w_after, l_after.as_usize()),
                ];
                self.loop_attribs
                    .interpolate_into(l_new.as_usize(), &sources);
            }
        }

        (v_new, e_new)
    }

    /// Uniformly subdivides `edge` into `numcuts + 1` segments, returning the
    /// `numcuts` new vertices in order from `near_vertex` toward the far
    /// endpoint of `edge`.
    ///
    /// `numcuts == 0` returns an empty Vec. `numcuts == 1` returns a single
    /// midpoint.
    pub fn edge_split_n(
        &mut self,
        edge: EdgeKey,
        near_vertex: VertexKey,
        numcuts: u32,
    ) -> Vec<VertexKey> {
        let mut out = Vec::with_capacity(numcuts as usize);
        // After each SEMV with `current_near` as tail: `edge` (= current_edge)
        // still spans (far, new_vertex), so we keep splitting it but re-anchor
        // the named near vertex to the freshly created vertex so subsequent
        // `fac` values continue to march toward `far`.
        let mut current_edge = edge;
        let mut current_near = near_vertex;
        for i in 0..numcuts {
            // Remaining segment from current_near→far has (numcuts - i + 1)
            // sub-segments; the next cut sits 1/(numcuts - i + 1) of the way.
            let fac = 1.0_f32 / (numcuts as f32 - i as f32 + 1.0);
            let (v_new, _e_new) = self.edge_split(current_edge, current_near, fac);
            out.push(v_new);
            current_near = v_new;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::loopmesh::test_support::{unblended_values, OpposedTriangles, UnblendedLayers};
    use crate::loopmesh::*;
    use glam::Vec3;

    const NEAR_ROW: [(u32, f32); 2] = [(0, 0.0), (1, 0.5)];
    const FAR_ROW: [(u32, f32); 2] = [(2, 0.0), (3, 0.75)];

    struct Split {
        vertex_row: Vec<(u32, f32)>,
        mask: f32,
        corner_row: Vec<(u32, f32)>,
    }

    /// Split a triangle's `v0 -> v1` edge at `factor`, `v0` near. Both
    /// endpoints' deform rows hold a member at zero, the far endpoint's dense
    /// `mask` is infinite, and the corners at the endpoints carry rows in an
    /// ordinary loop family.
    fn split_at(factor: f32) -> Split {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::ZERO);
        let v1 = mesh.create_vertex(Vec3::X);
        let v2 = mesh.create_vertex(Vec3::Y);
        let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e2 = mesh.create_edge([v2, v0], EdgeCreateFlags::NONE);
        let face = mesh.face_create(&[v0, v1, v2], &[e0, e1, e2], FaceCreateFlags::NONE);

        let deform = mesh
            .register_vertex_sparse_family(SparseFamilyDesc::deform())
            .unwrap();
        let mask = mesh
            .register_vertex_attribute(ElementAttributeDesc::numeric("mask", AttrType::F32))
            .unwrap();
        let corners = mesh
            .register_loop_sparse_family(SparseFamilyDesc::summing("corners"))
            .unwrap();
        for (vertex, row, mask_value) in [(v0, NEAR_ROW, 0.25), (v1, FAR_ROW, f32::INFINITY)] {
            for (index, value) in row {
                let member = SparseMember::new(deform, index);
                assert!(mesh
                    .vertex_attribs_mut()
                    .set_sparse(member, vertex.as_usize(), value));
            }
            mesh.vertex_attribs_mut()
                .set_f32(mask, vertex.as_usize(), mask_value);
        }
        let face_loops: Vec<LoopKey> = mesh.iter_face_loops(face).collect();
        for corner in face_loops {
            let entries: &[(u32, f32)] = match mesh.loop_vertex(corner) {
                vertex if vertex == v0 => &[(0, 0.0), (4, 0.4)],
                vertex if vertex == v1 => &[(5, 0.5)],
                _ => &[],
            };
            for &(index, value) in entries {
                let member = SparseMember::new(corners, index);
                assert!(mesh
                    .loop_attribs_mut()
                    .set_sparse(member, corner.as_usize(), value));
            }
        }

        let (v_new, _) = mesh.edge_split(e0, v0, factor);

        let new_corner = mesh
            .iter_face_loops(face)
            .find(|&corner| mesh.loop_vertex(corner) == v_new)
            .unwrap();
        Split {
            vertex_row: mesh
                .vertex_attribs()
                .sparse_row(deform, v_new.as_usize())
                .to_vec(),
            mask: mesh
                .vertex_attribs()
                .get_f32(mask, v_new.as_usize())
                .unwrap(),
            corner_row: mesh
                .loop_attribs()
                .sparse_row(corners, new_corner.as_usize())
                .to_vec(),
        }
    }

    #[test]
    fn edge_split_copies_the_endpoint_vertex_at_the_ends_of_its_range() {
        for factor in [0.0, -0.25] {
            let split = split_at(factor);
            assert_eq!(split.vertex_row, NEAR_ROW, "factor {factor}");
            // A blend would give 1 * 0.25 + 0 * inf = NaN.
            assert_eq!(split.mask, 0.25, "factor {factor}");
        }
        for factor in [1.0, 1.5] {
            let split = split_at(factor);
            assert_eq!(split.vertex_row, FAR_ROW, "factor {factor}");
            assert_eq!(split.mask, f32::INFINITY, "factor {factor}");
        }

        let split = split_at(0.5);
        assert_eq!(split.vertex_row, [(1, 0.25), (3, 0.375)]);
        assert!(split_at(f32::NAN).mask.is_nan());
    }

    /// `RADIAL_EDGE_STRUCTURE.md` §10.1, vertex: the copy comes from the end the
    /// factor is measured from, and from the far end only at `factor >= 1`.
    #[test]
    fn edge_split_copies_unblended_vertex_layers_from_the_end_it_measures_from() {
        for near_is_start in [true, false] {
            for factor in [-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5] {
                let mut fixture = OpposedTriangles::new();
                let (near, near_id, far_id) = if near_is_start {
                    (
                        fixture.start,
                        OpposedTriangles::START_ID,
                        OpposedTriangles::END_ID,
                    )
                } else {
                    (
                        fixture.end,
                        OpposedTriangles::END_ID,
                        OpposedTriangles::START_ID,
                    )
                };
                let (v_new, _) = fixture.mesh.edge_split(fixture.edge, near, factor);
                let expected = if factor < 1.0 { near_id } else { far_id };
                assert_eq!(
                    fixture.vertex_values(v_new),
                    unblended_values(expected),
                    "factor {factor}, near is start: {near_is_start}"
                );
            }
        }
    }

    /// `RADIAL_EDGE_STRUCTURE.md` §10.1, corner: each new corner copies the one
    /// before it in its own face, whatever the factor and the named end.
    #[test]
    fn edge_split_copies_unblended_corner_layers_from_the_corner_before() {
        for near_is_start in [true, false] {
            for factor in [0.0, 0.25, 0.75, 1.0] {
                let mut fixture = OpposedTriangles::new();
                let near = if near_is_start {
                    fixture.start
                } else {
                    fixture.end
                };
                let (v_new, _) = fixture.mesh.edge_split(fixture.edge, near, factor);
                assert_eq!(
                    fixture.corner_values(v_new),
                    OpposedTriangles::RUN_START_IDS.map(unblended_values),
                    "factor {factor}, near is start: {near_is_start}"
                );
            }
        }
    }

    /// Each run a face makes along the split edge gains its own corner, copied
    /// and blended from that run's two corners. A face can run along the edge
    /// twice, with other corners between the runs or none, and any number of
    /// faces can share the edge.
    #[test]
    fn edge_split_gives_every_run_along_the_edge_its_own_corner() {
        const FACTOR: f32 = 0.25;
        // Vertices 0 and 1 are the edge's ends. A corner's id is its position
        // over all the cycles, and its blended value the square of that.
        let cases: [(&str, &[&[usize]], usize); 3] = [
            ("three faces", &[&[0, 1, 2], &[1, 0, 3], &[0, 1, 4]], 3),
            ("one face twice", &[&[0, 2, 3, 0, 1, 4, 5, 1]], 2),
            ("one face there and back", &[&[0, 1, 0, 2, 3]], 2),
        ];
        for (name, cycles, run_count) in cases {
            for near_index in [0, 1] {
                let mut mesh = LoopMesh::new();
                let verts: Vec<VertexKey> = (0..6u8)
                    .map(|i| mesh.create_vertex(Vec3::new(f32::from(i), f32::from(i * i), 0.0)))
                    .collect();
                let edge = mesh.create_edge([verts[0], verts[1]], EdgeCreateFlags::NONE);
                let faces: Vec<FaceKey> = cycles
                    .iter()
                    .map(|cycle| {
                        let cycle: Vec<VertexKey> = cycle.iter().map(|&i| verts[i]).collect();
                        mesh.face_create_verts(&cycle, FaceCreateFlags::NONE)
                    })
                    .collect();
                let layers = UnblendedLayers::register(|desc| mesh.register_loop_attribute(desc));
                let mask = mesh
                    .register_loop_attribute(ElementAttributeDesc::numeric("mask", AttrType::F32))
                    .unwrap();
                let corners: Vec<LoopKey> = faces
                    .iter()
                    .flat_map(|&face| mesh.iter_face_loops(face).collect::<Vec<_>>())
                    .collect();
                let square = |id: u8| f32::from(id) * f32::from(id);
                for (&corner, id) in corners.iter().zip(1..) {
                    layers.write(&mut mesh.loop_attribs, corner.as_usize(), id);
                    mesh.loop_attribs
                        .set_f32(mask, corner.as_usize(), square(id));
                }
                let id_of = |corner: LoopKey| {
                    let position = corners.iter().position(|&other| other == corner);
                    position.unwrap() as u8 + 1
                };
                let near = verts[near_index];
                let runs: Vec<(LoopKey, LoopKey)> = corners
                    .iter()
                    .filter(|&&corner| mesh.loop_edge(corner) == edge)
                    .map(|&corner| (corner, mesh.loop_next(corner)))
                    .collect();
                assert_eq!(runs.len(), run_count, "{name}");

                let (v_new, _) = mesh.edge_split(edge, near, FACTOR);
                mesh.validate_topology();

                for (before, after) in runs {
                    let added = mesh.loop_next(before);
                    assert_eq!(mesh.loop_vertex(added), v_new, "{name}");
                    assert_eq!(mesh.loop_next(added), after, "{name}");
                    assert_eq!(
                        layers.read(&mesh.loop_attribs, added.as_usize()),
                        unblended_values(id_of(before)),
                        "{name}, near {near_index}"
                    );
                    let (at_near, at_far) = if mesh.loop_vertex(before) == near {
                        (before, after)
                    } else {
                        (after, before)
                    };
                    assert_eq!(
                        mesh.loop_attribs.get_f32(mask, added.as_usize()),
                        Some(0.75 * square(id_of(at_near)) + 0.25 * square(id_of(at_far))),
                        "{name}, near {near_index}"
                    );
                }
            }
        }
    }

    /// The blend writes over the whole of the raw split's copy: none of the near
    /// row's members survive in a sparse row for having been copied first, and
    /// each face's corner blends its own two sources the right way round.
    #[test]
    fn edge_split_blend_leaves_nothing_of_the_copy() {
        let mut fixture = OpposedTriangles::new();
        let (start, end) = (fixture.start, fixture.end);
        let mesh = &mut fixture.mesh;
        let deform = mesh
            .register_vertex_sparse_family(SparseFamilyDesc::deform())
            .unwrap();
        // Six entries, so the copied row spills out of its inline storage.
        for index in 0..6 {
            let value = if index == 5 { 0.5 } else { 0.0 };
            let member = SparseMember::new(deform, index);
            assert!(mesh
                .vertex_attribs_mut()
                .set_sparse(member, start.as_usize(), value));
        }
        let mask = mesh
            .register_loop_attribute(ElementAttributeDesc::numeric("mask", AttrType::F32))
            .unwrap();
        for (vertex, values) in [(start, [0.0, 8.0]), (end, [4.0, 16.0])] {
            for (corner, value) in fixture.corners_at(vertex).into_iter().zip(values) {
                assert!(fixture
                    .mesh
                    .loop_attribs_mut()
                    .set_f32(mask, corner.as_usize(), value));
            }
        }

        let (v_new, _) = fixture.mesh.edge_split(fixture.edge, start, 0.25);

        assert_eq!(
            fixture
                .mesh
                .vertex_attribs()
                .sparse_row(deform, v_new.as_usize()),
            [(5, 0.375)]
        );
        assert_eq!(
            fixture
                .corners_at(v_new)
                .map(|corner| fixture.mesh.loop_attribs().get_f32(mask, corner.as_usize())),
            [Some(1.0), Some(10.0)]
        );
    }

    #[test]
    fn edge_split_still_blends_corner_data_at_the_ends() {
        assert_eq!(split_at(0.0).corner_row, [(4, 0.4)]);
        assert_eq!(split_at(1.0).corner_row, [(5, 0.5)]);
        assert_eq!(split_at(0.5).corner_row, [(4, 0.2), (5, 0.25)]);
    }

    /// `RADIAL_EDGE_STRUCTURE.md` §10: the new vertex's normal and flags are the
    /// measured end's at every factor, though at a factor of 1 its layers are the
    /// far end's. The new edge takes the split edge's flags, selection included.
    #[test]
    fn edge_split_copies_normal_and_flags_from_the_end_it_measures_from() {
        for near_is_start in [true, false] {
            for factor in [0.0, 0.25, 1.0] {
                for edge_selection in [ElementFlags::SELECTED, ElementFlags::NONE] {
                    let mut fixture = OpposedTriangles::new();
                    let (near, far) = if near_is_start {
                        (fixture.start, fixture.end)
                    } else {
                        (fixture.end, fixture.start)
                    };
                    let edge = fixture.edge;
                    let mesh = &mut fixture.mesh;
                    let near_normal = Vec3::new(0.0, 0.6, 0.8);
                    mesh.set_vertex_normal(near, near_normal);
                    mesh.set_vertex_normal(far, Vec3::X);
                    let near_flags = ElementFlags::HIDDEN | ElementFlags::TAG0;
                    let edge_flags = ElementFlags::HIDDEN | ElementFlags::TAG2 | edge_selection;
                    mesh.vertices.get_mut(near).eflags = near_flags | ElementFlags::SELECTED;
                    mesh.vertices.get_mut(far).eflags = ElementFlags::TAG1;
                    mesh.edges.get_mut(edge).eflags = edge_flags;

                    let (v_new, e_new) = mesh.edge_split(edge, near, factor);

                    assert_eq!(
                        (mesh.vert_flags(v_new), mesh.edge_flags(e_new)),
                        (near_flags, edge_flags),
                        "factor {factor}, near is start: {near_is_start}"
                    );
                    assert_eq!(mesh.vertex_normal(v_new), near_normal, "factor {factor}");
                    assert_eq!(mesh.edge_flags(edge), edge_flags);
                }
            }
        }
    }
}
