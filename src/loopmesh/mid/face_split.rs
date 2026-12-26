use glam::Vec3;

use crate::loopmesh::*;

impl LoopMesh {
    /// Splits `face` by a new edge from `v1` to `v2`, each taken at its first corner,
    /// counted from the face's first corner. To choose the corner on a face that visits a
    /// vertex more than once, use [`Self::face_split_at_corners`]. Returns
    /// `(new_face, new_edge)`, or `None` with the mesh untouched if either vertex is
    /// absent from the face or the split is refused between those two corners.
    ///
    /// The new face takes `face`'s layers, stored normal and every flag except
    /// selection. `face` keeps all of its own, selection included.
    pub fn face_split(
        &mut self,
        face: FaceKey,
        v1: VertexKey,
        v2: VertexKey,
    ) -> Option<(FaceKey, EdgeKey)> {
        self.face_split_reusing(face, v1, v2, false)
    }

    /// [`Self::face_split`] with the choice of edge
    /// [`Self::face_split_at_corners`] describes.
    pub fn face_split_reusing(
        &mut self,
        face: FaceKey,
        v1: VertexKey,
        v2: VertexKey,
        reuse_existing_edge: bool,
    ) -> Option<(FaceKey, EdgeKey)> {
        let corner1 = self.face_first_corner_at(face, v1)?;
        let corner2 = self.face_first_corner_at(face, v2)?;
        self.face_split_at_corners(face, corner1, corner2, reuse_existing_edge)
    }

    /// Splits `face` by an edge from `corner1`'s vertex to `corner2`'s
    /// (RADIAL_EDGE_STRUCTURE.md §8.3). `face` keeps the corners from `corner1` up to
    /// `corner2`, and the new face those from `corner2` round to `corner1`. Returns
    /// `(new_face, new_edge)`.
    ///
    /// Returns `None` with the mesh untouched if the two corners are neighbours in the
    /// face's loop cycle, sit at one vertex, or are not both on `face`. Other corners at
    /// the same vertices do not matter: on a face that visits a vertex more than once,
    /// the new edge can run beside a perimeter edge between the same two vertices.
    ///
    /// When `reuse_existing_edge` is set and an edge already joins the two vertices,
    /// that edge is adopted as the splitting edge, with its own attributes and flags,
    /// instead of a duplicate being created (§8.3.1). The reuse path can leave a
    /// duplicate sub-face; the caller is responsible for detecting and removing it.
    pub fn face_split_at_corners(
        &mut self,
        face: FaceKey,
        corner1: LoopKey,
        corner2: LoopKey,
        reuse_existing_edge: bool,
    ) -> Option<(FaceKey, EdgeKey)> {
        // An edge may already join the two vertices elsewhere; the split still runs, and
        // §8.3.1 may adopt that edge.
        if self.loop_face(corner1) != face
            || self.loop_face(corner2) != face
            || self.loop_vertex(corner1) == self.loop_vertex(corner2)
            || self.loop_next(corner1) == corner2
            || self.loop_next(corner2) == corner1
        {
            return None;
        }

        let (new_face, new_edge, new_side_corner) =
            self.euler_split_face_make_edge_reusing(face, corner1, corner2, reuse_existing_edge);

        // new_face copies the source face's CD, its flags except selection, and
        // its stored normal, unrecomputed (`RADIAL_EDGE_STRUCTURE.md` §8.3).
        // Nothing is written to new_edge: one created here has no source edge to
        // inherit from and stays at default values, and an adopted one keeps its
        // own.
        self.face_attribs
            .copy_into(new_face.as_usize(), face.as_usize());
        let source = self.faces.get(face);
        let (source_flags, source_normal) = (source.eflags, source.normal);
        let new_face_data = self.faces.get_mut(new_face);
        new_face_data.eflags = source_flags & !ElementFlags::SELECTED;
        new_face_data.normal = source_normal;

        // Loop interp. The split creates one new corner on each half:
        // kept_side_corner on `face` at corner2's vertex, just before corner1, and
        // new_side_corner on `new_face` at corner1's. Each takes its CD from the
        // corner the split was given at that vertex, now on the opposite half.
        // new_edge's radial does not identify them: an adopted edge can carry other
        // corners, `face`'s own included.
        if !self.loop_attribs.is_empty() {
            let kept_side_corner = self.loop_prev(corner1);
            self.loop_attribs
                .copy_into(new_side_corner.as_usize(), corner1.as_usize());
            self.loop_attribs
                .copy_into(kept_side_corner.as_usize(), corner2.as_usize());
        }

        Some((new_face, new_edge))
    }

    /// Splits `face` along v1–v2 (like [`Self::face_split`]) and then inserts
    /// `cut_positions.len()` intermediate vertices along the new diagonal at
    /// the supplied positions. Returns `(new_face, new_edge, intermediates)`
    /// where `intermediates[i]` is the vertex placed at `cut_positions[i]` —
    /// ordered from `v1` toward `v2`.
    ///
    /// Empty `cut_positions` is valid (degenerate to plain `face_split`).
    /// Returns `None` whenever [`Self::face_split`] does.
    pub fn face_split_n(
        &mut self,
        face: FaceKey,
        v1: VertexKey,
        v2: VertexKey,
        cut_positions: &[Vec3],
    ) -> Option<(FaceKey, EdgeKey, Vec<VertexKey>)> {
        let (new_face, new_edge) = self.face_split(face, v1, v2)?;
        let mids = self.edge_split_n(new_edge, v1, cut_positions.len() as u32);
        for (v_mid, &pos) in mids.iter().zip(cut_positions.iter()) {
            self.set_vertex_position(*v_mid, pos);
        }
        Some((new_face, new_edge, mids))
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use crate::loopmesh::test_support::{create_face_from_verts, create_face_with_own_edges};
    use crate::loopmesh::*;

    /// face_split wrapper produces the same result as SFME but accepts vertex keys.
    #[test]
    fn test_face_split_new_face_copies_stored_normal() {
        // §8.3: the new half copies the source face's stored normal and neither
        // half is recomputed, so on a non-flat quad both keep the pre-split one.
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.6),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);
        mesh.calc_face_normals();
        let stored = mesh.face_normal(face);
        let fv = mesh.face_vert_keys(face);
        let (new_face, _) = mesh.face_split(face, fv[0], fv[2]).unwrap();
        assert_eq!(mesh.face_normal(face), stored);
        assert_eq!(mesh.face_normal(new_face), stored);
        assert_ne!(mesh.face_compute_normal(new_face), stored);
    }

    /// §8.3, *Data on the results*: the new face takes every flag of the source
    /// face except selection, and the source face keeps all of its own.
    #[test]
    fn test_face_split_new_face_copies_every_flag_but_selection() {
        let copied = ElementFlags::HIDDEN
            | ElementFlags::SMOOTH
            | ElementFlags::TAG0
            | ElementFlags::TAG1
            | ElementFlags::TAG2;
        let mut mesh = LoopMesh::new();
        let face = quad(&mut mesh);
        mesh.faces.get_mut(face).eflags = copied | ElementFlags::SELECTED;
        let fv = mesh.face_vert_keys(face);

        let (new_face, _) = mesh.face_split(face, fv[0], fv[2]).unwrap();

        assert_eq!(
            [mesh.face_flags(face), mesh.face_flags(new_face)],
            [copied | ElementFlags::SELECTED, copied],
            "source face, then new face"
        );
    }

    #[test]
    fn test_face_split_quad_diagonal() {
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);
        let fv = mesh.face_vert_keys(face);
        let (new_face, new_edge) = mesh.face_split(face, fv[0], fv[2]).unwrap();
        assert_eq!(mesh.face_len(face), 3);
        assert_eq!(mesh.face_len(new_face), 3);
        let nv = mesh.edge_vertices(new_edge);
        assert!(nv == [fv[0], fv[2]] || nv == [fv[2], fv[0]]);
    }

    fn quad(mesh: &mut LoopMesh) -> FaceKey {
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        create_face_from_verts(mesh, &verts)
    }

    fn counts(mesh: &LoopMesh) -> (usize, usize, usize) {
        (mesh.vertex_count(), mesh.edge_count(), mesh.face_count())
    }

    /// §8.3 precondition: adjacent corners have no diagonal — the split refuses
    /// (`None`) and mutates nothing, rather than minting a 2-gon.
    #[test]
    fn test_face_split_refuses_adjacent_corners() {
        let mut mesh = LoopMesh::new();
        let face = quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let before = counts(&mesh);

        assert!(mesh.face_split(face, fv[0], fv[1]).is_none());
        assert!(mesh.face_split(face, fv[1], fv[0]).is_none());

        assert_eq!(counts(&mesh), before);
        assert_eq!(mesh.face_len(face), 4);
        assert_eq!(mesh.face_vert_keys(face), fv);
        mesh.validate_topology();
    }

    /// The wrap-around adjacency (last corner + first corner) is the same
    /// perimeter edge and refuses just the same.
    #[test]
    fn test_face_split_refuses_wraparound_adjacent_corners() {
        let mut mesh = LoopMesh::new();
        let face = quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let before = counts(&mesh);

        assert!(mesh.face_split(face, fv[3], fv[0]).is_none());
        assert!(mesh.face_split(face, fv[0], fv[3]).is_none());

        assert_eq!(counts(&mesh), before);
        assert_eq!(mesh.face_vert_keys(face), fv);

        // The legal diagonal on the same, untouched face still splits.
        let (new_face, _) = mesh.face_split(face, fv[1], fv[3]).unwrap();
        assert_eq!(mesh.face_len(face), 3);
        assert_eq!(mesh.face_len(new_face), 3);
        assert_eq!(mesh.face_count(), before.2 + 1);
        assert_eq!(mesh.edge_count(), before.1 + 1);
        mesh.validate_topology();
    }

    /// The reuse variant carries the same precondition (§8.3.1 changes only
    /// which edge the split is built around).
    #[test]
    fn test_face_split_reusing_refuses_adjacent_corners() {
        let mut mesh = LoopMesh::new();
        let face = quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let before = counts(&mesh);

        assert!(mesh.face_split_reusing(face, fv[1], fv[2], true).is_none());

        assert_eq!(counts(&mesh), before);
        assert_eq!(mesh.face_vert_keys(face), fv);
        mesh.validate_topology();
    }

    /// §8.3's precondition is about the face's *loop cycle*, not about edge
    /// incidence: two opposite corners already joined by an interior/wire edge
    /// are still non-adjacent on the cycle, so the split must run — that is
    /// §8.3.1's reuse case. Rewriting the walk as a `query_edge_exists`
    /// test would kill this path.
    #[test]
    fn test_face_split_splits_nonadjacent_corners_already_joined_by_an_edge() {
        let mut mesh = LoopMesh::new();
        let face = quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        // A wire diagonal across the quad: fv[0]–fv[2] are joined by an edge but
        // are not consecutive corners of `face`.
        let wire = mesh.create_edge([fv[0], fv[2]], EdgeCreateFlags::NONE);
        let before = counts(&mesh);

        let (new_face, new_edge) = mesh.face_split_reusing(face, fv[0], fv[2], true).unwrap();

        assert_eq!(new_edge, wire, "the reuse variant adopts the existing edge");
        assert_eq!(mesh.face_len(face), 3);
        assert_eq!(mesh.face_len(new_face), 3);
        assert_eq!(mesh.edge_count(), before.1, "no duplicate edge is minted");
        assert_eq!(mesh.face_count(), before.2 + 1);
        mesh.validate_topology();
    }

    /// The same non-adjacent-but-already-joined pair through the plain (no
    /// reuse) entry point: it also splits, laying its own diagonal alongside the
    /// pre-existing edge.
    #[test]
    fn test_face_split_no_reuse_splits_corners_already_joined_by_an_edge() {
        let mut mesh = LoopMesh::new();
        let face = quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let wire = mesh.create_edge([fv[0], fv[2]], EdgeCreateFlags::NONE);
        let before = counts(&mesh);

        let (new_face, new_edge) = mesh.face_split(face, fv[0], fv[2]).unwrap();

        assert_ne!(new_edge, wire);
        assert_eq!(mesh.face_len(face), 3);
        assert_eq!(mesh.face_len(new_face), 3);
        assert_eq!(mesh.edge_count(), before.1 + 1);
        mesh.validate_topology();
    }

    /// A face around the vertices `ring` indexes, with an edge of its own on each side.
    fn revisiting_face(ring: &[usize]) -> (LoopMesh, FaceKey, [VertexKey; 4]) {
        let mut mesh = LoopMesh::new();
        let verts = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y]
            .map(|position| mesh.create_vertex(position));
        let ring: Vec<VertexKey> = ring.iter().map(|&index| verts[index]).collect();
        let face = create_face_with_own_edges(&mut mesh, &ring, 0);
        (mesh, face, verts)
    }

    /// §8.3: `m` is a neighbour of the second `a` of `(a, b, m, a, c)` and not of the
    /// first, which is the one a vertex names. The new edge is parallel to the side
    /// between `m` and the second `a`.
    #[test]
    fn test_face_split_beside_a_parallel_perimeter_edge() {
        for m_first in [true, false] {
            let (mut mesh, face, [a, b, m, c]) = revisiting_face(&[0, 1, 2, 0, 3]);
            let before = counts(&mesh);
            let side = mesh.face_edge_keys(face)[2];

            let (from, to) = if m_first { (m, a) } else { (a, m) };
            let (new_face, new_edge) = mesh.face_split(face, from, to).unwrap();

            mesh.validate_topology();
            assert_eq!(counts(&mesh), (before.0, before.1 + 1, before.2 + 1));
            assert_ne!(new_edge, side);
            assert_eq!(mesh.edge_vertices(new_edge), [from, to]);
            assert!([[a, m], [m, a]].contains(&mesh.edge_vertices(side)));
            // The first corner stays first, on the piece that holds it.
            let (with_first, other) = if m_first {
                (new_face, face)
            } else {
                (face, new_face)
            };
            assert_eq!(mesh.face_vert_keys(with_first), [a, b, m]);
            let mut rest = mesh.face_vert_keys(other);
            rest.sort_unstable_by_key(|vert| vert.as_usize());
            assert_eq!(rest, [a, a, m, c]);
        }
    }

    /// The first `a` of `(b, m, a, c, a)` is a neighbour of `m`. The second is not, but
    /// a vertex does not name it.
    #[test]
    fn test_face_split_is_refused_at_the_first_corner_of_a_repeated_vertex() {
        let (mut mesh, face, [a, _, m, _]) = revisiting_face(&[1, 2, 0, 3, 0]);
        let before = counts(&mesh);
        let ring = mesh.face_vert_keys(face);

        assert!(mesh.face_split(face, m, a).is_none());
        assert!(mesh.face_split(face, a, m).is_none());

        assert_eq!(counts(&mesh), before);
        assert_eq!(mesh.face_vert_keys(face), ring);
        mesh.validate_topology();
    }

    /// Every pair of corners of `(a, b, m, a, c)`: a split is refused for neighbours and
    /// for the two corners at `a`, and laid between any other two.
    #[test]
    fn test_face_split_at_corners_refuses_by_corner() {
        for from in 0..5usize {
            for to in 0..5usize {
                let (mut mesh, face, _) = revisiting_face(&[0, 1, 2, 0, 3]);
                let before = counts(&mesh);
                let corners = mesh.face_loop_keys(face);
                let ring = mesh.face_vert_keys(face);

                let split = mesh.face_split_at_corners(face, corners[from], corners[to], false);

                mesh.validate_topology();
                let neighbours = [1, 4].contains(&from.abs_diff(to));
                let Some((new_face, new_edge)) = split else {
                    assert!(neighbours || ring[from] == ring[to], "{from} to {to}");
                    assert_eq!(counts(&mesh), before);
                    assert_eq!(mesh.face_loop_keys(face), corners);
                    continue;
                };
                assert!(!neighbours && ring[from] != ring[to], "{from} to {to}");
                assert_eq!(mesh.edge_vertices(new_edge), [ring[from], ring[to]]);
                assert_eq!(mesh.loop_face(corners[from]), face);
                assert_eq!(mesh.loop_face(corners[to]), new_face);
                let kept = (to + 5 - from) % 5 + 1;
                assert_eq!(mesh.face_len(face), kept, "{from} to {to}");
                assert_eq!(mesh.face_len(new_face), 7 - kept, "{from} to {to}");
            }
        }
    }

    /// Gives every corner its own value in a corner layer, splits `face` between its
    /// corners at positions `from` and `to`, and checks §8.3's corner data: each new
    /// corner copies the corner the split was given at the same vertex, and every corner
    /// that was there keeps its value. Returns the splitting edge.
    fn split_with_corner_ids(
        mesh: &mut LoopMesh,
        face: FaceKey,
        [from, to]: [usize; 2],
        reuse_existing_edge: bool,
    ) -> EdgeKey {
        let layer = mesh
            .register_loop_attribute(ElementAttributeDesc::numeric("corner_id", AttrType::I32))
            .unwrap();
        let id = |corner: LoopKey| corner.as_usize() as i32 + 1;
        let old_corners: Vec<LoopKey> = mesh
            .face_keys()
            .into_iter()
            .flat_map(|face| mesh.face_loop_keys(face))
            .collect();
        for &corner in &old_corners {
            mesh.loop_attribs_mut()
                .set_i32(layer, corner.as_usize(), id(corner));
        }
        let corners = mesh.face_loop_keys(face);
        let (corner1, corner2) = (corners[from], corners[to]);

        let (new_face, new_edge) = mesh
            .face_split_at_corners(face, corner1, corner2, reuse_existing_edge)
            .unwrap();

        mesh.validate_topology();
        let what = format!("{from} to {to}");
        let value = |corner: LoopKey| mesh.loop_attribs().get_i32(layer, corner.as_usize());
        for &corner in &old_corners {
            assert_eq!(
                value(corner),
                Some(id(corner)),
                "{what}: old corner {corner:?}"
            );
        }
        for (piece, source) in [(face, corner2), (new_face, corner1)] {
            let new_corners: Vec<LoopKey> = mesh
                .face_loop_keys(piece)
                .into_iter()
                .filter(|corner| !old_corners.contains(corner))
                .collect();
            let &[new_corner] = &new_corners[..] else {
                panic!("{what}: one new corner a piece, got {new_corners:?}");
            };
            assert_eq!(mesh.loop_edge(new_corner), new_edge, "{what}");
            assert_eq!(mesh.loop_vertex(new_corner), mesh.loop_vertex(source));
            assert_eq!(value(new_corner), Some(id(source)), "{what}: {piece:?}");
        }
        new_edge
    }

    #[test]
    fn test_face_split_copies_corner_layers_beside_another_face_on_the_adopted_edge() {
        for ends in [[0, 2], [2, 0]] {
            let mut mesh = LoopMesh::new();
            let face = quad(&mut mesh);
            let fv = mesh.face_vert_keys(face);
            let apex = mesh.create_vertex(Vec3::Z);
            mesh.face_create_verts(&[fv[0], fv[2], apex], FaceCreateFlags::NONE);
            let shared = mesh.query_edge_exists(fv[0], fv[2]).unwrap();

            let adopted = split_with_corner_ids(&mut mesh, face, ends, true);

            assert_eq!(adopted, shared);
            assert_eq!(mesh.edge_loop_keys(shared).len(), 3);
        }
    }

    /// `(a, b, m, a, c)` split from `m` to the first `a` along its own side from `m` to
    /// the second.
    #[test]
    fn test_face_split_copies_corner_layers_when_it_adopts_a_side_of_the_face() {
        for ends in [[2, 0], [0, 2]] {
            let (mut mesh, face, _) = revisiting_face(&[0, 1, 2, 0, 3]);
            let side = mesh.face_edge_keys(face)[2];

            let adopted = split_with_corner_ids(&mut mesh, face, ends, true);

            assert_eq!(adopted, side);
            assert_eq!(mesh.edge_loop_keys(side).len(), 3);
        }
    }

    /// `(a, b, m, a, c)`: the first `a` can be joined to `m`, and the second to `b`.
    #[test]
    fn test_face_split_copies_corner_layers_from_the_chosen_visit() {
        for ends in [[0, 2], [2, 0], [3, 1], [1, 3]] {
            let (mut mesh, face, _) = revisiting_face(&[0, 1, 2, 0, 3]);
            split_with_corner_ids(&mut mesh, face, ends, false);
        }
    }

    #[test]
    fn test_face_split_at_corners_refuses_a_corner_of_another_face() {
        let mut mesh = LoopMesh::new();
        let face = quad(&mut mesh);
        let corners = mesh.face_loop_keys(face);
        let (new_face, _) = mesh
            .face_split_at_corners(face, corners[0], corners[2], false)
            .unwrap();
        let before = counts(&mesh);

        for [from, to] in [[1, 3], [3, 1]] {
            for named in [face, new_face] {
                let split = mesh.face_split_at_corners(named, corners[from], corners[to], false);
                assert!(split.is_none());
            }
        }
        assert_eq!(counts(&mesh), before);
    }

    /// `face_split_n` is built on `face_split`, so it inherits the §8.3 refusal
    /// (its doc promises this) — and inherits "mutates nothing" with it.
    #[test]
    fn test_face_split_n_inherits_adjacent_corner_refusal() {
        let mut mesh = LoopMesh::new();
        let face = quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let before = counts(&mesh);

        let cuts = [Vec3::new(1.0, 0.0, 0.0)];
        assert!(mesh.face_split_n(face, fv[0], fv[1], &cuts).is_none());
        assert!(mesh.face_split_n(face, fv[3], fv[0], &[]).is_none());

        assert_eq!(counts(&mesh), before);
        assert_eq!(mesh.face_vert_keys(face), fv);
        mesh.validate_topology();
    }

    #[test]
    fn test_face_split_rejects_same_vertex() {
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);
        let v = mesh.face_vert_keys(face)[0];
        assert!(mesh.face_split(face, v, v).is_none());
    }
}
