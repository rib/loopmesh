# Constrained Delaunay triangulation

`constrained_delaunay` takes places in a plane and no mesh. It answers with triangles as triples of
indices into the points it was given. A caller projects its vertices into a plane first, and makes the
faces afterwards.

The exact contract, with every error case, is the rustdoc of `loopmesh::loopmesh::constrained_delaunay`
and `CdtError`. This document says what the function is for and why it works as it does.

## Goal

Triangulate a flat region well, using the points that are there. The region may have holes, points
inside it, and edges inside it that must stay. Among the triangulations that keep those edges, the
Delaunay one avoids thin triangles best: it makes the smallest angle as large as it can be. The
answer here is that triangulation, but for a small tolerance.

Typical callers are:

- an editor that retriangulates a selected flat region and keeps its seams and sharp edges;
- a tool that cuts a flat mesh to a drawn outline, with the mesh's points inside the outline kept;
- a tool that removes points from a flat mesh and closes the holes they leave.

## Scope

In scope:

- Regions bounded by any number of loops: outlines, holes, islands in holes, and loops that share a
  point.
- Points inside the region, and edges kept inside it.
- A starting triangulation, whose edges stay where no other is clearly better.
- A named reason for refusing an input, detailed enough for a caller to repair it or point at the
  fault.

Out of scope:

- **Mesh topology and attributes.** The function reads and changes no `LoopMesh`.
- **Projection and flatness.** Whether a set of vertices is flat enough, and in which plane, is the
  caller's judgement.
- **New points.** A crossing is refused, not split at a new point, and no point is added to improve a
  thin triangle.
- **Snapping.** Places are compared exactly. A caller that treats near points as one merges them first.
- **Matching a BMesh operator's output.** No operator uses this function (*Why no BMesh operator
  serves*).

## Requirements

1. **Places only.** The input is points, sides and favoured edges, all by index. No mesh is read. No
   test holds this; the signature does.
2. **The caller's points.** No point is made or moved, and every point inside the region or on its
   border is a corner of a triangle.
3. **The region is covered once.** The triangles fill the region and nothing outside it, whether it has
   holes, a notched outline, an island in a hole or a hole that meets the border at a point.
4. **Every side stands.** Each side is an edge of the triangle on its left.
5. **A kept edge bounds nothing.** An edge kept inside the region leaves the region whole on both sides
   of it. It may join two inner points, run in from the border and end inside, or cross from border to
   border.
6. **Points outside are left alone.** A point outside the outline or in a hole is in no triangle and
   causes no refusal.
7. **No edge is left clearly worse than the other diagonal.** Apart from the sides, no edge has
   opposite angles that add to more than 180° by over the tolerance.
8. **A tie keeps the favoured edge.** Where two diagonals are equally good but for rounding below the
   tolerance, the favoured one stays.
9. **Favouring never fails.** A favoured edge that cannot be used is left out, and the others still
   count.
10. **Repeatable.** The same input gives the same list, in the same order. Favouring the edges of an
    answer gives that answer again.
11. **Faults are named.** An input that bounds no region, or is not valid, is refused with a case that
    says why. Every case but `NotClosed` also names the points or the side at fault. No input causes a
    panic.

## Current Design

The function works in three steps:

1. It checks the sides, inserts the points into a `spade` constrained Delaunay triangulation, adds each
   side as a constraint, then adds the favoured edges that fit.
2. It collects the triangles of the region, starting from the one on the left of each side.
3. It turns the edges that are clearly worse than the other diagonal.

`spade` is pure Rust and its predicates are exact, so the first step decides crossings and points on
sides without a tolerance.

### Why a side has a direction

Each side runs with the region on its left: an outline counter-clockwise, a hole clockwise. An edge
kept inside is given both ways, because the region is on both sides of it.

Step 2 can then find the region locally. It starts at the triangle left of every side and spreads
through edges that are not sides. Reaching a side from its right means the sides do not close round a
region, and so does reaching the outside of the triangulation.

Counting the constraints crossed on the way in from outside does not work once an edge is kept inside.
Crossing that edge changes the count although both sides of it are in the region, and triangles beside
it are dropped.

Directions also let a caller pass a plain list of sides. Loops need not be assembled, ordered or told
apart as outlines and holes, and a point shared by two loops needs no special case. The boundary of a
set of faces already has these directions: each face's corners run round it with the face on the left.

### Why ties have a tolerance

The corners of a square lie on one circle, so its two diagonals are equally good. An exact test decides
such a tie by the last bit of the coordinates. Once a regular grid is rotated and rounded to `f32`, the
exact test turns some of its diagonals and leaves others, and breaks up the pattern without improving
any triangle.

Step 3 therefore turns an edge only when the angles opposite it add to more than 180° by over 1e-4
radian. A gain below that is too small to see. The test reads angles and not distances from a circle, so
the size of a triangle does not change the result.

The tolerance absorbs rounding only up to a limit. A coordinate rounded to `f32` has an error in
proportion to its distance from the origin, and the error in an angle is that over the length of the
edges. On unit squares turned by 37° and rounded to `f32`, the largest error at a tie was 1.2e-5 radian
at 300 squares from the origin, 1.16e-4 at 1000 and 6.8e-4 at 3000. From about 1000 edge lengths out,
favoured diagonals can therefore turn. A caller avoids this by taking an origin near the region before
it rounds. Moving the origin afterwards does not remove the error.

`spade`'s own test has no tolerance, so its choices cannot be used for this. The favoured edges are
added to `spade` as constraints, which keeps them all through step 1, and step 3 is the only judge of
which ones turn.

Each turn lowers the surface made by raising every point to its squared distance from the origin. No
triangulation can come back, so the pass ends.

### Why no BMesh operator serves

- **`triangle_fill`** fills the inside of a net of edges (`bmesh-guides/operators/TRIANGLE_FILL.md`).
  Its input is edges, so a point with no edge is not part of the fill. An edge that ends inside is a
  loose end, which the fill trims away unless it ends on another edge or vertex (§1.2.2). Its sweep picks
  diagonals by rules that aim at no optimum (§1.1).
- **`face_triangulate`** cuts one face along its own corners
  (`bmesh-guides/BMESH_POLYGON_TRIANGULATION.md`). A face has a single boundary, so it has no holes and
  no points inside (§1). The optional refinement scores area over perimeter, which is not a Delaunay
  test (§8.2).
- **`beautify_fill`** rotates the edges of triangles that are already there
  (`bmesh-guides/operators/BEAUTIFY_FILL.md`). By default it compares area over perimeter (§4.2), and
  its other metric compares the angle between two faces (§4.1), which says nothing on a flat region.
  Neither is a Delaunay test. It rotates for any gain and has no tolerance for ties.

These operators have to give BMesh's result, so none of them can be changed to do this. For the same
reason none of them calls this function: its diagonals are valid but differ from theirs.
