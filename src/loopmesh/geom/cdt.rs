//! Constrained Delaunay triangulation of a region of the plane.
//!
//! The first triangulation comes from the `spade` crate. Its test for turning an edge is exact, so
//! rounding alone decides which diagonal of a square it keeps; the edges are turned again here, with
//! a tolerance.

use glam::DVec2;
use spade::handles::FixedVertexHandle;
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};
use std::collections::{HashMap, HashSet, VecDeque};

/// The sine of the angle by which the two angles across an edge must pass 180° together for the
/// edge to be turned. Four points on one circle are at 0 but for rounding. For places rounded to
/// `f32` that error grows with their distance from the origin, and reaches this at about 1000 edge
/// lengths.
const TURNING_TOLERANCE: f64 = 1e-4;

type Plane = ConstrainedDelaunayTriangulation<Point2<f64>>;

/// Why [`constrained_delaunay`] gives no triangulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdtError {
    /// A coordinate is not a number, or is beyond 2^201.
    BadPoint { point: u32 },
    /// Two points are at one place. The lower index is first.
    SharedPlace { points: [u32; 2] },
    /// The side names no point, or joins one to itself.
    BadSide { side: [u32; 2] },
    /// The side is given twice one way.
    RepeatedSide { side: [u32; 2] },
    /// The point stands on the side, the nearest to its start where several do.
    PointOnSide { side: [u32; 2], point: u32 },
    /// The side crosses one given before it.
    CrossingSide { side: [u32; 2] },
    /// The sides do not close round a region on their left.
    NotClosed,
}

impl std::fmt::Display for CdtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CdtError::BadPoint { point } => {
                write!(
                    f,
                    "point {point} has a coordinate that is no number or too large"
                )
            }
            CdtError::SharedPlace {
                points: [first, second],
            } => write!(f, "points {first} and {second} are at one place"),
            CdtError::BadSide { side: [from, to] } => {
                write!(f, "the side from {from} to {to} does not join two points")
            }
            CdtError::RepeatedSide { side: [from, to] } => {
                write!(f, "the side from {from} to {to} is given twice")
            }
            CdtError::PointOnSide {
                side: [from, to],
                point,
            } => write!(f, "point {point} stands on the side from {from} to {to}"),
            CdtError::CrossingSide { side: [from, to] } => {
                write!(f, "the side from {from} to {to} crosses another")
            }
            CdtError::NotClosed => write!(f, "the sides do not close round a region"),
        }
    }
}

impl std::error::Error for CdtError {}

/// The constrained Delaunay triangulation of the region `sides` bound, over `points`.
///
/// **Sides.** Each runs from one point to another with the region on its left: an outline
/// counter-clockwise, a hole clockwise. An edge to keep inside the region is given both ways. Loops
/// may come in any order, and may share a point. No sides bound no region, and the answer is empty.
///
/// **Points.** None is made or moved. Every point inside the region or on its border is a corner of
/// a triangle. One outside it, or in a hole, is in none and is no error: a caller that must use
/// every point looks for one that is missing.
///
/// **Triangles** cover the region once. Each is counter-clockwise from its lowest index, the list is
/// sorted, and every side is an edge of the triangle on its left.
///
/// **Turning.** An edge that is no side is turned while the angles across it add to more than 180°
/// by over 1e-4 radian, so of two diagonals as good as each other the favoured one stays. Rounding
/// can break such a tie where it moves the angles by more than that: for places rounded to `f32`,
/// from about 1000 edge lengths from the origin. Take an origin near the region before rounding.
///
/// **Favoured** edges are where the triangulation starts from. They are taken in sorted order, and
/// one that crosses a side or one taken before it, or names no point, is left out. Where one passes
/// through a point, its pieces are favoured.
///
/// The same input gives the same answer, and favouring the answer's own edges gives it again.
///
/// Places are compared exactly, so a point a hair off a side is not on it, and a caller with a
/// tolerance of its own applies it first. The one exception is a coordinate nearer 0 than 2^-142,
/// which is read as 0.
///
/// # Errors
///
/// A [`CdtError`] where the input bounds no region or is no input. Where it has several faults,
/// which one is named is not promised.
pub fn constrained_delaunay(
    points: &[DVec2],
    sides: &[[u32; 2]],
    favoured: &[[u32; 2]],
) -> Result<Vec<[u32; 3]>, CdtError> {
    let given_sides = check_sides(points.len(), sides)?;
    let (mut plane, vertices) = place_points(points)?;
    for &side in sides {
        add_side(&mut plane, &vertices, side)?;
    }
    let mut favoured = favoured.to_vec();
    favoured.sort_unstable();
    for [from, to] in favoured {
        if let (Some(&from), Some(&to)) = (vertices.get(from as usize), vertices.get(to as usize)) {
            plane.try_add_constraint(from, to);
        }
    }
    let triangles = triangles_left_of_sides(&plane, &vertices, sides, &given_sides)?;
    Ok(turn_edges(points, &given_sides, &triangles))
}

fn check_sides(point_count: usize, sides: &[[u32; 2]]) -> Result<HashSet<[u32; 2]>, CdtError> {
    let mut given_sides = HashSet::with_capacity(sides.len());
    for &side in sides {
        let [from, to] = side;
        if from == to || side.iter().any(|&end| end as usize >= point_count) {
            return Err(CdtError::BadSide { side });
        }
        if !given_sides.insert(side) {
            return Err(CdtError::RepeatedSide { side });
        }
    }
    Ok(given_sides)
}

/// The points alone, each vertex at the index of its point.
fn place_points(points: &[DVec2]) -> Result<(Plane, Vec<FixedVertexHandle>), CdtError> {
    let mut plane = Plane::new();
    let mut vertices = Vec::with_capacity(points.len());
    for (index, place) in points.iter().enumerate() {
        let point = index as u32;
        let place = spade::mitigate_underflow(Point2::new(place.x, place.y));
        let vertex = plane
            .insert(place)
            .map_err(|_| CdtError::BadPoint { point })?;
        // A point at another's place is given that one's vertex.
        if vertex.index() != index {
            let points = [vertex.index() as u32, point];
            return Err(CdtError::SharedPlace { points });
        }
        vertices.push(vertex);
    }
    Ok((plane, vertices))
}

fn add_side(
    plane: &mut Plane,
    vertices: &[FixedVertexHandle],
    side: [u32; 2],
) -> Result<(), CdtError> {
    let [from, to] = side.map(|end| vertices[end as usize]);
    // In order from the side's start: none where it crosses a constraint, and several where a point
    // stands on it.
    match plane.try_add_constraint(from, to).as_slice() {
        [] => Err(CdtError::CrossingSide { side }),
        [_] => Ok(()),
        [first, ..] => {
            let point = plane.directed_edge(*first).to().index() as u32;
            Err(CdtError::PointOnSide { side, point })
        }
    }
}

/// The triangles reached from those left of each side without crossing one.
fn triangles_left_of_sides(
    plane: &Plane,
    vertices: &[FixedVertexHandle],
    sides: &[[u32; 2]],
    given_sides: &HashSet<[u32; 2]>,
) -> Result<Vec<[u32; 3]>, CdtError> {
    let mut waiting = Vec::with_capacity(sides.len());
    for side in sides {
        let [from, to] = side.map(|end| vertices[end as usize]);
        let left = plane
            .get_edge_from_neighbors(from, to)
            .and_then(|edge| edge.face().as_inner());
        waiting.push(left.ok_or(CdtError::NotClosed)?);
    }
    let mut reached = HashSet::new();
    let mut triangles = Vec::new();
    while let Some(face) = waiting.pop() {
        if !reached.insert(face.fix()) {
            continue;
        }
        triangles.push(face.vertices().map(|corner| corner.index() as u32));
        for edge in face.adjacent_edges() {
            let [from, to] = edge.vertices().map(|end| end.index() as u32);
            if given_sides.contains(&[from, to]) {
                continue;
            }
            if given_sides.contains(&[to, from]) {
                return Err(CdtError::NotClosed);
            }
            let across = edge.rev().face().as_inner();
            waiting.push(across.ok_or(CdtError::NotClosed)?);
        }
    }
    Ok(triangles)
}

/// `triangles`, which cover a region once, with each edge that is none of `sides` turned until none
/// is left to turn, in order.
fn turn_edges(
    points: &[DVec2],
    sides: &HashSet<[u32; 2]>,
    triangles: &[[u32; 3]],
) -> Vec<[u32; 3]> {
    let may_turn =
        |[from, to]: [u32; 2]| !sides.contains(&[from, to]) && !sides.contains(&[to, from]);
    // The third corner of the triangle left of each directed edge.
    let mut apexes: HashMap<[u32; 2], u32> = HashMap::with_capacity(3 * triangles.len());
    for &triangle in triangles {
        apexes.extend(edges_and_apexes(triangle));
    }
    let mut edges: Vec<[u32; 2]> = apexes
        .keys()
        .copied()
        .filter(|&[from, to]| from < to && may_turn([from, to]))
        .collect();
    edges.sort_unstable();
    let mut queued: HashSet<[u32; 2]> = edges.iter().copied().collect();
    let mut waiting = VecDeque::from(edges);
    while let Some([from, to]) = waiting.pop_front() {
        queued.remove(&[from, to]);
        // An edge turned since it was queued has no triangles.
        let (Some(&left), Some(&right)) = (apexes.get(&[from, to]), apexes.get(&[to, from])) else {
            continue;
        };
        // Past the tolerance the four corners are convex, so both new triangles are
        // counter-clockwise, and the surface over the triangles, each point raised to its distance
        // from the origin squared, gets lower. So no triangulation comes back and the pass ends.
        if !is_to_turn(points, [from, to], [left, right]) {
            continue;
        }
        apexes.remove(&[from, to]);
        apexes.remove(&[to, from]);
        apexes.extend(edges_and_apexes([from, right, left]));
        apexes.extend(edges_and_apexes([right, to, left]));
        for [start, end] in [[from, right], [right, to], [to, left], [left, from]] {
            let edge = [start.min(end), start.max(end)];
            if may_turn(edge) && queued.insert(edge) {
                waiting.push_back(edge);
            }
        }
    }
    let mut turned: Vec<[u32; 3]> = apexes
        .into_iter()
        .filter(|&([from, to], apex)| from < to && from < apex)
        .map(|([from, to], apex)| [from, to, apex])
        .collect();
    turned.sort_unstable();
    turned
}

fn edges_and_apexes([a, b, c]: [u32; 3]) -> [([u32; 2], u32); 3] {
    [([a, b], c), ([b, c], a), ([c, a], b)]
}

/// Whether the angles at `left` and `right`, the third corners of the triangles left and right of
/// `edge`, add to more than 180° by over [`TURNING_TOLERANCE`].
///
/// That is read from the sine of what they add to over 180°, and past 270°, where the sine falls
/// again, from both angles being obtuse and the cosine of their sum above 0. The cosine alone is
/// above 0 under 90° too. At a tie it is −1, so no rounding brings a tie there. Reading the edge the
/// other way changes no bit.
fn is_to_turn(points: &[DVec2], [from, to]: [u32; 2], [left, right]: [u32; 2]) -> bool {
    let place = |point: u32| points[point as usize];
    let angle_at = |apex: u32, start: u32, end: u32| {
        let (to_start, to_end) = (place(start) - place(apex), place(end) - place(apex));
        let lengths = to_start.length() * to_end.length();
        (to_start.perp_dot(to_end), to_start.dot(to_end), lengths)
    };
    let (cross_left, dot_left, lengths_left) = angle_at(left, from, to);
    let (cross_right, dot_right, lengths_right) = angle_at(right, to, from);
    let sine = -(cross_left * dot_right + cross_right * dot_left) / (lengths_left * lengths_right);
    let both_obtuse = dot_left < 0.0 && dot_right < 0.0;
    sine > TURNING_TOLERANCE
        || (both_obtuse && dot_left * dot_right - cross_left * cross_right > 0.0)
}
