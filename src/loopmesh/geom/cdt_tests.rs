use super::cdt::{constrained_delaunay, CdtError};
use glam::DVec2;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

const AREA_TOLERANCE: f64 = 1e-9;

fn places<const COUNT: usize>(coordinates: [[f64; 2]; COUNT]) -> Vec<DVec2> {
    coordinates.map(DVec2::from).to_vec()
}

fn loop_sides(corners: &[u32]) -> Vec<[u32; 2]> {
    let next_corners = corners.iter().cycle().skip(1);
    corners
        .iter()
        .zip(next_corners)
        .map(|(&from, &to)| [from, to])
        .collect()
}

fn both_ways(edges: &[[u32; 2]]) -> Vec<[u32; 2]> {
    edges
        .iter()
        .flat_map(|&[from, to]| [[from, to], [to, from]])
        .collect()
}

fn undirected([from, to]: [u32; 2]) -> [u32; 2] {
    [from.min(to), from.max(to)]
}

fn directed_edges(triangles: &[[u32; 3]]) -> Vec<[u32; 2]> {
    triangles
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
        .collect()
}

fn undirected_edges(triangles: &[[u32; 3]]) -> HashSet<[u32; 2]> {
    directed_edges(triangles)
        .into_iter()
        .map(undirected)
        .collect()
}

fn signed_area(points: &[DVec2], triangle: [u32; 3]) -> f64 {
    let [a, b, c] = triangle.map(|corner| points[corner as usize]);
    (b - a).perp_dot(c - a) / 2.0
}

fn total_area(points: &[DVec2], triangles: &[[u32; 3]]) -> f64 {
    triangles
        .iter()
        .map(|&triangle| signed_area(points, triangle).abs())
        .sum()
}

fn covers(points: &[DVec2], triangle: [u32; 3], probe: DVec2) -> bool {
    let corners = triangle.map(|corner| points[corner as usize]);
    let turns = [0, 1, 2].map(|start| {
        let (from, to) = (corners[start], corners[(start + 1) % 3]);
        (to - from).perp_dot(probe - from)
    });
    turns.iter().all(|&turn| turn >= 0.0) || turns.iter().all(|&turn| turn <= 0.0)
}

/// The points of `cells` by `cells` unit squares, in rows from the lowest.
fn grid_points(cells: u32, place: impl Fn(DVec2) -> DVec2) -> Vec<DVec2> {
    (0..=cells)
        .flat_map(|row| (0..=cells).map(move |column| [column, row]))
        .map(|[column, row]| place(DVec2::new(f64::from(column), f64::from(row))))
        .collect()
}

fn grid_index(cells: u32, column: u32, row: u32) -> u32 {
    row * (cells + 1) + column
}

fn grid_border(cells: u32) -> Vec<[u32; 2]> {
    let bottom = (0..cells).map(|step| grid_index(cells, step, 0));
    let right = (0..cells).map(|step| grid_index(cells, cells, step));
    let top = (0..cells).map(|step| grid_index(cells, cells - step, cells));
    let left = (0..cells).map(|step| grid_index(cells, 0, cells - step));
    let corners: Vec<u32> = bottom.chain(right).chain(top).chain(left).collect();
    loop_sides(&corners)
}

/// Check that an edge given both ways inside a 6 by 6 square of points leaves it covered.
#[track_caller]
fn assert_kept_inside(kept: &[[u32; 2]]) {
    let points = grid_points(6, |at| at);
    let sides = [grid_border(6), both_ways(kept)].concat();
    let triangles = constrained_delaunay(&points, &sides, &[]).expect("the grid is covered");

    let area = total_area(&points, &triangles);
    assert!((area - 36.0).abs() < AREA_TOLERANCE, "area {area} != 36");
    assert_eq!(triangles.len(), 72);
    let used: HashSet<u32> = triangles.iter().flatten().copied().collect();
    assert_eq!(used.len(), 49, "every point is used");
    let edges = undirected_edges(&triangles);
    for &edge in kept {
        assert!(edges.contains(&undirected(edge)), "{edge:?} is missing");
    }
}

#[test]
fn an_edge_between_inner_points_does_not_end_the_region() {
    assert_kept_inside(&[[grid_index(6, 2, 2), grid_index(6, 4, 3)]]);
}

#[test]
fn a_seam_that_ends_inside_does_not_end_the_region() {
    let seam = [0, 1, 2].map(|row| [grid_index(6, 2, row), grid_index(6, 2, row + 1)]);
    assert_kept_inside(&seam);
}

#[test]
fn a_seam_across_does_not_end_the_region() {
    let seam = [0, 1, 2, 3, 4, 5].map(|row| [grid_index(6, 2, row), grid_index(6, 2, row + 1)]);
    assert_kept_inside(&seam);
}

/// Check that a grid of squares gives back the diagonals it favours, whichever way they run.
#[track_caller]
fn assert_diagonals_stand(cells: u32, place: impl Fn(DVec2) -> DVec2) {
    let points = grid_points(cells, place);
    let border = grid_border(cells);
    let missing = [false, true].map(|falling| {
        let squares = (0..cells).flat_map(|row| (0..cells).map(move |column| [column, row]));
        let diagonals: HashSet<[u32; 2]> = squares
            .map(|[column, row]| {
                let corner = |right, up| grid_index(cells, column + right, row + up);
                if falling {
                    [corner(1, 0), corner(0, 1)]
                } else {
                    [corner(0, 0), corner(1, 1)]
                }
            })
            .collect();
        let mut favoured: Vec<[u32; 2]> = diagonals.iter().copied().collect();
        // One that names no point, taken before all or all but one of the diagonals.
        favoured.push([0, points.len() as u32]);
        let triangles = constrained_delaunay(&points, &border, &favoured).expect("a grid");
        assert_eq!(triangles.len(), 2 * (cells * cells) as usize);
        diagonals.difference(&undirected_edges(&triangles)).count()
    });
    assert_eq!(missing, [0, 0], "diagonals turned: rising, falling");
}

#[test]
fn favoured_diagonals_of_a_level_grid_stand() {
    assert_diagonals_stand(4, |at| at);
}

#[test]
fn favoured_diagonals_of_a_turned_and_rounded_grid_stand() {
    let turn = DVec2::from_angle(37f64.to_radians());
    assert_diagonals_stand(32, |at| turn.rotate(at).as_vec2().as_dvec2());
}

#[test]
fn a_favoured_edge_is_turned_only_where_the_other_is_better() {
    let made = [1e-5, 5.0].map(|height| {
        let points = places([[0.0, 0.0], [1.0, 0.0], [0.5, height], [0.5, -height]]);
        let sides = [[0, 3], [3, 1], [1, 2], [2, 0]];
        constrained_delaunay(&points, &sides, &[[0, 1]])
    });
    let turned = vec![[0, 3, 2], [1, 2, 3]];
    let standing = vec![[0, 1, 2], [0, 3, 1]];
    assert_eq!(made, [Ok(turned), Ok(standing)]);
}

const SQUARE: [[f64; 2]; 4] = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];

fn refusal(points: &[DVec2], sides: &[[u32; 2]]) -> Option<CdtError> {
    constrained_delaunay(points, sides, &[]).err()
}

#[test]
fn two_points_at_one_place_are_refused() {
    let square = loop_sides(&[0, 1, 2, 3]);
    let repeated = places([
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 4.0],
        [0.0, 4.0],
        [2.0, 2.0],
        [4.0, 0.0],
    ]);
    // Coordinates this near 0 are read as 0.
    let nearly_repeated = places([
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 4.0],
        [0.0, 4.0],
        [1e-50, -1e-50],
    ]);
    let refused = [&repeated, &nearly_repeated].map(|points| refusal(points, &square));
    let shared = |points| Some(CdtError::SharedPlace { points });
    assert_eq!(refused, [shared([1, 5]), shared([0, 4])]);
}

#[test]
fn a_point_on_a_side_is_refused() {
    let points = places([
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 4.0],
        [0.0, 4.0],
        [3.0, 0.0],
        [1.0, 0.0],
    ]);
    // The first side of each square is the one the points stand on.
    let counter_clockwise = loop_sides(&[0, 1, 2, 3]);
    let clockwise = loop_sides(&[1, 0, 3, 2]);
    let refused = [counter_clockwise, clockwise].map(|sides| refusal(&points, &sides));
    let on_side = |side, point| Some(CdtError::PointOnSide { side, point });
    assert_eq!(refused, [on_side([0, 1], 5), on_side([1, 0], 4)]);

    let collinear = places([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]);
    assert_eq!(
        refusal(&collinear, &loop_sides(&[0, 1, 2])),
        on_side([2, 0], 1)
    );
}

#[test]
fn sides_that_cross_are_refused() {
    let square = loop_sides(&[0, 1, 2, 3]);
    let diagonals = [square.clone(), both_ways(&[[0, 2], [1, 3]])].concat();
    let mut points = places(SQUARE);
    let crossing_diagonals = refusal(&points, &diagonals);

    points.extend(places([[1.0, 1.0], [3.0, 3.0], [3.0, 1.0], [1.0, 3.0]]));
    let crossed_hole = [square, loop_sides(&[4, 5, 6, 7])].concat();
    let crossing_hole = refusal(&points, &crossed_hole);

    let crossing = |side| Some(CdtError::CrossingSide { side });
    assert_eq!(
        [crossing_diagonals, crossing_hole],
        [crossing([1, 3]), crossing([6, 7])]
    );
}

#[test]
fn sides_that_are_no_sides_are_refused() {
    let points = places(SQUARE);
    let refused = [[1, 2], [1, 9], [9, 1], [2, 2]].map(|extra| {
        let sides = [loop_sides(&[0, 1, 2, 3]), vec![extra]].concat();
        refusal(&points, &sides)
    });
    let bad = |side| Some(CdtError::BadSide { side });
    let repeated = Some(CdtError::RepeatedSide { side: [1, 2] });
    assert_eq!(refused, [repeated, bad([1, 9]), bad([9, 1]), bad([2, 2])]);
    assert_eq!(refusal(&[], &[[0, 1]]), bad([0, 1]));
}

#[test]
fn coordinates_that_are_no_place_are_refused() {
    let refused = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e61].map(|coordinate| {
        [[coordinate, 1.0], [1.0, coordinate]].map(|place| {
            let mut points = places(SQUARE);
            points[2] = DVec2::from(place);
            refusal(&points, &loop_sides(&[0, 1, 2, 3]))
        })
    });
    assert_eq!(refused, [[Some(CdtError::BadPoint { point: 2 }); 2]; 4]);
}

#[test]
fn sides_that_close_round_no_region_are_refused() {
    let mut points = places(SQUARE);
    points.extend(places([[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]));
    let square = loop_sides(&[0, 1, 2, 3]);
    let refused = [
        square[..3].to_vec(),
        loop_sides(&[3, 2, 1, 0]),
        [square, loop_sides(&[4, 5, 6, 7])].concat(),
        both_ways(&[[4, 6]]),
        // Two points, there and back.
        loop_sides(&[0, 1]),
    ]
    .map(|sides| refusal(&points, &sides));
    assert_eq!(refused, [Some(CdtError::NotClosed); 5]);
}

/// Check that a region is covered once: its area, no triangle at any of `outside`, and each side on
/// one triangle, that on its left.
#[track_caller]
fn assert_covered(
    points: &[DVec2],
    loops: &[&[u32]],
    kept: &[[u32; 2]],
    area: f64,
    outside: &[[f64; 2]],
) {
    let mut sides = both_ways(kept);
    sides.extend(loops.iter().flat_map(|corners| loop_sides(corners)));
    let triangles = constrained_delaunay(points, &sides, &[]).expect("a region");

    let covered = total_area(points, &triangles);
    assert!(
        (covered - area).abs() < AREA_TOLERANCE,
        "area {covered} != {area}"
    );
    for &probe in outside {
        let covering = triangles
            .iter()
            .find(|&&triangle| covers(points, triangle, DVec2::from(probe)));
        assert_eq!(covering, None, "a triangle covers {probe:?}");
    }
    let mut uses: HashMap<[u32; 2], usize> = HashMap::new();
    for edge in directed_edges(&triangles) {
        *uses.entry(edge).or_default() += 1;
    }
    for &[from, to] in &sides {
        assert_eq!(uses.get(&[from, to]), Some(&1), "side {from} to {to}");
        if !sides.contains(&[to, from]) {
            assert_eq!(uses.get(&[to, from]), None, "right of {from} to {to}");
        }
    }
}

#[test]
fn a_square_is_covered() {
    assert_covered(&places(SQUARE), &[&[0, 1, 2, 3]], &[], 16.0, &[]);
}

#[test]
fn a_kept_diagonal_is_there() {
    for diagonal in [[0, 2], [1, 3]] {
        assert_covered(&places(SQUARE), &[&[0, 1, 2, 3]], &[diagonal], 16.0, &[]);
    }
}

#[test]
fn a_hole_is_not_covered() {
    let points = places([
        [0.0, 0.0],
        [6.0, 0.0],
        [6.0, 6.0],
        [0.0, 6.0],
        [2.0, 2.0],
        [4.0, 2.0],
        [4.0, 4.0],
        [2.0, 4.0],
    ]);
    let loops: [&[u32]; 2] = [&[0, 1, 2, 3], &[7, 6, 5, 4]];
    assert_covered(&points, &loops, &[], 32.0, &[[3.0, 3.0]]);
}

#[test]
fn two_holes_are_not_covered() {
    let points = places([
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 6.0],
        [0.0, 6.0],
        [1.5, 2.0],
        [3.5, 2.0],
        [3.5, 4.0],
        [1.5, 4.0],
        [6.5, 2.0],
        [8.5, 2.0],
        [8.5, 4.0],
        [6.5, 4.0],
    ]);
    let loops: [&[u32]; 3] = [&[0, 1, 2, 3], &[7, 6, 5, 4], &[11, 10, 9, 8]];
    assert_covered(&points, &loops, &[], 52.0, &[[2.5, 3.0], [7.5, 3.0]]);
}

#[test]
fn a_notch_is_not_covered() {
    let points = places([
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 2.0],
        [2.0, 2.0],
        [2.0, 4.0],
        [0.0, 4.0],
    ]);
    let outline: [&[u32]; 1] = [&[0, 1, 2, 3, 4, 5]];
    assert_covered(&points, &outline, &[], 12.0, &[[3.0, 3.0], [2.5, 2.5]]);
}

#[test]
fn an_island_in_a_hole_is_covered() {
    let points = places([
        [0.0, 0.0],
        [6.0, 0.0],
        [6.0, 6.0],
        [0.0, 6.0],
        [1.0, 1.0],
        [5.0, 1.0],
        [5.0, 5.0],
        [1.0, 5.0],
        [2.0, 2.0],
        [4.0, 2.0],
        [4.0, 4.0],
        [2.0, 4.0],
    ]);
    let loops: [&[u32]; 3] = [&[0, 1, 2, 3], &[7, 6, 5, 4], &[8, 9, 10, 11]];
    let in_the_hole = [[1.5, 3.0], [4.5, 3.0], [3.0, 1.5], [3.0, 4.5]];
    assert_covered(&points, &loops, &[], 24.0, &in_the_hole);
}

#[test]
fn a_hole_may_meet_the_border_at_a_point() {
    let points = places([
        [0.0, 0.0],
        [2.0, 0.0],
        [4.0, 0.0],
        [4.0, 4.0],
        [0.0, 4.0],
        [3.0, 2.0],
        [1.0, 2.0],
    ]);
    let loops: [&[u32]; 2] = [&[0, 1, 2, 3, 4], &[1, 6, 5]];
    assert_covered(&points, &loops, &[], 14.0, &[[2.0, 1.0], [2.0, 1.9]]);
}

#[test]
fn a_point_outside_the_region_is_in_no_triangle() {
    let mut points = places(SQUARE);
    points.extend(places([[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]));
    points.extend(places([[2.0, 2.0], [7.0, 2.0], [0.5, 2.0]]));
    let sides = [loop_sides(&[0, 1, 2, 3]), loop_sides(&[7, 6, 5, 4])].concat();
    let triangles = constrained_delaunay(&points, &sides, &[]).expect("a region");
    let mut used: Vec<u32> = triangles.into_iter().flatten().collect();
    used.sort_unstable();
    used.dedup();
    assert_eq!(used, [0, 1, 2, 3, 4, 5, 6, 7, 10]);
}

#[test]
fn no_sides_give_no_triangles() {
    let made = [places(SQUARE), places([[1.0, 2.0]]), Vec::new()]
        .map(|points| constrained_delaunay(&points, &[], &[[0, 2]]));
    assert_eq!(made, [Ok(Vec::new()), Ok(Vec::new()), Ok(Vec::new())]);
}

#[test]
fn a_favoured_edge_that_cannot_be_is_left_out() {
    let points = places(SQUARE);
    let sides = [loop_sides(&[0, 1, 2, 3]), both_ways(&[[0, 2]])].concat();
    let halves = vec![[0, 1, 2], [0, 2, 3]];
    let made = constrained_delaunay(&points, &sides, &[[1, 3], [0, 9], [9, 0], [1, 1]]);
    assert_eq!(made, Ok(halves));
}

#[test]
fn favoured_edges_are_taken_in_order_and_through_points() {
    let points = places(SQUARE);
    let sides = loop_sides(&[0, 1, 2, 3]);
    for favoured in [[[1, 3], [0, 2]], [[0, 2], [1, 3]]] {
        let made = constrained_delaunay(&points, &sides, &favoured);
        assert_eq!(made, Ok(vec![[0, 1, 2], [0, 2, 3]]), "{favoured:?}");
    }

    let points = grid_points(2, |at| at);
    for diagonal in [[0, 8], [2, 6]] {
        let made = constrained_delaunay(&points, &grid_border(2), &[diagonal]).expect("a grid");
        let edges = undirected_edges(&made);
        for end in diagonal {
            assert!(edges.contains(&undirected([end, 4])), "{end} to the middle");
        }
    }
}

#[test]
fn triangles_are_in_order() {
    let points = grid_points(4, |at| at);
    let triangles = constrained_delaunay(&points, &grid_border(4), &[]).expect("a grid");
    let clockwise = triangles
        .iter()
        .filter(|&&triangle| signed_area(&points, triangle) <= 0.0);
    assert_eq!(clockwise.count(), 0, "clockwise triangles");
    let not_from_lowest = triangles.iter().filter(|&&[a, b, c]| a > b || a > c);
    assert_eq!(not_from_lowest.count(), 0, "triangles not from the lowest");
    assert!(triangles.is_sorted(), "{triangles:?}");
}

/// Points in no order in a square, and a triangulation of them that is far from Delaunay: each
/// point put in turn into the triangle it falls in.
fn badly_cut_square(count: usize) -> (Vec<DVec2>, Vec<[u32; 3]>) {
    const EXTENT: u64 = 1024;
    let extent = EXTENT as f64;
    let mut points = places([[0.0, 0.0], [extent, 0.0], [extent, extent], [0.0, extent]]);
    let mut triangles = vec![[0, 1, 2], [0, 2, 3]];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_coordinate = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 32) % (EXTENT - 1) + 1) as f64
    };
    while points.len() < count {
        let new = points.len() as u32;
        points.push(DVec2::new(next_coordinate(), next_coordinate()));
        let holding = triangles.iter().position(|&[a, b, c]| {
            let parts = [[a, b, new], [b, c, new], [c, a, new]];
            parts.iter().all(|&part| signed_area(&points, part) > 0.0)
        });
        // One that falls on an edge is left out.
        let Some(holding) = holding else {
            points.pop();
            continue;
        };
        let [a, b, c] = triangles.swap_remove(holding);
        triangles.extend([[a, b, new], [b, c, new], [c, a, new]]);
    }
    (points, triangles)
}

/// How many edges between two triangles have opposite angles that add to more than they may.
fn edges_left_to_turn(points: &[DVec2], triangles: &[[u32; 3]]) -> usize {
    let mut opposite_angles: HashMap<[u32; 2], Vec<f64>> = HashMap::new();
    for &[a, b, c] in triangles {
        for [from, to, apex] in [[a, b, c], [b, c, a], [c, a, b]] {
            let [from_place, to_place, apex_place] =
                [from, to, apex].map(|corner| points[corner as usize]);
            let (toward_from, toward_to) = (from_place - apex_place, to_place - apex_place);
            let angle = toward_from
                .perp_dot(toward_to)
                .atan2(toward_from.dot(toward_to));
            let angles = opposite_angles.entry(undirected([from, to])).or_default();
            angles.push(angle);
        }
    }
    opposite_angles
        .values()
        .filter(|angles| angles.len() == 2 && angles.iter().sum::<f64>() > PI + 1e-4 + 1e-9)
        .count()
}

#[test]
fn points_in_no_order_are_left_with_no_edge_to_turn() {
    let (points, cut) = badly_cut_square(200);
    let badly_placed = edges_left_to_turn(&points, &cut);
    assert!(
        badly_placed > 50,
        "staging: {badly_placed} are badly placed"
    );

    let sides = loop_sides(&[0, 1, 2, 3]);
    let favoured: Vec<[u32; 2]> = undirected_edges(&cut).into_iter().collect();
    let first = constrained_delaunay(&points, &sides, &favoured).expect("a square");
    assert_eq!(first.len(), 2 * 200 - 2 - 4);
    assert_eq!(edges_left_to_turn(&points, &first), 0);

    let second = constrained_delaunay(&points, &sides, &favoured);
    assert_eq!(second.as_ref(), Ok(&first), "a second call");
    let own_edges: Vec<[u32; 2]> = undirected_edges(&first).into_iter().collect();
    let from_its_own = constrained_delaunay(&points, &sides, &own_edges);
    assert_eq!(from_its_own, Ok(first), "favouring the first's edges");
}
