use glam::Vec3;

/// Floor of a direction's normalisation, stated on the **squared** length (BEVEL.md
/// §4.1, INSET.md §8.2.3). At or below it the two endpoints are the same point and
/// there is no direction between them.
pub(crate) const DIRECTION_FLOOR_SQ: f32 = 1.0e-35;

/// BEVEL.md §7.6.2's document-wide `normalise`: the unit vector, or the **zero**
/// vector at or below the shared direction floor. Never a non-finite coordinate, and
/// never a substituted axis — a caller that scales this by a distance therefore
/// leaves its base point exactly where it was, which is the derived (not stipulated)
/// answer for a degenerate input on both halves of the near-collinear ladder.
///
/// The floor is [`DIRECTION_FLOOR_SQ`], stated on the squared length, and it is
/// the same constant §4.1 states for the slide direction. Every §7.6.2 normalisation —
/// both offset-line perpendiculars in each of the three sector cases, and the ladder's
/// straight-through push — routes through here, so the floor is stated once.
///
/// The arithmetic is stated, not incidental (§7.6.2 "The arithmetic, not just the
/// floor"): the guarded quantity is the **squared** length, the test is a **strict**
/// `>` so a squared length exactly on the floor takes the zero branch, and above the
/// floor the unit vector is a **scaling** — one `sqrt`, one scalar reciprocal,
/// multiplied into all three components. Spelling it as three per-component divisions
/// is a different computation (one correctly rounded division each, against one
/// rounding for the reciprocal plus one per component), and although the two agree to
/// within an ulp per component, §7.6.2's offset lines feed a solve that amplifies that
/// ulp into a whole canonical quantum on 2.5% of shallow planar sectors.
pub(crate) fn normalise_at_direction_floor(vector: Vec3) -> Vec3 {
    let length_squared = vector.length_squared();
    if length_squared > DIRECTION_FLOOR_SQ {
        vector * (1.0 / length_squared.sqrt())
    } else {
        Vec3::ZERO
    }
}

/// BEVEL.md §8.6.3.1's `angle_between`, by which INSET.md §8.2.3 also weighs a face
/// corner: **normalise first**, then read the angle off a *chord* between the two unit
/// vectors, branching on the sign of their dot with the `dot = 0` boundary taken down
/// the **acute** arm.
///
/// The branch is not a tie-break detail — it is the whole of the degenerate answer, and
/// the degenerate answer decides a branch in two separate places. §8.6.3.1: *"a zero
/// input gives `dot(d̂, â) = 0`, which takes the **acute** arm. With one input zero the
/// difference chord is the surviving unit vector's own length, `1`: `turn = 2·asin(1/2)
/// = π/3 = 60°` — a fixed constant, independent of the other input."* Both inputs zero
/// gives a zero chord and so `0°`, which is a *different* answer; §8.6.3.1 warns against
/// generalising the `60°` past the exactly-one-zero case.
///
/// Two spellings a reader reaches for first are wrong at exactly that input, and
/// §8.6.3.1 names both: `atan2(|a × b|, a · b)` on the raw inputs returns `0°`, and
/// `acos(dot)` after normalising returns `90°`. The `atan2` one is the load-bearing
/// misreading, because `0°` falls *inside* §8.2.2.1's `2°` band — see
/// `near_parallel_directions`, whose zero-axis case §8.2.2.1 ("The other degeneracy")
/// turns on this `60°`.
///
/// Carry **one** of these. This is it; the custom-profile segment ranking of
/// §8.6.3.1(4).1 spells the same convention over its own 2-D control-net tangents.
pub(crate) fn unit_chord_angle_between(first: Vec3, second: Vec3) -> f32 {
    let first_unit = normalise_at_direction_floor(first);
    let second_unit = normalise_at_direction_floor(second);
    let chord_angle = |chord: Vec3| 2.0 * (0.5 * chord.length()).clamp(-1.0, 1.0).asin();
    if first_unit.dot(second_unit) >= 0.0 {
        chord_angle(first_unit - second_unit)
    } else {
        std::f32::consts::PI - chord_angle(first_unit + second_unit)
    }
}
