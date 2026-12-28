/// Retires the faces `ShadowAtlasPass` serviced this frame, after all caster
/// drawers have rendered into `Phase::ShadowCasters`: publishes each face's
/// matrix and clears its dirty state in one dispatch.
///
/// `LightMatrix` is six `vec4<u32>`s (96 bytes); its matrix the first four.
const MATRIX_VECS: u32 = 4u;
const FACE_VECS: u32 = 6u;

/// `jobs[0]` is the face count, `jobs[1]` the faces a region of `face_geom_count`
/// holds (three regions: movable, static, transmissive), and `jobs[2 + i]` packs:
/// - bits 0..15: face index
/// - bits 16..23: mode (0 = InPlace, 1 = Held, 2 = Swapped)
/// - bit 24: `SYNC_SPLITS` (directional caster's cascade 0: copy slot 4's
///   `mat[0]` holding the four live cascade splits into `published`, and
///   clear slot 4's dirty bits, which matter only for the splits).
///
/// A held face whose light the GPU has just moved keeps its old matrix (which
/// matches its cached static depth) and stays dirty.
@group(0) @binding(0) var<storage, read> jobs: array<u32>;
@group(0) @binding(1) var<storage, read> desired: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> published: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> face_dirty: array<u32>;
@group(0) @binding(4) var<storage, read_write> face_pages: array<u32>;
@group(0) @binding(5) var<storage, read_write> face_geom_count: array<u32>;
@group(0) @binding(6) var<storage, read> frozen: array<vec4<u32>>;

const FACE_MASK: u32 = 0xffffu;
const MODE_SHIFT: u32 = 16u;
const MODE_MASK: u32 = 0xffu;
const SYNC_SPLITS: u32 = 0x01000000u;
const HELD: u32 = 1u;
const SWAPPED: u32 = 2u;
const ALL_LAYERS: u32 = 3u;
const ALL_PAGES: u32 = 0xffffffffu;

@compute @workgroup_size(64)
fn retire(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= jobs[0] { return; }
    let packed = jobs[2u + gid.x];
    let face = packed & FACE_MASK;
    let mode = (packed >> MODE_SHIFT) & MODE_MASK;
    let sync_splits = (packed & SYNC_SPLITS) != 0u;
    let max_faces = jobs[1];
    var moved = false;
    for (var i = 0u; i < MATRIX_VECS; i++) {
        let at = face * FACE_VECS + i;
        if mode == HELD {
            moved = moved || any(desired[at] != published[at]);
        } else if mode == SWAPPED {
            moved = moved || any(desired[at] != frozen[at]);
            published[at] = frozen[at];
        } else {
            published[at] = desired[at];
        }
    }
    // Splits go with the matrix they were computed with: a held cascade takes
    // them only while its matrix is the current one. They can change alone, when
    // farther geometry comes into view and the cascade stays where it is, so a
    // swapped-in cascade takes the frozen ones only while its matrix is behind.
    if sync_splits && (mode != HELD || !moved) {
        let splits_at = (face + 4u) * FACE_VECS;
        if mode == SWAPPED && moved {
            published[splits_at] = frozen[splits_at];
        } else {
            published[splits_at] = desired[splits_at];
        }
        if all(published[splits_at] == desired[splits_at]) {
            face_dirty[face + 4u] = 0u;
        }
    }
    if moved {
        if mode == SWAPPED {
            face_dirty[face] = ALL_LAYERS;
            face_pages[face * 2u] = ALL_PAGES;
            face_pages[face * 2u + 1u] = ALL_PAGES;
        }
        return;
    }
    face_dirty[face] = 0u;
    face_pages[face * 2u] = 0u;
    face_pages[face * 2u + 1u] = 0u;
    face_geom_count[face] = 0u;
    face_geom_count[max_faces + face] = 0u;
    face_geom_count[2u * max_faces + face] = 0u;
}
