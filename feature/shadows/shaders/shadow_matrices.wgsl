//!use helio_prelude
//!use light_list
//!use shadow_atlas
/// GPU shadow matrix computation
///
/// Computes shadow light-space matrices entirely on GPU to eliminate CPU overhead.
/// One thread per light; each light can output 1-6 matrices depending on type:
///   - Point lights: 6 cube-face matrices (±X, ±Y, ±Z)
///   - Directional lights: 4 CSM cascade matrices
///   - Spot lights: 1 perspective matrix
///
/// Integrates with GPU indirect dispatch system - runs before shadow pass.

// ── Constants matching shadow_math.rs ─────────────────────────────────────────

const FACES_PER_LIGHT: u32 = 6u;
const CSM_SPLITS: vec4f = vec4f(16.0, 80.0, 300.0, 1400.0);
const SCENE_DEPTH: f32 = 4000.0;
/// The step a cascade's eye moves in along the light's direction: far coarser
/// than its lattice across it, since it decides only the depth a texel stores
/// (the range reaches SCENE_DEPTH to either side), not which texels the
/// cascade holds or how fine they are.
const CASCADE_ALONG_STEP: f32 = SCENE_DEPTH / 8.0;

// ── Input/Output structs ──────────────────────────────────────────────────────


// The light list's rows (`GpuLight`, `LIGHT_*`) in, the shadow atlas's
// per-face rows (`LightMatrix`, `helio_light_api::GpuShadowMatrix`) out.


struct ShadowMatrixParams {
    light_count: u32,
    shadow_atlas_size: u32,
    _pad0: u32,
    _pad1: u32,
}

// ── Bindings ──────────────────────────────────────────────────────────────────

@group(0) @binding(0) var<storage, read>       lights:         array<GpuLight>;
@group(0) @binding(1) var<storage, read_write> shadow_matrices: array<LightMatrix>;
@group(0) @binding(2) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(3) var<uniform>             params:         ShadowMatrixParams;
// A word a caster slot, a bit a face whose matrix changed (`LightDirtyFlags`).
@group(0) @binding(4) var<storage, read_write> shadow_dirty:   array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> shadow_hashes:  array<u32>;  // FNV hash of every face's matrix

// ── Matrix math helpers ───────────────────────────────────────────────────────

const PI: f32 = 3.14159265359;
const FRAC_PI_2: f32 = 1.57079632679;

/// Build perspective projection matrix (RH, depth [0,1])
fn mat4_perspective_rh(fovy: f32, aspect: f32, near: f32, far: f32) -> mat4x4f {
    let f = 1.0 / tan(fovy * 0.5);
    let nf = 1.0 / (near - far);
    return mat4x4f(
        vec4f(f / aspect, 0.0, 0.0, 0.0),
        vec4f(0.0, f, 0.0, 0.0),
        vec4f(0.0, 0.0, far * nf, -1.0),
        vec4f(0.0, 0.0, near * far * nf, 0.0),
    );
}

/// Build orthographic projection matrix (RH, depth [0,1])
fn mat4_orthographic_rh(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> mat4x4f {
    let rml = 1.0 / (right - left);
    let tmb = 1.0 / (top - bottom);
    let fmn = 1.0 / (far - near);
    return mat4x4f(
        vec4f(2.0 * rml, 0.0, 0.0, 0.0),
        vec4f(0.0, 2.0 * tmb, 0.0, 0.0),
        // RH view space looks down -z: depth = (-z - near) / (far - near), so
        // the z scale is 1 / (near - far). A positive scale put every point
        // at depth ~ -0.5, outside [0,1], and no directional shadow rendered.
        vec4f(0.0, 0.0, -fmn, 0.0),
        vec4f(-(right + left) * rml, -(top + bottom) * tmb, -near * fmn, 1.0),
    );
}

/// Build look-at view matrix (RH)
fn mat4_look_at_rh(eye: vec3f, center: vec3f, up: vec3f) -> mat4x4f {
    let f = normalize(center - eye);
    let s = normalize(cross(f, up));
    let u = cross(s, f);
    return mat4x4f(
        vec4f(s.x, u.x, -f.x, 0.0),
        vec4f(s.y, u.y, -f.y, 0.0),
        vec4f(s.z, u.z, -f.z, 0.0),
        vec4f(-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0),
    );
}

// ── Point light matrices (6 cube faces) ───────────────────────────────────────

fn compute_point_light_matrices(light_idx: u32, position: vec3f, range: f32) {
    let base = lights[light_idx].shadow_index;
    // Extend far plane to ensure full spherical coverage
    // With 90° FOV, worst case is corners at sqrt(3) * range from light center
    let far_plane = max(range, 0.1) * 2.5;  // 2.5x provides full coverage with margin
    let proj = mat4_perspective_rh(FRAC_PI_2, 1.0, 0.05, far_plane);

    let views = array<mat4x4f, 6>(
        mat4_look_at_rh(position, position + vec3f(1.0, 0.0, 0.0),  vec3f(0.0, -1.0, 0.0)),  // +X
        mat4_look_at_rh(position, position + vec3f(-1.0, 0.0, 0.0), vec3f(0.0, -1.0, 0.0)),  // -X
        mat4_look_at_rh(position, position + vec3f(0.0, 1.0, 0.0),  vec3f(0.0, 0.0, 1.0)),   // +Y
        mat4_look_at_rh(position, position + vec3f(0.0, -1.0, 0.0), vec3f(0.0, 0.0, -1.0)),  // -Y
        mat4_look_at_rh(position, position + vec3f(0.0, 0.0, 1.0),  vec3f(0.0, -1.0, 0.0)),  // +Z
        mat4_look_at_rh(position, position + vec3f(0.0, 0.0, -1.0), vec3f(0.0, -1.0, 0.0)),  // -Z
    );

    for (var i = 0u; i < 6u; i++) {
        shadow_matrices[base + i].mat = proj * views[i];
    }
}

// ── Spot light matrix (single perspective) ────────────────────────────────────

fn compute_spot_matrix(light_idx: u32, position: vec3f, direction: vec3f, range: f32, cos_outer: f32) {
    let base = lights[light_idx].shadow_index;
    let dir = normalize(direction);

    // Outer angle from cos(outer) → fov = 2 * acos(cos_outer), clamped to [45°, 179°]
    let outer_angle = acos(cos_outer);
    let fov = clamp(outer_angle * 2.0, PI * 0.25, PI - 0.01);

    let up = select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), abs(dot(dir, vec3f(0.0, 1.0, 0.0))) < 0.99);
    let view = mat4_look_at_rh(position, position + dir, up);
    let proj = mat4_perspective_rh(fov, 1.0, 0.05, max(range, 0.1));

    shadow_matrices[base].mat = proj * view;
}

// ── Directional light cascades (CSM with sphere-fit + texel snap) ─────────────

/// Cells across a cascade's width that its centre moves on (see
/// `compute_directional_cascades`).
const CASCADE_LATTICE_CELLS: f32 = 16.0;
/// What the radius grows by so that a centre snapped to the nearest lattice
/// point (off by at most half a cell along each axis, `sqrt(2) / 2` of a
/// cell, a cell being `2R / CASCADE_LATTICE_CELLS` for the grown radius R)
/// still leaves the slice covered: `1 / (1 - sqrt(2) / CASCADE_LATTICE_CELLS)`.
const CASCADE_LATTICE_PAD: f32 = 1.097;

/// `radius` rounded up to the lattice of eight steps an octave (`2^(k/8)`).
fn stable_radius(radius: f32) -> f32 {
    let r = max(radius, 1.0e-3);
    let step = exp2(floor(log2(r)) - 3.0);
    return ceil(r / step) * step;
}

fn compute_directional_cascades(light_idx: u32, direction: vec3f) {
    let base = lights[light_idx].shadow_index;
    let dir = normalize(direction);
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(dot(dir, vec3f(0.0, 1.0, 0.0))) > 0.99);

    // Unproject 8 NDC corners to world space: near plane first (reversed
    // depth 1), then the far end (depth 0, infinitely far).
    let ndc = array<vec4f, 8>(
        vec4f(-1.0, -1.0, 1.0, 1.0), vec4f(1.0, -1.0, 1.0, 1.0),
        vec4f(-1.0,  1.0, 1.0, 1.0), vec4f(1.0,  1.0, 1.0, 1.0),
        vec4f(-1.0, -1.0, 0.0, 1.0), vec4f(1.0, -1.0, 0.0, 1.0),
        vec4f(-1.0,  1.0, 0.0, 1.0), vec4f(1.0,  1.0, 0.0, 1.0),
    );

    // Near corners are finite. Far corners are only needed out to the last
    // split: walk each corner ray (the homogeneous far point minus the eye,
    // exact for any w) to that distance. The camera projection has no far
    // plane, so its far corners are points at infinity (w == 0) and dividing
    // by w would give inf/NaN. A finite far plane inside the last split, from
    // a caller's own projection, is still honoured.
    let eye = cameras[0].position_near.xyz;
    // The view's TAA jitter translates its projection by `jitter_frame.xy` in
    // NDC, and `view_proj_inv` undoes the jittered projection. The cascades fit
    // the unjittered frustum: a different sub-pixel offset every frame would
    // move the fitted sphere, and with it every cascade's matrix, so a camera
    // that stands still would redraw its cascades every frame.
    let jitter = cameras[0].jitter_frame.xy;
    var world: array<vec3f, 8>;
    for (var i = 0u; i < 8u; i++) {
        let v = cameras[0].view_proj_inv * vec4f(ndc[i].xy + jitter, ndc[i].zw);
        if i < 4u {
            world[i] = v.xyz / v.w;
        } else {
            let far_point = v.xyz / v.w;
            let capped = eye + normalize(v.xyz - v.w * eye) * CSM_SPLITS.w;
            let finite_far = v.w > 0.0 && length(far_point - eye) < CSM_SPLITS.w;
            world[i] = select(capped, far_point, finite_far);
        }
    }

    // Compute camera distances for near/far planes
    var near_dist = 0.0;
    var far_dist = 0.0;
    for (var i = 0u; i < 4u; i++) {
        near_dist += length(world[i] - cameras[0].position_near.xyz);
        far_dist  += length(world[i + 4u] - cameras[0].position_near.xyz);
    }
    near_dist /= 4.0;
    far_dist  /= 4.0;
    let depth = max(far_dist - near_dist, 1.0);

    let prev_d = array<f32, 4>(0.0, CSM_SPLITS.x, CSM_SPLITS.y, CSM_SPLITS.z);

    // Compute 4 cascade matrices
    for (var cascade_idx = 0u; cascade_idx < 4u; cascade_idx++) {
        let t0 = clamp((prev_d[cascade_idx] - near_dist) / depth, 0.0, 1.0);
        let t1 = clamp((CSM_SPLITS[cascade_idx] - near_dist) / depth, 0.0, 1.0);

        // 8 world-space corners of this frustum slice
        var cc: array<vec3f, 8>;
        for (var j = 0u; j < 4u; j++) {
            cc[j * 2u]       = mix(world[j], world[j + 4u], t0);
            cc[j * 2u + 1u]  = mix(world[j], world[j + 4u], t1);
        }

        // Sphere fit: centroid + radius
        var centroid = vec3f(0.0);
        for (var i = 0u; i < 8u; i++) {
            centroid += cc[i];
        }
        centroid /= 8.0;

        var radius = 0.0;
        for (var i = 0u; i < 8u; i++) {
            radius = max(radius, length(cc[i] - centroid));
        }

        // The cascade covers a radius from a lattice of eight steps an octave,
        // so the fit (and the texel size the centroid snaps to below) only
        // changes when the frustum slice has grown or shrunk by a step, not
        // with every sub-texel wobble of the camera: with the camera still the
        // matrix is the same bits frame after frame, and the cached cascade is
        // reused. Costs at most one step (12.5 percent) of resolution.
        //
        // The centre moves on a lattice of CASCADE_LATTICE_CELLS cells across
        // the cascade's width (a whole number of texels each, so the texels
        // stay aligned and nothing shimmers): a fitted sphere follows the
        // frustum slice, so its centre sweeps with every turn of the view as
        // well as every step, and snapped texel by texel the cascade was
        // redrawn nearly every frame a camera moved. On the lattice it is
        // redrawn when the centre crosses a cell, and the radius carries the
        // half cell diagonal a snapped centre can be off by, so the slice
        // stays covered.
        let radius_snap = stable_radius(radius * CASCADE_LATTICE_PAD);
        let resolution = f32(max(shadow_matrices[base + cascade_idx].policy.z, 128u));
        let texel_size = (2.0 * radius_snap) / resolution;
        let snap = texel_size * max(floor(resolution / CASCADE_LATTICE_CELLS), 1.0);

        // The light's axes come from its direction alone, never from the
        // centroid: a basis built from the camera's position through
        // `look_at` differs in the last bits from one frame to the next, and
        // so would every matrix built on it (the change detection below hashes
        // their bits). The lattice is fixed in the frame's space (the origin
        // is the frame's), not centred on the cascade, where a snap would
        // round a value that is zero by construction.
        let right_ws = normalize(cross(dir, up));
        let up_ws = cross(right_ws, dir);
        let snapped_x = round(dot(right_ws, centroid) / snap) * snap;
        let snapped_y = round(dot(up_ws, centroid) / snap) * snap;
        // Along the light's direction the eye is snapped too: it sets the depth
        // every texel stores, so an eye that followed the camera exactly would
        // change the whole cascade's contents (and matrix) with any movement.
        let snapped_along = round(dot(dir, centroid) / CASCADE_ALONG_STEP) * CASCADE_ALONG_STEP;
        let stable_centroid = right_ws * snapped_x + up_ws * snapped_y + dir * snapped_along;

        let light_view = mat4_look_at_rh(stable_centroid - dir * SCENE_DEPTH, stable_centroid, up);
        let proj = mat4_orthographic_rh(-radius_snap, radius_snap, -radius_snap, radius_snap, 0.1, SCENE_DEPTH * 2.0);

        shadow_matrices[base + cascade_idx].mat = proj * light_view;
    }

    // Fill slots 4-5 with identity (point light faces 4-5 unused for directional)
    for (var i = 4u; i < 6u; i++) {
        shadow_matrices[base + i].mat = mat4x4f(
            vec4f(1.0, 0.0, 0.0, 0.0),
            vec4f(0.0, 1.0, 0.0, 0.0),
            vec4f(0.0, 0.0, 1.0, 0.0),
            vec4f(0.0, 0.0, 0.0, 1.0),
        );
    }
}

// ── FNV-1a hash for matrix change detection ───────────────────────────────────

fn fnv_hash_mat(m: mat4x4f) -> u32 {
    var hash: u32 = 2166136261u;
    for (var col = 0u; col < 4u; col++) {
        for (var row = 0u; row < 4u; row++) {
            let bits = bitcast<u32>(m[col][row]);
            hash ^= (bits & 0xFFu);
            hash = hash * 16777619u;
            hash ^= ((bits >> 8u) & 0xFFu);
            hash = hash * 16777619u;
            hash ^= ((bits >> 16u) & 0xFFu);
            hash = hash * 16777619u;
            hash ^= ((bits >> 24u) & 0xFFu);
            hash = hash * 16777619u;
        }
    }
    return hash;
}

// ── Main compute entry point ──────────────────────────────────────────────────

@compute @workgroup_size(64)
fn compute_shadow_matrices(@builtin(global_invocation_id) gid: vec3u) {
    let light_idx = gid.x;
    if light_idx >= params.light_count { return; }

    let light = lights[light_idx];

    // SceneDB is entity-indexed. An unused row is all zeros, including
    // shadow_index=0 and light_type=directional: without a liveness check
    // every empty row computes invalid cascades and races on shadow slot 0.
    if light.color_intensity.w <= 0.0 || light.shadow_index == 0xFFFFFFFFu { return; }

    // Compute matrices based on light type
    if light.light_type == LIGHT_POINT {
        compute_point_light_matrices(light_idx, light.position_range.xyz, light.position_range.w);
    } else if light.light_type == LIGHT_DIRECTIONAL {
        compute_directional_cascades(light_idx, light.direction_outer.xyz);
    } else if light.light_type == LIGHT_SPOT {
        compute_spot_matrix(light_idx, light.position_range.xyz, light.direction_outer.xyz, light.position_range.w, light.direction_outer.w);
    }

    // Hash each face's matrix to detect changes: a cached face is redrawn only
    // when its own matrix moves. One cascade crossing its lattice must not
    // redraw the others, whose cached depth still matches their matrices.
    let base_idx = light.shadow_index;
    var changed = 0u;
    for (var i = 0u; i < FACES_PER_LIGHT; i++) {
        let hash = fnv_hash_mat(shadow_matrices[base_idx + i].mat);
        if hash != shadow_hashes[base_idx + i] {
            shadow_hashes[base_idx + i] = hash;
            changed |= 1u << i;
        }
    }
    if changed != 0u {
        atomicOr(&shadow_dirty[base_idx / FACES_PER_LIGHT], changed);
    }
}
