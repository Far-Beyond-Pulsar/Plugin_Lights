// Reflection capture rows' placement (`helio_scene_join::Placement`): writes
// `ReflectionCaptureRow` from a capture's source row
// (`scene_rows::REFLECTION_CAPTURE_SOURCE_ROW_BYTES`) and its owner's transform.

fn capture_write(output: u32, word: u32, value: vec4<f32>) {
    for (var i = 0u; i < 4u; i++) { rows_out[output + word + i] = bitcast<u32>(value[i]); }
}

fn placement_write_row(row: u32, slot: u32, output: u32) -> bool {
    let t = transforms[owners[row].owner_index];
    let source = source_base(row);
    let scale = abs(object_scale(t));
    let center = placed_position(t);
    let radius = bitcast<f32>(sources[source + 4u]) * max(scale.x, max(scale.y, scale.z));
    capture_write(output, 0u, vec4<f32>(center, radius));
    capture_write(output, 4u, vec4<f32>(source_size(row) * scale, bitcast<f32>(sources[source + 3u])));
    // World to the owner's axes about its centre, unscaled: the extents carry
    // the scale, so distances to the faces stay in world units.
    let to_local = transpose(object_rotation(t));
    capture_write(output, 8u, vec4<f32>(to_local[0], 0.0));
    capture_write(output, 12u, vec4<f32>(to_local[1], 0.0));
    capture_write(output, 16u, vec4<f32>(to_local[2], 0.0));
    capture_write(output, 20u, vec4<f32>(-(to_local * center), 1.0));
    rows_out[output + 24u] = sources[source + 6u];
    rows_out[output + 25u] = sources[source + 7u];
    rows_out[output + 26u] = 0u;
    rows_out[output + 27u] = sources[source + 5u];
    return true;
}
