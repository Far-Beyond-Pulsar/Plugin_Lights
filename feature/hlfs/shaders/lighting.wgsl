struct Incident { direction: vec3<f32>, radiance: vec3<f32>, }
struct Lighting { diffuse: vec3<f32>, specular: vec3<f32>, }
struct Surface {
    position: vec3<f32>, normal: vec3<f32>, view: vec3<f32>,
    albedo: vec3<f32>, f0: vec3<f32>, roughness: f32, metallic: f32,
    specular_factor: vec3<f32>,
}
// The engine's specular DFG: the very functions of `surface_bsdf.wgsl`
// (`hlfs_environment_split_sum`, `hlfs_environment_lobe`), copied because this
// module has no `SurfaceData`; a test (`environment_lobe_is_the_engine_s`) fails
// when the two texts differ.
fn hlfs_environment_split_sum(cos_o: f32, roughness: f32) -> vec2<f32> {
    let x = sqrt(clamp(cos_o, 0.02, 1.0));
    let r = clamp(roughness, 0.04, 1.0);
    let sa0 = ((((-0.50892) * r + (5.46649)) * r + (-9.33137)) * r + (5.64159)) * r + (-0.21365);
    let sa1 = ((((66.89077) * r + (-178.93107)) * r + (155.83845)) * r + (-45.67512)) * r + (0.86448);
    let sa2 = ((((-261.37431) * r + (639.21486)) * r + (-497.25691)) * r + (112.35942)) * r + (6.90594);
    let sa3 = ((((330.11537) * r + (-769.90159)) * r + (559.15552)) * r + (-106.42436)) * r + (-12.16777);
    let sa4 = ((((-131.74287) * r + (297.43864)) * r + (-205.20542)) * r + (33.50452)) * r + (5.64701);
    let sa = ((((sa4) * x + sa3) * x + sa2) * x + sa1) * x + sa0;
    let sb0 = ((((5.67392) * r + (-14.42376)) * r + (13.27998)) * r + (-5.52927)) * r + (1.06042);
    let sb1 = ((((-70.86227) * r + (160.99543)) * r + (-116.79044)) * r + (25.24926)) * r + (1.13779);
    let sb2 = ((((186.53863) * r + (-403.06924)) * r + (258.95648)) * r + (-28.75303)) * r + (-13.19058);
    let sb3 = ((((-178.92697) * r + (369.21740)) * r + (-209.20289)) * r + (-0.82079)) * r + (19.35740);
    let sb4 = ((((57.33620) * r + (-112.13485)) * r + (53.25847)) * r + (10.02422)) * r + (-8.38279);
    let sb = ((((sb4) * x + sb3) * x + sb2) * x + sb1) * x + sb0;
    return vec2<f32>(max(sa, 0.0), max(sb, 0.0));
}

fn hlfs_environment_lobe(cos_o: f32, roughness: f32, f0: vec3<f32>) -> vec3<f32> {
    let split = hlfs_environment_split_sum(cos_o, roughness);
    let single = f0 * split.x + split.y;
    let ems = max(1.0 - (split.x + split.y), 0.0);
    let f_avg = f0 + (vec3<f32>(1.0) - f0) / 21.0;
    return single + single * f_avg * ems / (vec3<f32>(1.0) - f_avg * ems);
}

fn specular_modulation(s: Surface) -> vec3<f32> {
    // The filtered specular signal's view angle and roughness factor out
    // with the material reflectance, as the deferred and ray paths apply it.
    return max(hlfs_environment_lobe(max(dot(s.normal,s.view),0.0),s.roughness,s.f0),vec3<f32>(0.01));
}
fn surface_at(pixel: vec2<u32>) -> Surface {
    let p=vec2<i32>(pixel);
    let position=world_position(vec2<f32>(pixel)+0.5,textureLoad(gbuf_depth,p,0));
    let albedo=max(textureLoad(gbuf_albedo,p,0).rgb,vec3<f32>(0.0));
    let orm=textureLoad(gbuf_orm,p,0).rgb;
    let metallic=clamp(orm.b,0.0,1.0);
    var s=Surface(position,safe_normalize(textureLoad(gbuf_normal,p,0).xyz),
        safe_normalize(cameras[0].position_near.xyz-position),albedo,
        mix(vec3<f32>(0.04),albedo,metallic),clamp(orm.g,0.02,1.0),metallic,vec3<f32>(1.0));
    s.specular_factor=specular_modulation(s);
    return s;
}
fn incident(light: CompactLight, position: vec3<f32>) -> Incident {
    if light.light_type==0u {
        return Incident(safe_normalize(-light.direction_outer.xyz),max(light.color_intensity.rgb*light.color_intensity.w,vec3<f32>(0.0)));
    }
    let delta=light.position_range.xyz-position;
    let d2=dot(delta,delta); let range=light.position_range.w;
    if range<=0.0 || d2>=range*range { return Incident(vec3<f32>(0.0),vec3<f32>(0.0)); }
    let direction=safe_normalize(delta);
    let normalized_d2=d2/(range*range);
    var attenuation=max(0.0,1.0-normalized_d2*normalized_d2)/max(d2,0.0001);
    if light.light_type==2u {
        let cosine=dot(-direction,light.direction_outer.xyz);
        // Equal inner/outer angles are a hard cone, not smoothstep(0,0,x).
        let cone=clamp((cosine-light.direction_outer.w)/max(light.inner_angle-light.direction_outer.w,1e-5),0.0,1.0);
        attenuation*=cone*cone*(3.0-2.0*cone);
    }
    return Incident(direction,max(light.color_intensity.rgb*light.color_intensity.w*attenuation,vec3<f32>(0.0)));
}
// Necessary support test for direct illumination, without evaluating the BRDF.
// Exact light loops only need to reject guaranteed zero contribution here.
fn can_illuminate(id: u32, s: Surface) -> bool {
    let inc=incident(lights[id],s.position);
    return dot(s.normal,inc.direction)>0.0 && any(inc.radiance>vec3<f32>(0.0)) && globals.exposure>0.0;
}

fn importance(id: u32, s: Surface) -> f32 {
    if USE_TILE_PRESAMPLING {
        // Current-frame RIS uses the actual unshadowed luminance target.
        // Absolute color retains support for the existing HDR-albedo range.
        let light=evaluate_light(id,s,Visibility(1.0));
        let target_weight=luminance(abs(light.diffuse*s.albedo+light.specular*s.specular_factor));
        // Positive support is needed when a reused sample moves from an unlit
        // surface to one this light can illuminate. Uniform discovery covers IDs.
        return max(target_weight,select(0.0,1e-8,(globals.surface_flags&8u)!=0u));
    }
    let inc=incident(lights[id],s.position);
    let ndl=max(dot(s.normal,inc.direction),0.0);
    // Cheap, positive proxy. The PDF correction below does not require an exact BRDF.
    // Log weighting prevents one very bright/occluded light monopolizing candidates.
    let proxy=log2(1.0+max(luminance(inc.radiance)*ndl*globals.exposure,0.0));
    if proxy<0.0001 && globals.debug_mode!=1u {
        // Only a tiny proxy pays for the exact unshadowed bound. Dividing the
        // exposure-space error budget by population bounds aggregate loss even
        // when a scene contains thousands of individually dim lights.
        let bound=evaluate_light(id,s,Visibility(1.0));
        let color=bound.diffuse*s.albedo+bound.specular*s.specular_factor;
        let budget=0.00001*min(globals.exposure,1.0);
        if max(color.r,max(color.g,color.b))*f32(live_light_count())<budget { return 0.0; }
    }
    return proxy;
}
fn evaluate_incident(s: Surface, inc: Incident, visibility: Visibility) -> Lighting {
    let ndl=max(dot(s.normal,inc.direction),0.0);
    let ndv=max(dot(s.normal,s.view),0.0);
    let h=safe_normalize(s.view+inc.direction);
    let ndh=max(dot(s.normal,h),0.0);
    let a=s.roughness*s.roughness; let a2=a*a;
    let denominator=ndh*ndh*(a2-1.0)+1.0;
    let d=a2/(PI*denominator*denominator+0.0001);
    let k=(s.roughness+1.0)*(s.roughness+1.0)/8.0;
    let g=(ndv/(ndv*(1.0-k)+k+0.0001))*(ndl/(ndl*(1.0-k)+k+0.0001));
    let f=s.f0+(1.0-s.f0)*pow5(1.0-clamp(dot(h,s.view),0.0,1.0));
    let energy=inc.radiance*(ndl*visibility*globals.exposure);
    // Demodulate before filtering; material response returns at full resolution.
    return Lighting((1.0-f)*(1.0-s.metallic)*energy/PI,
        d*g*f*energy/((4.0*ndv*ndl+0.0001)*s.specular_factor));
}
fn evaluate_light(id: u32, s: Surface, visibility: Visibility) -> Lighting {
    return evaluate_incident(s,incident(lights[id],s.position),visibility);
}
