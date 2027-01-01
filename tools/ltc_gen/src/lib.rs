//! The lights' linearly transformed cosines (Heitz, Dupuy, Hill and Neubelt,
//! "Real-Time Polygonal-Light Shading with Linearly Transformed Cosines",
//! SIGGRAPH 2016), fitted here to the frame's own specular lobe
//! (`helio_frame_api`'s `surface_bsdf.wgsl`, `bsdf_specular`: GGX of width
//! alpha = roughness^2, never below the contract's `BSDF_MIN_ALPHA`
//! ([`MIN_ALPHA`]), with Smith's height-correlated masking-shadowing), so
//! the closed form integrates the lobe the lighting evaluates. Our own fit, written from the
//! paper's method; no third party's table or code.
//!
//! For each roughness `r` (columns) and view `cos_o = 1 - v^2` (rows, `v`
//! uniform in [0, 1]) the lobe `rho(wi) = f(wo, wi) cos(wi)` with Fresnel 1
//! is approximated by a clamped cosine `D_o` seen through a 3x3 matrix `M`:
//! `D(w) = D_o(M^-1 w / |M^-1 w|) |det M^-1| / |M^-1 w|^3`, normalised to
//! integrate to 1 like `rho / A`. `M = [X Y Z] K`, `Z` at an angle `beta`
//! from the normal in the plane of incidence, `K = [[m00, 0, m02], [0, m11,
//! 0], [0, 0, 1]]`; the four numbers are fitted by Nelder-Mead minimising the
//! L1 distance `int |D - rho / A|` over the sphere. L1 because it bounds
//! what the closed form is used for: for any polygon `P`,
//! `|int_P D - int_P rho / A| <= int |D - rho / A|`, so the table's own
//! error is a guaranteed bound the GPU test holds the closed form to.
//! Integrals are estimated by multiple importance sampling over three
//! techniques (the cosine fitted so far, GGX's visible normals at a width
//! that covers the lobe, the cosine hemisphere) on fixed Hammersley points:
//! every run fits the same numbers.
//!
//! Fitting order (Heitz's): roughness from 1 down, the normal view first,
//! each fit starting from its neighbour's, so the table varies smoothly and
//! bilinear filtering between entries is sound.
//!
//! The table ([`generate`], `SIZE * SIZE` texels of four `f32`, row (`v`)
//! major, then column (roughness)): `M^-1` divided by its middle entry, as
//! `(m00, m02, m20, m22)` (the others are 0 and the middle 1). The lobe's
//! shape only: its magnitude, `f0 (A - B) + f90 B` with `A = int rho` and `B
//! = int rho (1 - wo.h)^5`, is the frame's (`bsdf_albedo`, its fit of the
//! same lobe's albedo: within 0.0048 of this crate's `A` and `B` relative to
//! `A` at every entry from n.wo 0.02, the fit's own bound). [`measure`]
//! gives an entry's `A` and L1 error back.

use std::f64::consts::PI;

/// Entries along each axis.
pub const SIZE: usize = 64;
/// Bytes of the table [`generate`] returns, as [`to_bytes`] writes it.
pub const BYTES: usize = SIZE * SIZE * 4 * 4;
/// The roughness of the first column: a smoother lobe is a delta the table
/// cannot hold (at 0 the frame's lobe is zero).
pub const MIN_ROUGHNESS: f64 = 0.01;
/// The view cosine of the last row (grazing views clamp to it).
pub const MIN_COS: f64 = 1e-3;

/// Samples a technique while fitting, and when measuring the result.
const FIT_SAMPLES: usize = 512;
const FINAL_SAMPLES: usize = 16384;
/// Samples a technique for the lobe's integrals.
const NORM_SAMPLES: usize = 65536;

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

/// Column `i`'s roughness.
pub fn roughness_at(i: usize) -> f64 {
    (i as f64 / (SIZE - 1) as f64).max(MIN_ROUGHNESS)
}

/// Row `j`'s view cosine.
pub fn cos_at(j: usize) -> f64 {
    let v = j as f64 / (SIZE - 1) as f64;
    (1.0 - v * v).max(MIN_COS)
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn normalize(a: V3) -> V3 {
    scale(a, 1.0 / length(a))
}

fn mul(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

fn det(m: &M3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn inverse(m: &M3) -> M3 {
    let d = det(m);
    let c =
        |r0: usize, c0: usize, r1: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    [
        [c(1, 1, 2, 2) / d, -c(0, 1, 2, 2) / d, c(0, 1, 1, 2) / d],
        [-c(1, 0, 2, 2) / d, c(0, 0, 2, 2) / d, -c(0, 0, 1, 2) / d],
        [c(1, 0, 2, 1) / d, -c(0, 0, 2, 1) / d, c(0, 0, 1, 1) / d],
    ]
}

/// The frame's narrowest lobe (`surface_bsdf.wgsl`'s `BSDF_MIN_ALPHA`).
pub const MIN_ALPHA: f64 = 0.002025;

/// The lobe's width at `roughness` (`bsdf_alphas`, isotropic).
pub fn alpha_of(roughness: f64) -> f64 {
    (roughness * roughness).max(MIN_ALPHA)
}

/// The frame's specular lobe times the cosine, Fresnel 1 (`bsdf_specular`,
/// isotropic): `D V cos_i`, GGX's `D` and Smith's height-correlated
/// `V = G2 / (4 n.wo n.wi) = 1 / (2 (n.wi |A wo| + n.wo |A wi|))`.
pub fn lobe(roughness: f64, wo: V3, wi: V3) -> f64 {
    let cos_i = wi[2];
    if cos_i <= 0.0 || wo[2] <= 0.0 {
        return 0.0;
    }
    let a = alpha_of(roughness);
    let h = normalize(add(wo, wi));
    let e = (h[0] * h[0] + h[1] * h[1]) / (a * a) + h[2] * h[2];
    let d = 1.0 / (PI * a * a * e * e);
    let width = |w: V3| (a * a * (w[0] * w[0] + w[1] * w[1]) + w[2] * w[2]).sqrt();
    let v = 0.5 / (cos_i * width(wo) + wo[2] * width(wi));
    d * v * cos_i
}

/// Schlick's `(1 - wo.h)^5`, the share of `f90` in the Fresnel term.
fn fresnel_share(wo: V3, wi: V3) -> f64 {
    let h = normalize(add(wo, wi));
    (1.0 - dot(wo, h).max(0.0)).clamp(0.0, 1.0).powi(5)
}

/// A linearly transformed cosine.
#[derive(Clone, Copy, Debug)]
pub struct Ltc {
    pub m: M3,
    pub inv: M3,
    det_inv: f64,
}

impl Ltc {
    /// `M = [X Y Z] K` about the mean direction at angle `beta` from the
    /// normal (in the plane of incidence).
    pub fn new(beta: f64, m00: f64, m11: f64, m02: f64) -> Self {
        let (s, c) = beta.sin_cos();
        let x = [c, 0.0, -s];
        let y = [0.0, 1.0, 0.0];
        let z = [s, 0.0, c];
        let k: M3 = [[m00, 0.0, m02], [0.0, m11, 0.0], [0.0, 0.0, 1.0]];
        let mut m = [[0.0; 3]; 3];
        for r in 0..3 {
            for col in 0..3 {
                m[r][col] = x[r] * k[0][col] + y[r] * k[1][col] + z[r] * k[2][col];
            }
        }
        let inv = inverse(&m);
        Ltc {
            m,
            inv,
            det_inv: det(&inv),
        }
    }

    /// The density at unit `w`.
    pub fn eval(&self, w: V3) -> f64 {
        let lo = mul(&self.inv, w);
        let l = length(lo);
        let z = lo[2] / l;
        if z <= 0.0 {
            return 0.0;
        }
        z / PI * self.det_inv.abs() / (l * l * l)
    }

    /// A direction drawn from the density.
    pub fn sample(&self, u: [f64; 2]) -> V3 {
        normalize(mul(&self.m, cosine_direction(u)))
    }
}

fn cosine_direction(u: [f64; 2]) -> V3 {
    let r = u[0].sqrt();
    let phi = 2.0 * PI * u[1];
    [r * phi.cos(), r * phi.sin(), (1.0 - u[0]).max(0.0).sqrt()]
}

/// GGX's visible normals of width `alpha` seen from `wo` (Dupuy and Benyoub
/// 2023), reflected: a direction and its density.
fn vndf_sample(wo: V3, alpha: f64, u: [f64; 2]) -> V3 {
    let v = normalize([wo[0] * alpha, wo[1] * alpha, wo[2]]);
    let phi = 2.0 * PI * u[0];
    let z = (1.0 - u[1]) * (1.0 + v[2]) - v[2];
    let sin_t = (1.0 - z * z).clamp(0.0, 1.0).sqrt();
    let h = [sin_t * phi.cos() + v[0], sin_t * phi.sin() + v[1], z + v[2]];
    let h = normalize([h[0] * alpha, h[1] * alpha, h[2].max(0.0)]);
    let d = 2.0 * dot(wo, h);
    [d * h[0] - wo[0], d * h[1] - wo[1], d * h[2] - wo[2]]
}

fn vndf_pdf(wo: V3, alpha: f64, wi: V3) -> f64 {
    let h = add(wo, wi);
    let hl = length(h);
    if hl <= 0.0 {
        return 0.0;
    }
    let h = scale(h, 1.0 / hl);
    if h[2] <= 0.0 {
        return 0.0;
    }
    let a2 = alpha * alpha;
    let e = (h[0] * h[0] + h[1] * h[1]) / a2 + h[2] * h[2];
    let d = 1.0 / (PI * a2 * e * e);
    let t2 = (wo[0] * wo[0] + wo[1] * wo[1]) / (wo[2] * wo[2]);
    let lambda = 0.5 * ((1.0 + a2 * t2).sqrt() - 1.0);
    d / (1.0 + lambda) / (4.0 * wo[2])
}

fn cosine_pdf(w: V3) -> f64 {
    w[2].max(0.0) / PI
}

/// Hammersley point `i` of `n`, shifted by `shift` (toroidally).
fn point(i: usize, n: usize, shift: [f64; 2]) -> [f64; 2] {
    let a = (i as f64 + 0.5) / n as f64;
    let b = (i as u32).reverse_bits() as f64 / 4294967296.0;
    [(a + shift[0]).fract(), (b + shift[1]).fract()]
}

const SHIFTS: [[f64; 2]; 3] = [
    [0.618_033_988_7, 0.754_877_666_2],
    [0.569_840_290_9, 0.324_717_957_2],
    [0.236_067_977_5, 0.414_213_562_4],
];

/// One entry's lobe: roughness, view, and the width its visible normals are
/// drawn with (the lobe's own).
struct Lobe {
    roughness: f64,
    wo: V3,
    alpha: f64,
}

impl Lobe {
    fn new(roughness: f64, cos_o: f64) -> Self {
        let sin_o = (1.0 - cos_o * cos_o).max(0.0).sqrt();
        Lobe {
            roughness,
            wo: [sin_o, 0.0, cos_o],
            alpha: alpha_of(roughness),
        }
    }

    fn rho(&self, wi: V3) -> f64 {
        lobe(self.roughness, self.wo, wi)
    }

    /// `A`, `B` and the mean direction's angle from the normal.
    fn integrals(&self) -> (f64, f64, f64) {
        let mut a = 0.0;
        let mut b = 0.0;
        let mut mean = [0.0; 3];
        for t in 0..2 {
            for i in 0..NORM_SAMPLES {
                let u = point(i, NORM_SAMPLES, SHIFTS[t]);
                let w = if t == 0 {
                    vndf_sample(self.wo, self.alpha, u)
                } else {
                    cosine_direction(u)
                };
                let p = vndf_pdf(self.wo, self.alpha, w) + cosine_pdf(w);
                let f = self.rho(w);
                if !(p > 0.0) || f <= 0.0 {
                    continue;
                }
                let x = f / p / NORM_SAMPLES as f64;
                a += x;
                b += x * fresnel_share(self.wo, w);
                mean = add(mean, scale(w, x));
            }
        }
        (a, b, mean[0].atan2(mean[2]))
    }

    /// `int |D - rho / norm|` over the sphere, with `n` samples a technique.
    fn l1(&self, ltc: &Ltc, norm: f64, n: usize) -> f64 {
        let mut sum = 0.0;
        for t in 0..3 {
            for i in 0..n {
                let u = point(i, n, SHIFTS[t]);
                let w = match t {
                    0 => ltc.sample(u),
                    1 => vndf_sample(self.wo, self.alpha, u),
                    _ => cosine_direction(u),
                };
                let d = ltc.eval(w);
                let p = d + vndf_pdf(self.wo, self.alpha, w) + cosine_pdf(w);
                if !(p > 0.0) {
                    continue;
                }
                sum += (d - self.rho(w) / norm).abs() / p;
            }
        }
        sum / n as f64
    }
}

/// Nelder-Mead minimisation of `f` from `x0` (initial simplex: each
/// coordinate moved by `step` of itself, at least `step`).
fn nelder_mead(f: &dyn Fn(&[f64]) -> f64, x0: &[f64], step: f64, iterations: usize) -> Vec<f64> {
    let n = x0.len();
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    simplex.push((x0.to_vec(), f(x0)));
    for i in 0..n {
        let mut x = x0.to_vec();
        x[i] += (x[i].abs() * step).max(step);
        let v = f(&x);
        simplex.push((x, v));
    }
    for _ in 0..iterations {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let best = simplex[0].1;
        let worst = simplex[n].1;
        if (worst - best).abs() <= 1e-9 * (best.abs() + 1e-12) {
            break;
        }
        let mut centroid = vec![0.0; n];
        for (x, _) in &simplex[..n] {
            for i in 0..n {
                centroid[i] += x[i] / n as f64;
            }
        }
        let towards = |t: f64| -> Vec<f64> {
            (0..n)
                .map(|i| centroid[i] + t * (simplex[n].0[i] - centroid[i]))
                .collect()
        };
        let reflected = towards(-1.0);
        let fr = f(&reflected);
        if fr < simplex[0].1 {
            let expanded = towards(-2.0);
            let fe = f(&expanded);
            simplex[n] = if fe < fr {
                (expanded, fe)
            } else {
                (reflected, fr)
            };
        } else if fr < simplex[n - 1].1 {
            simplex[n] = (reflected, fr);
        } else {
            let contracted = if fr < simplex[n].1 {
                towards(-0.5)
            } else {
                towards(0.5)
            };
            let fc = f(&contracted);
            if fc < fr.min(simplex[n].1) {
                simplex[n] = (contracted, fc);
            } else {
                let x_best = simplex[0].0.clone();
                for s in simplex.iter_mut().skip(1) {
                    let x: Vec<f64> = (0..n)
                        .map(|i| x_best[i] + 0.5 * (s.0[i] - x_best[i]))
                        .collect();
                    let v = f(&x);
                    *s = (x, v);
                }
            }
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    simplex.swap_remove(0).0
}

/// One fitted entry: the cosine's numbers and the lobe's integrals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    /// `(m00, m11, m02)` of `K` and the angle `beta` of its frame.
    pub params: [f64; 4],
    pub ltc: [f64; 4],
    pub a: f64,
    pub b: f64,
    pub l1: f64,
}

/// Fits roughness `r` at view `cos_o`, starting from `start` (`(m00, m11,
/// m02, beta)`). At the normal view the lobe is symmetric about the normal,
/// so one number is fitted (`m00 = m11`, `m02 = 0`, `beta = 0`). Elsewhere
/// the frame's angle is fitted with the three (the lobe's mean direction is
/// only where the search starts: at 37 degrees and roughness 0.5 the fitted
/// angle halves the L1 error the mean direction leaves, 0.104 to 0.045).
pub fn fit(roughness: f64, cos_o: f64, start: [f64; 4], isotropic: bool) -> Entry {
    let lobe = Lobe::new(roughness, cos_o);
    let (a, b, mean_beta) = lobe.integrals();
    let norm = a.max(1e-30);
    let params = if isotropic {
        let f = |x: &[f64]| {
            let m = x[0].abs().max(1e-6);
            lobe.l1(&Ltc::new(0.0, m, m, 0.0), norm, FIT_SAMPLES)
        };
        let x = nelder_mead(&f, &[start[0]], 0.2, 200);
        let m = x[0].abs().max(1e-6);
        [m, m, 0.0, 0.0]
    } else {
        let f = |x: &[f64]| {
            lobe.l1(
                &Ltc::new(x[3], x[0].abs().max(1e-6), x[1].abs().max(1e-6), x[2]),
                norm,
                FIT_SAMPLES,
            )
        };
        // From the neighbour's fit and from a fresh guess (the lobe's own
        // width about its mean direction, no shear), each search restarted
        // once from where it stopped (Nelder-Mead stalls on a collapsed
        // simplex): the best.
        let width = alpha_of(roughness);
        let fresh = [width, width, 0.0, mean_beta];
        let mut best: Option<(Vec<f64>, f64)> = None;
        for from in [start, fresh] {
            let x = nelder_mead(&f, &from, 0.2, 500);
            let x = nelder_mead(&f, &x, 0.1, 500);
            let v = f(&x);
            if best.as_ref().is_none_or(|(_, b)| v < *b) {
                best = Some((x, v));
            }
        }
        let x = best.unwrap().0;
        [x[0].abs().max(1e-6), x[1].abs().max(1e-6), x[2], x[3]]
    };
    let ltc = Ltc::new(params[3], params[0], params[1], params[2]);
    let l1 = lobe.l1(&ltc, norm, FINAL_SAMPLES);
    let inv = ltc.inv;
    let s = inv[1][1];
    Entry {
        params,
        ltc: [inv[0][0] / s, inv[0][2] / s, inv[2][0] / s, inv[2][2] / s],
        a,
        b,
        l1,
    }
}

/// Fits one column (a roughness) from the normal view, already fitted, to
/// grazing.
fn fit_column(i: usize, normal: Entry) -> Vec<Entry> {
    let r = roughness_at(i);
    let mut column = vec![normal];
    for j in 1..SIZE {
        let previous = column[j - 1].params;
        column.push(fit(r, cos_at(j), previous, false));
    }
    column
}

/// The whole table, as `f32` texels (see the crate's doc), and each entry's
/// L1 error (row major), fitted on `threads` threads (the result does not
/// depend on how many).
pub fn generate(threads: usize) -> (Vec<f32>, Vec<f64>) {
    // The normal view of every roughness, from rough to smooth.
    let mut normals = vec![None; SIZE];
    let mut start = [1.0, 1.0, 0.0, 0.0];
    for i in (0..SIZE).rev() {
        let e = fit(roughness_at(i), cos_at(0), start, true);
        start = e.params;
        normals[i] = Some(e);
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let columns: Vec<std::sync::Mutex<Option<Vec<Entry>>>> =
        (0..SIZE).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= SIZE {
                    break;
                }
                let column = fit_column(i, normals[i].unwrap());
                *columns[i].lock().unwrap() = Some(column);
            });
        }
    });
    let columns: Vec<Vec<Entry>> = columns
        .into_iter()
        .map(|c| c.into_inner().unwrap().unwrap())
        .collect();
    let mut out = vec![0.0f32; SIZE * SIZE * 4];
    let mut errors = vec![0.0; SIZE * SIZE];
    for j in 0..SIZE {
        for (i, column) in columns.iter().enumerate() {
            let e = column[j];
            let at = (j * SIZE + i) * 4;
            for k in 0..4 {
                out[at + k] = e.ltc[k] as f32;
            }
            errors[j * SIZE + i] = e.l1;
        }
    }
    (out, errors)
}

/// The lobe's integral `A` at `roughness` and `cos_o`, and the L1 error of
/// table texel `texel` (`M^-1` as the table holds it) against it: what a
/// reader of the committed table holds its closed form to.
pub fn measure(roughness: f64, cos_o: f64, texel: [f32; 4]) -> (f64, f64) {
    let lobe = Lobe::new(roughness, cos_o);
    let (a, _, _) = lobe.integrals();
    let t = texel.map(f64::from);
    // The density is the same for any multiple of `M^-1`.
    let inv: M3 = [[t[0], 0.0, t[1]], [0.0, 1.0, 0.0], [t[2], 0.0, t[3]]];
    let ltc = Ltc {
        m: inverse(&inv),
        inv,
        det_inv: det(&inv),
    };
    (a, lobe.l1(&ltc, a.max(1e-30), FINAL_SAMPLES))
}

/// The table as the bytes the lights' api commits (little-endian `f32`).
pub fn to_bytes(table: &[f32]) -> Vec<u8> {
    table.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The normal view of the roughest lobe, fitted from the start the
    /// generator uses there: the same numbers as the committed table's.
    #[test]
    fn the_first_fit_is_the_committed_tables() {
        let committed = include_bytes!("../../../api/assets/ltc_ggx.bin");
        assert_eq!(committed.len(), BYTES);
        let e = fit(
            roughness_at(SIZE - 1),
            cos_at(0),
            [1.0, 1.0, 0.0, 0.0],
            true,
        );
        let at = (SIZE - 1) * 4;
        let texel = |k: usize| {
            f32::from_le_bytes(
                committed[(at + k) * 4..(at + k) * 4 + 4]
                    .try_into()
                    .unwrap(),
            )
        };
        for k in 0..4 {
            assert_eq!(texel(k), e.ltc[k] as f32, "number {k}");
        }
        // Measured back from the committed texel: the fit's own numbers.
        let (a, l1) = measure(roughness_at(SIZE - 1), cos_at(0), [0, 1, 2, 3].map(texel));
        assert_eq!(a, e.a);
        assert!((l1 - e.l1).abs() <= 1e-9, "{l1} against {}", e.l1);
    }

    /// The fit is a distribution: the fitted cosine integrates to 1 and its
    /// error is small for a rough lobe at a normal view.
    #[test]
    fn a_fit_is_a_normalised_close_distribution() {
        let e = fit(0.5, 0.8, [0.5, 0.5, 0.0, -0.5], false);
        let ltc = Ltc::new(0.0, 1.0, 1.0, 0.0);
        // The identity is the clamped cosine: its integral is 1.
        let mut sum = 0.0;
        let n = 4096;
        for i in 0..n {
            let w = cosine_direction(point(i, n, [0.1, 0.2]));
            sum += ltc.eval(w) / cosine_pdf(w);
        }
        assert!((sum / n as f64 - 1.0).abs() < 1e-9);
        assert!(e.l1 < 0.06, "l1 {}", e.l1);
        assert!(e.a > 0.0 && e.b > 0.0 && e.b < e.a);
    }

    /// The committed table is what the generator writes (minutes in a
    /// release build: run with `--ignored` after changing the lobe or the
    /// fit).
    #[test]
    #[ignore = "takes minutes in a release build; run after changing the lobe or the fit"]
    fn the_committed_table_is_the_generators() {
        let committed = include_bytes!("../../../api/assets/ltc_ggx.bin");
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        assert!(to_bytes(&generate(threads).0) == committed.as_slice());
    }
}
