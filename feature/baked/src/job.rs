//! A bake as it runs ([`BakeJob`]): what the renderer's own path tracer is to
//! trace next, and the light it traced, turned into a [`Bake`].
//!
//! The host draws frames with a renderer whose graph holds the reference path
//! tracer, built with [`BakeQuality::reference`]: each from [`BakeJob::eye`],
//! then [`BakeJob::advance`] with the tracer's handle, until there is no eye
//! left. No frame waits for the GPU.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use glam::{DVec3, Vec3};
use helio_pass_reference::{PathStart, PathStarts, ReferenceHandle, ReferenceImage};

use crate::cubes;
use crate::filter::Halves;
use crate::lightmap::Atlas;
use crate::scene::{BakeCapture, BakeQuality, BakeScene};
use crate::store::{encode, Bake, Cubes, Lightmap};

/// Starts are traced a cube of the world at a time, from its middle: what the
/// rays meet in full detail is what lies round the eye.
const CELL_METRES: f32 = 150.0;
/// Starts traced at once.
const MAX_STARTS: usize = 1 << 18;
/// Emitting surfaces' own light on the surfaces, less than this share of the
/// brightest light, is not kept.
const FAINT: f32 = 1.0 / 512.0;

/// What a batch's starts are.
enum Batch {
    /// Lightmap texels, by index.
    Texels(Vec<u32>),
    /// A capture's cube, from texel `.1` on.
    Looks(usize, std::ops::Range<usize>),
}

impl Batch {
    fn len(&self) -> usize {
        match self {
            Self::Texels(texels) => texels.len(),
            Self::Looks(_, looks) => looks.len(),
        }
    }
}

/// A batch being traced.
struct Tracing {
    batch: usize,
    /// Copies of each start, whose sums stay apart ([`Halves`]).
    copies: usize,
    /// Paths the whole takes.
    paths: u64,
    /// Those of them the bake asked for: a batch is rounded up to whole
    /// copies of its starts.
    asked: u64,
}

const WAITING: u8 = 0;
const READY: u8 = 1;
const LOST: u8 = 2;

/// Sums on their way back from the GPU.
struct Reading {
    batch: usize,
    copies: usize,
    buffer: wgpu::Buffer,
    /// Where the diffuse sums begin.
    split: u64,
    state: Arc<AtomicU8>,
}

pub struct BakeJob {
    device: wgpu::Device,
    queue: wgpu::Queue,
    origin: DVec3,
    captures: Vec<BakeCapture>,
    quality: BakeQuality,
    atlas: Atlas,
    batches: Vec<Batch>,
    looks: Vec<PathStart>,
    next: usize,
    tracing: Option<Tracing>,
    reading: Vec<Reading>,
    /// The light at each texel, and the part of it a light sampler draws.
    texels: Vec<Option<[Halves; 2]>>,
    cubes: Vec<Vec<Halves>>,
    paths_done: u64,
    paths_all: u64,
    failed: Option<&'static str>,
}

impl BakeJob {
    /// Lays the lightmaps out; heavy for a large level, so off the frame.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &BakeScene,
        quality: BakeQuality,
    ) -> Self {
        let max = quality
            .max_atlas
            .min(device.limits().max_texture_dimension_2d);
        let atlas = Atlas::lay_out(&scene.surfaces, quality.texels_per_metre, max);
        let looks = if scene.captures.is_empty() {
            Vec::new()
        } else {
            cubes::starts(quality.cube_face)
        };
        let mut batches = texel_batches(&atlas);
        for capture in 0..scene.captures.len() {
            batches.extend(
                (0..looks.len())
                    .step_by(MAX_STARTS)
                    .map(|from| from..(from + MAX_STARTS).min(looks.len()))
                    .map(|looks| Batch::Looks(capture, looks)),
            );
        }
        let texels = atlas.texels.len() as u64 * u64::from(quality.paths_per_texel);
        let looked = (scene.captures.len() * looks.len()) as u64;
        Self {
            device: device.clone(),
            queue: queue.clone(),
            origin: scene.origin,
            captures: scene.captures.clone(),
            quality,
            texels: vec![None; atlas.texels.len()],
            cubes: vec![vec![Halves::default(); looks.len()]; scene.captures.len()],
            atlas,
            batches,
            looks,
            next: 0,
            tracing: None,
            reading: Vec::new(),
            paths_done: 0,
            paths_all: texels + looked * u64::from(quality.paths_per_look),
            failed: None,
        }
    }

    /// Where the next frame is drawn from; `None` once everything is traced
    /// and read back.
    pub fn eye(&self) -> Option<DVec3> {
        let at = self.tracing.as_ref().map_or(self.next, |t| t.batch);
        let at = at.min(self.batches.len().wrapping_sub(1));
        let batch = self.batches.get(at)?;
        let done = self.tracing.is_none() && self.next == self.batches.len();
        if self.failed.is_some() || (done && self.reading.is_empty()) {
            return None;
        }
        Some(match batch {
            Batch::Texels(texels) => self.origin + self.middle(texels).as_dvec3(),
            Batch::Looks(capture, _) => self.captures[*capture].position,
        })
    }

    fn middle(&self, texels: &[u32]) -> Vec3 {
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for texel in texels {
            let at = self.atlas.texels[*texel as usize].position;
            (min, max) = (min.min(at), max.max(at));
        }
        (min + max) * 0.5
    }

    /// How much is traced, 0 to 1.
    pub fn progress(&self) -> f32 {
        self.paths_done as f32 / self.paths_all.max(1) as f32
    }

    /// After a frame drawn from [`Self::eye`]: takes what the tracer finished
    /// and gives it the next starts.
    pub fn advance(&mut self, tracer: &ReferenceHandle) {
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.take_read();
        if let Some(tracing) = &self.tracing {
            let Some(image) = tracer.image().filter(|image| image.paths >= tracing.paths) else {
                return;
            };
            let tracing = self.tracing.take().expect("seen above");
            self.paths_done += tracing.asked;
            self.read_back(&tracing, &image);
        }
        // A graph rebuilt meanwhile has a tracer of its own, which begins anew.
        let given = (self.next < self.batches.len()).then(|| self.starts(self.next));
        let taken = tracer.trace_starts(given.as_ref().map(|(starts, _)| starts.clone()));
        match given {
            Some((_, tracing)) if taken => {
                self.next += 1;
                self.tracing = Some(tracing);
            }
            Some(_) => self.failed = Some("the renderer's path tracer was not built to bake"),
            None => {}
        }
    }

    fn starts(&self, index: usize) -> (PathStarts, Tracing) {
        let batch = &self.batches[index];
        let (origin, own, paths): (_, Vec<PathStart>, _) = match batch {
            Batch::Texels(texels) => {
                let middle = self.middle(texels);
                let starts = texels.iter().map(|texel| {
                    let texel = &self.atlas.texels[*texel as usize];
                    let from = texel.position - middle;
                    PathStart::surface(from.to_array(), texel.normal.to_array())
                });
                (
                    self.origin + middle.as_dvec3(),
                    starts.collect(),
                    self.quality.paths_per_texel,
                )
            }
            Batch::Looks(capture, looks) => (
                self.captures[*capture].position,
                self.looks[looks.clone()].to_vec(),
                self.quality.paths_per_look,
            ),
        };
        // A frame traces at most a path a start, so a few starts are given
        // several times over; twice at least, for the halves.
        let fit = self.quality.paths_per_frame as usize / own.len();
        let copies = fit.clamp(2, (paths as usize).max(2)) & !1;
        let rows: Arc<[PathStart]> = own.repeat(copies).into();
        let each = u64::from(paths).div_ceil(copies as u64);
        let tracing = Tracing {
            batch: index,
            copies,
            paths: rows.len() as u64 * each,
            asked: own.len() as u64 * u64::from(paths),
        };
        let starts = PathStarts {
            origin,
            rows,
            paths_per_frame: self.quality.paths_per_frame,
            fixed_only: true,
        };
        (starts, tracing)
    }

    fn read_back(&mut self, tracing: &Tracing, image: &ReferenceImage) {
        let size = (self.batches[tracing.batch].len() * tracing.copies * 16) as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Bake readback"),
            size: size * 2,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&image.image, 0, &buffer, 0, size);
        encoder.copy_buffer_to_buffer(&image.diffuse, 0, &buffer, size, size);
        self.queue.submit([encoder.finish()]);
        let state = Arc::new(AtomicU8::new(WAITING));
        let mapped = state.clone();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let state = if result.is_ok() { READY } else { LOST };
                mapped.store(state, Ordering::Release);
            });
        self.reading.push(Reading {
            batch: tracing.batch,
            copies: tracing.copies,
            buffer,
            split: size,
            state,
        });
    }

    fn take_read(&mut self) {
        for reading in std::mem::take(&mut self.reading) {
            match reading.state.load(Ordering::Acquire) {
                READY => self.take(&reading),
                LOST => self.failed = Some("the GPU was lost while baking"),
                _ => self.reading.push(reading),
            }
        }
    }

    fn take(&mut self, reading: &Reading) {
        let read = |range: std::ops::Range<u64>| {
            let view = reading.buffer.slice(range).get_mapped_range();
            view.map(|view| bytemuck::cast_slice::<u8, [f32; 4]>(&view).to_vec())
        };
        let (Ok(all), Ok(diffuse)) = (
            read(0..reading.split),
            read(reading.split..reading.split * 2),
        ) else {
            self.failed = Some("the traced light could not be read back");
            return;
        };
        let batch = &self.batches[reading.batch];
        // Even copies are one half of a start's paths, odd ones the other.
        let sums = |of: &[[f32; 4]], start: usize| {
            let mut sums = [glam::Vec4::ZERO; 2];
            for copy in 0..reading.copies {
                sums[copy % 2] += glam::Vec4::from(of[copy * batch.len() + start]);
            }
            sums
        };
        match batch {
            Batch::Texels(texels) => {
                for (start, texel) in texels.iter().enumerate() {
                    let (all, own) = (sums(&all, start), sums(&diffuse, start));
                    // Paths that began by meeting an inside count in neither:
                    // most of them, and the texel is within something.
                    let seen = own[0].w.min(own[1].w);
                    if seen < 0.5 * all[0].w.min(all[1].w) || seen <= 0.0 {
                        continue;
                    }
                    let mean = |half: usize, sum: glam::Vec4| sum.truncate() / own[half].w;
                    let light = [0, 1].map(|half| mean(half, own[half]));
                    let emitters =
                        [0, 1].map(|half| mean(half, all[half] - own[half]).max(Vec3::ZERO));
                    self.texels[*texel as usize] = Some([Halves(light), Halves(emitters)]);
                }
            }
            Batch::Looks(capture, looks) => {
                for (start, look) in looks.clone().enumerate() {
                    let sums = sums(&all, start);
                    self.cubes[*capture][look] =
                        Halves(sums.map(|sum| sum.truncate() / sum.w.max(1.0)));
                }
            }
        }
    }

    /// The bake, once [`Self::eye`] is `None`; heavy, so off the frame.
    pub fn finish(self) -> Result<Bake, String> {
        if let Some(why) = self.failed {
            return Err(why.into());
        }
        let layer = |part: usize| -> Vec<Vec3> {
            let light: Vec<_> = self.texels.iter().map(|t| Some((*t)?[part])).collect();
            self.atlas.image(&light)
        };
        let lightmap = (!self.atlas.texels.is_empty()).then(|| {
            let (light, emitters) = (layer(0), layer(1));
            let brightest = |of: &[Vec3]| of.iter().fold(0.0f32, |m, t| m.max(t.max_element()));
            let kept = brightest(&emitters) > FAINT * brightest(&light);
            Lightmap {
                size: self.atlas.size,
                regions: self.atlas.regions(),
                light: encode(&light),
                emitters: kept.then(|| encode(&emitters)),
            }
        });
        let face = self.quality.cube_face;
        let cubes = (!self.captures.is_empty()).then(|| Cubes {
            face,
            captures: self.captures.iter().map(|capture| capture.id).collect(),
            texels: self
                .cubes
                .iter()
                .flat_map(|light| encode(&cubes::prefiltered(light, face)))
                .collect(),
        });
        Ok(Bake {
            texels_per_metre: self.atlas.texels_per_metre,
            skipped: self.atlas.skipped,
            lightmap,
            cubes,
        })
    }
}

/// The atlas's texels by the cell of the world they lie in.
fn texel_batches(atlas: &Atlas) -> Vec<Batch> {
    let mut cells = std::collections::BTreeMap::<[i32; 3], Vec<u32>>::new();
    for (texel, index) in atlas.texels.iter().zip(0u32..) {
        let cell = (texel.position / CELL_METRES).floor().as_ivec3();
        cells.entry(cell.to_array()).or_default().push(index);
    }
    cells
        .into_values()
        .flat_map(|texels| {
            let batches: Vec<_> = texels
                .chunks(MAX_STARTS)
                .map(|texels| Batch::Texels(texels.to_vec()))
                .collect();
            batches
        })
        .collect()
}
