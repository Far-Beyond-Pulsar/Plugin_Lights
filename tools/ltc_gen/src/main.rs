//! Writes the lights' LTC table: `lights_ltc_gen <out.bin>` (the api's
//! `assets/ltc_ggx.bin`). Deterministic; about a minute on four cores in a
//! release build. Prints the fit's largest and mean L1 error.

fn main() {
    let out = std::env::args()
        .nth(1)
        .expect("usage: lights_ltc_gen <out.bin>");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let started = std::time::Instant::now();
    let table = lights_ltc_gen::generate(threads);
    let n = lights_ltc_gen::SIZE * lights_ltc_gen::SIZE;
    let errors: Vec<f32> = (0..n).map(|k| table[n * 4 + k * 4 + 2]).collect();
    let worst = errors.iter().cloned().fold(0.0f32, f32::max);
    let mean = errors.iter().sum::<f32>() / n as f32;
    std::fs::write(&out, lights_ltc_gen::to_bytes(&table)).expect("write the table");
    println!(
        "wrote {out}: L1 error mean {mean:.4}, largest {worst:.4} ({:.1} s)",
        started.elapsed().as_secs_f64()
    );
}
