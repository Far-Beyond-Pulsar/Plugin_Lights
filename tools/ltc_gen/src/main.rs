//! Writes the lights' LTC table: `lights_ltc_gen <out.bin>` (the api's
//! `assets/ltc_ggx.bin`). Deterministic; about a minute on four cores in a
//! release build. Prints the fit's largest and mean L1 error.

// A developer's generator: writes the table into this repository (Pulsar: architecture/std-fs-allowed.txt).
#[expect(clippy::disallowed_methods)]
fn main() {
    let out = std::env::args()
        .nth(1)
        .expect("usage: lights_ltc_gen <out.bin>");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let started = std::time::Instant::now();
    let (table, errors) = lights_ltc_gen::generate(threads);
    let worst = errors.iter().cloned().fold(0.0f64, f64::max);
    let mean = errors.iter().sum::<f64>() / errors.len() as f64;
    std::fs::write(&out, lights_ltc_gen::to_bytes(&table)).expect("write the table");
    println!(
        "wrote {out}: L1 error mean {mean:.4}, largest {worst:.4} ({:.1} s)",
        started.elapsed().as_secs_f64()
    );
}
