//! Benchmark protocol for keep decisions: interleaved paired A/B with order swap,
//! A/A floor calibration, median-of-passes reporting and dump determinism gates.
//!
//! An *arm* is a command. Each measurement is a fresh process, so JIT, expert and
//! radix caches cannot leak between arms. The arm prints its metric as
//! `metric=<number>` (or `bench_metric=<number>`); the last such line wins. An arm
//! that prints none is measured by wall time instead, which is the right number for
//! whole-process arms and a poor one for kernels - print a metric there.
//!
//! The protocol is described in `docs/bench-protocol.md`; the short version is the
//! corpus rule this implements: A-B-B-A at minimum with the order swapped every
//! round, medians per arm, the gain and the baseline drift reported, and no winner
//! declared when the baseline drifted by more than half the claimed delta.

use crate::nemochonk::selftest::{Tolerance, compare, load_dir};
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

/// CLI options for the protocol modes, assembled by `main`.
pub struct Options<'a> {
    pub ab: bool,
    pub aa: bool,
    /// `NAME=COMMAND` specs; `A/B` from the order when the name is omitted.
    pub arms: &'a [String],
    /// A-B-B-A rounds (each arm runs twice per round).
    pub rounds: usize,
    /// Distinct placements cycled across rounds; exported to the arm as
    /// `BENCH_PLACEMENT` and `BENCH_PAD_MIB` (8 MiB per placement).
    pub placements: usize,
    /// A/A floor as a fraction (1% = 0.01), from a `--bench-aa` run.
    pub floor: Option<f64>,
    /// Two `NEMO_DUMP` directories to compare bit-exactly.
    pub gate: &'a [String],
    /// The arm metric is a throughput (higher is better) rather than a cost.
    pub higher_is_better: bool,
    pub model: Option<&'a Path>,
    pub cpu_threads: Option<usize>,
}

pub fn run(opts: &Options<'_>) -> Result<()> {
    ensure!(opts.rounds >= 1, "--bench-rounds must be at least 1");
    ensure!(
        opts.placements >= 1,
        "--bench-placements must be at least 1"
    );
    if !opts.gate.is_empty() {
        ensure!(
            opts.gate.len() == 2,
            "--bench-gate takes exactly two dump directories (repeat the flag twice)"
        );
        print_env(opts);
        return gate(Path::new(&opts.gate[0]), Path::new(&opts.gate[1]));
    }
    ensure!(
        !opts.arms.is_empty(),
        "--bench-ab/--bench-aa need at least one --bench-arm NAME=COMMAND"
    );
    ensure!(opts.arms.len() <= 2, "at most two --bench-arm specs");
    let arms = opts
        .arms
        .iter()
        .enumerate()
        .map(|(i, spec)| parse_arm(spec, i))
        .collect::<Result<Vec<_>>>()?;
    print_env(opts);
    if opts.aa {
        aa(&arms, opts)
    } else {
        ensure!(
            opts.ab,
            "bench protocol: pass --bench-ab, --bench-aa or --bench-gate"
        );
        ab(&arms, opts)
    }
}

fn ab(arms: &[Arm], opts: &Options<'_>) -> Result<()> {
    let a = &arms[0];
    let b = arms.get(1).unwrap_or(a);
    let report = measure(a, b, opts.rounds, opts.placements, opts.higher_is_better)?;
    report.print("interleaved A/B", opts.floor, false);
    Ok(())
}

fn aa(arms: &[Arm], opts: &Options<'_>) -> Result<()> {
    let mut floor: f64 = 0.003;
    for arm in arms {
        let report = measure(
            arm,
            arm,
            opts.rounds,
            opts.placements,
            opts.higher_is_better,
        )?;
        report.print(&format!("A/A calibration ({})", arm.name), None, true);
        let (f, dev) = report.aa_floor();
        floor = floor.max(f);
        println!(
            "A/A floor for {}: {:.3}% (worst round deviation {:.3}%, minimum 0.300%)",
            arm.name,
            f * 100.0,
            dev * 100.0
        );
        println!();
    }
    print_keep_rule(floor);
    println!("cite it with: --bench-floor {:.3}", floor * 100.0);
    Ok(())
}

/// One arm: a name and an argv (no shell involved).
struct Arm {
    name: String,
    argv: Vec<String>,
}

/// One process invocation.
struct Run {
    round: usize,
    position: usize,
    /// 0 = A, 1 = B.
    arm: usize,
    placement: usize,
    /// The number the statistics use: the arm's own metric, or wall seconds.
    metric: f64,
    from_child: bool,
    wall: f64,
}

struct Report {
    rounds: usize,
    runs: Vec<Run>,
    /// The arm metric is a throughput (higher is better) rather than a cost.
    higher_is_better: bool,
}

impl Report {
    fn arm_runs(&self, arm: usize) -> Vec<&Run> {
        self.runs.iter().filter(|r| r.arm == arm).collect()
    }

    fn arm_median(&self, arm: usize) -> f64 {
        median(
            &self
                .arm_runs(arm)
                .iter()
                .map(|r| r.metric)
                .collect::<Vec<_>>(),
        )
    }

    fn round_median(&self, arm: usize, round: usize) -> Option<f64> {
        let v: Vec<f64> = self
            .runs
            .iter()
            .filter(|r| r.arm == arm && r.round == round)
            .map(|r| r.metric)
            .collect();
        (!v.is_empty()).then(|| median(&v))
    }

    /// B/A for one round, the paired estimator.
    fn round_ratio(&self, round: usize) -> Option<f64> {
        let a = self.round_median(0, round)?;
        let b = self.round_median(1, round)?;
        (a > 0.0).then(|| b / a)
    }

    /// One round's speed-up of B over A: the raw B/A ratio for a throughput
    /// metric, its inverse for a cost (time) metric.
    fn round_gain(&self, round: usize) -> Option<f64> {
        let r = self.round_ratio(round)?;
        (r > 0.0).then(|| if self.higher_is_better { r } else { 1.0 / r })
    }

    fn ratio(&self) -> f64 {
        let a = self.arm_median(0);
        (a > 0.0)
            .then(|| self.arm_median(1) / a)
            .unwrap_or(f64::NAN)
    }

    fn gain(&self) -> f64 {
        let r = self.ratio();
        if self.higher_is_better { r } else { 1.0 / r }
    }

    fn pair_gains(&self) -> Vec<f64> {
        (0..self.rounds)
            .filter_map(|r| self.round_gain(r))
            .collect()
    }

    /// Relative spread of the baseline's per-round medians. With one round, the
    /// spread of its two A runs.
    fn baseline_drift(&self) -> f64 {
        let per_round: Vec<f64> = (0..self.rounds)
            .filter_map(|r| self.round_median(0, r))
            .collect();
        let (lo, hi) = match per_round.as_slice() {
            [] => return f64::NAN,
            [one] => {
                let a: Vec<f64> = self
                    .runs
                    .iter()
                    .filter(|r| r.arm == 0)
                    .map(|r| r.metric)
                    .collect();
                (
                    a.iter().cloned().fold(f64::INFINITY, f64::min),
                    a.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                )
            }
            many => (
                many.iter().cloned().fold(f64::INFINITY, f64::min),
                many.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            ),
        };
        let m = self.arm_median(0);
        if m > 0.0 { (hi - lo) / m } else { f64::NAN }
    }

    /// `(floor, worst deviation)`: twice the worst A/A round deviation, with the
    /// corpus's 0.3% minimum.
    fn aa_floor(&self) -> (f64, f64) {
        let dev = self
            .pair_gains()
            .iter()
            .map(|r| (r - 1.0).abs())
            .fold(0.0, f64::max);
        ((2.0 * dev).max(0.003), dev)
    }

    /// The keep verdict at a cited floor: the gain must clear it, rounds must
    /// agree, and the baseline must not have drifted by half the gain.
    fn verdict(&self, floor: f64) -> String {
        let delta = self.gain() - 1.0;
        let drift = self.baseline_drift();
        let pairs = self.pair_gains();
        let agree = pairs.iter().all(|g| (g - 1.0) * delta >= 0.0);
        if delta.abs() <= floor {
            "NEUTRAL (within the floor)".to_string()
        } else if drift > delta.abs() / 2.0 {
            format!(
                "INCONCLUSIVE: baseline drift {:.3}% exceeds half the delta {:.3}% - rerun",
                drift * 100.0,
                delta.abs() * 50.0
            )
        } else if !agree {
            format!(
                "INCONCLUSIVE: rounds disagree ({}), rerun",
                pairs
                    .iter()
                    .map(|g| format!("{g:.6}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        } else if delta > 0.0 {
            format!(
                "KEEP B (provisional): {:.3}% better, clears the floor - confirm on fresh runs",
                delta * 100.0
            )
        } else {
            format!(
                "KEEP A (provisional): B is {:.3}% worse, clears the floor - confirm on fresh runs",
                -delta * 100.0
            )
        }
    }

    fn print(&self, title: &str, floor: Option<f64>, calibration: bool) {
        println!("== {title} ==");
        println!(
            "{:<5} {:>4} {:>4} {:>4} {:>4} {:>14} {:>10}",
            "run", "rnd", "pos", "arm", "place", "metric", "wall s"
        );
        for (i, r) in self.runs.iter().enumerate() {
            println!(
                "{i:<5} {:>4} {:>4} {:>4} {:>4} {:>14.4} {:>10.3}",
                r.round,
                r.position,
                if r.arm == 0 { "A" } else { "B" },
                r.placement,
                r.metric,
                r.wall
            );
        }
        let a = self.arm_median(0);
        let b = self.arm_median(1);
        let ratio = self.ratio();
        let gain = self.gain();
        let drift = self.baseline_drift();
        let pairs = self.pair_gains();
        let wall_only = self.runs.iter().filter(|r| !r.from_child).count();
        if wall_only > 0 {
            println!(
                "note: {wall_only} of {} runs printed no metric= line and were timed by wall clock",
                self.runs.len()
            );
        }
        println!(
            "arm A: median {a:.4} (n={})   arm B: median {b:.4} (n={})",
            self.arm_runs(0).len(),
            self.arm_runs(1).len()
        );
        println!("ratio B/A: {ratio:.6} ({:+.3}%)", (ratio - 1.0) * 100.0);
        println!(
            "gain (A->B, {is_better} is better): {gain:.6} ({:+.3}%)   paired gains: {} -> median {:.6}",
            (gain - 1.0) * 100.0,
            pairs
                .iter()
                .map(|r| format!("{r:.6}"))
                .collect::<Vec<_>>()
                .join(" "),
            median(&pairs),
            is_better = if self.higher_is_better {
                "higher"
            } else {
                "lower"
            }
        );
        println!("baseline drift: {:.3}%", drift * 100.0);
        if calibration {
            println!("A/A: both arms are the same command; the gain above is noise, not a change");
        } else {
            match floor {
                None => println!("floor: not calibrated (run --bench-aa; verdict withheld)"),
                Some(f) => {
                    println!("floor: {:.3}%", f * 100.0);
                    println!("verdict: {}", self.verdict(f));
                }
            }
        }
        println!();
    }
}

fn print_keep_rule(floor: f64) {
    println!("keep rule (from the measured A/A floor):");
    println!(
        "  keep a change only if all of: (1) the paired A/B gain clears 1 + {:.3}% \
         (or 1 - {:.3}% for a regression),",
        floor * 100.0,
        floor * 100.0
    );
    println!(
        "  (2) every round's gain agrees with the median's sign, (3) baseline drift is below half the claimed delta,"
    );
    println!(
        "  (4) 3 fresh confirmation runs keep a median above 1 + {:.3}%.",
        floor * 50.0
    );
}

/// Interleave two arms A-B-B-A, swapping which runs first every round.
fn measure(
    a: &Arm,
    b: &Arm,
    rounds: usize,
    placements: usize,
    higher_is_better: bool,
) -> Result<Report> {
    let mut runs = Vec::with_capacity(rounds * 4);
    for round in 0..rounds {
        let placement = round % placements;
        for (position, &side) in order(round).iter().enumerate() {
            let arm = if side == 0 { a } else { b };
            let m = run_once(arm, placement)?;
            runs.push(Run {
                round,
                position,
                arm: side,
                placement,
                metric: m.metric,
                from_child: m.from_child,
                wall: m.wall,
            });
        }
    }
    Ok(Report {
        rounds,
        runs,
        higher_is_better,
    })
}

/// One A-B-B-A block, or B-A-A-B on odd rounds so neither arm always runs first.
fn order(round: usize) -> [usize; 4] {
    if round % 2 == 0 {
        [0, 1, 1, 0]
    } else {
        [1, 0, 0, 1]
    }
}

struct Measured {
    metric: f64,
    from_child: bool,
    wall: f64,
}

fn run_once(arm: &Arm, placement: usize) -> Result<Measured> {
    let started = Instant::now();
    let out = Command::new(&arm.argv[0])
        .args(&arm.argv[1..])
        .env("BENCH_PLACEMENT", placement.to_string())
        .env("BENCH_PAD_MIB", (placement * 8).to_string())
        .output()
        .with_context(|| format!("spawn arm {}: {}", arm.name, arm.argv.join(" ")))?;
    let wall = started.elapsed().as_secs_f64();
    ensure!(
        out.status.success(),
        "arm {} failed ({}): {}{}",
        arm.name,
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let child = parse_metric(&text);
    Ok(Measured {
        metric: child.unwrap_or(wall),
        from_child: child.is_some(),
        wall,
    })
}

/// The last `metric=<number>` / `bench_metric=<number>` line, if any.
fn parse_metric(text: &str) -> Option<f64> {
    text.lines()
        .filter_map(|line| {
            let line = line.trim();
            let rest = line
                .strip_prefix("bench_metric=")
                .or_else(|| line.strip_prefix("metric="))?;
            rest.split_whitespace().next()?.parse().ok()
        })
        .last()
}

fn parse_arm(spec: &str, index: usize) -> Result<Arm> {
    let (name, command) = match spec.split_once('=') {
        Some((name, rest)) if !name.is_empty() && !name.contains(char::is_whitespace) => {
            (name.to_string(), rest.to_string())
        }
        _ => (
            if index == 0 { "A" } else { "B" }.to_string(),
            spec.to_string(),
        ),
    };
    let argv = split_command(&command)?;
    Ok(Arm { name, argv })
}

/// Whitespace split with single and double quotes; no escapes, no shell.
fn split_command(s: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut started = false;
    for c in s.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {
                cur.push(c);
                started = true;
            }
            None if c == '\'' || c == '"' => {
                quote = Some(c);
                started = true;
            }
            None if c.is_whitespace() => {
                if started {
                    out.push(std::mem::take(&mut cur));
                    started = false;
                }
            }
            None => {
                cur.push(c);
                started = true;
            }
        }
    }
    ensure!(quote.is_none(), "unterminated quote in arm command: {s}");
    if started {
        out.push(cur);
    }
    ensure!(!out.is_empty(), "empty arm command");
    Ok(out)
}

/// Upper median, matching the corpus's `passes[len / 2]` after sorting.
fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn gate(a: &Path, b: &Path) -> Result<()> {
    println!("== determinism gate (bit-exact) ==");
    println!("A: {}\nB: {}", a.display(), b.display());
    let da = load_dir(a).with_context(|| format!("load {}", a.display()))?;
    let db = load_dir(b).with_context(|| format!("load {}", b.display()))?;
    let report = compare(&da, &db, Tolerance::EXACT);
    print!("{report}");
    println!(
        "note: this gate is for same-process, same-state dumps. Greedy T=0 is not\n\
         reproducible across processes in general (MoE routing, RAM-fetched experts\n\
         and reduction order differ), so a cross-process mismatch is not by itself a\n\
         determinism bug: pin the trajectory or compare with a tolerance."
    );
    ensure!(
        report.ok(),
        "determinism gate: dumps differ ({} tensors compared)",
        report.diffs.len()
    );
    println!("verdict: IDENTICAL ({} tensors)", report.diffs.len());
    Ok(())
}

struct EnvRecord {
    argv: Vec<String>,
    exe: String,
    exe_sha256: String,
    cpu_set: String,
    hardware_threads: usize,
    threads: String,
    model: String,
    governor: String,
    loadavg: String,
}

fn capture_env(opts: &Options<'_>) -> EnvRecord {
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    let exe_sha256 = std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .map(|bytes| {
            let mut h = Sha256::new();
            h.update(&bytes);
            hex::encode(h.finalize())
        })
        .unwrap_or_else(|| "unavailable".to_string());
    let cpu_set = read_trim("/proc/self/status")
        .and_then(|s| {
            s.lines().find_map(|l| {
                l.strip_prefix("Cpus_allowed_list:")
                    .map(|v| v.trim().to_string())
            })
        })
        .unwrap_or_else(|| "unknown".to_string());
    let governor = read_trim("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        .unwrap_or_else(|| "unknown".to_string());
    let loadavg = read_trim("/proc/loadavg")
        .and_then(|s| s.split_whitespace().next().map(str::to_string))
        .unwrap_or_else(|| "unknown".to_string());
    EnvRecord {
        argv: std::env::args().collect(),
        exe,
        exe_sha256,
        cpu_set,
        hardware_threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0),
        threads: match opts.cpu_threads {
            Some(n) => n.to_string(),
            None => format!(
                "auto ({} hardware threads)",
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(0)
            ),
        },
        model: opts
            .model
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "default".to_string()),
        governor,
        loadavg,
    }
}

fn read_trim(path: &str) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
}

fn print_env(opts: &Options<'_>) {
    let e = capture_env(opts);
    println!("== environment ==");
    println!("argv: {}", e.argv.join(" "));
    println!("exe: {} sha256 {}", e.exe, e.exe_sha256);
    println!(
        "cpu set: {} ({} hardware threads)",
        e.cpu_set, e.hardware_threads
    );
    println!("thread budget: {}", e.threads);
    println!("model: {}", e.model);
    println!("governor: {} loadavg: {}", e.governor, e.loadavg);
    if let Ok(load) = e.loadavg.parse::<f64>() {
        if load > 1.0 {
            eprintln!(
                "warning: load average {load:.2} > 1 - another job may be running; \
                 benchmark results are not comparable under load"
            );
        }
    }
    println!();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(round: usize, arm: usize, metric: f64) -> Run {
        Run {
            round,
            position: 0,
            arm,
            placement: 0,
            metric,
            from_child: true,
            wall: metric,
        }
    }

    #[test]
    fn abba_order_swaps_every_round() {
        assert_eq!(order(0), [0, 1, 1, 0]);
        assert_eq!(order(1), [1, 0, 0, 1]);
        assert_eq!(order(2), [0, 1, 1, 0]);
    }

    #[test]
    fn arm_spec_parsing() {
        let a = parse_arm("A=./bin --bench", 0).unwrap();
        assert_eq!(a.name, "A");
        assert_eq!(a.argv, ["./bin", "--bench"]);
        let b = parse_arm("env FOO=1 ./bin --bench", 1).unwrap();
        assert_eq!(b.name, "B");
        assert_eq!(b.argv, ["env", "FOO=1", "./bin", "--bench"]);
        let q = parse_arm(r#"A=./bin --prompt "two words""#, 0).unwrap();
        assert_eq!(q.argv, ["./bin", "--prompt", "two words"]);
        assert!(parse_arm("A=./bin 'unterminated", 0).is_err());
        assert!(parse_arm("A=", 0).is_err());
    }

    #[test]
    fn metric_is_the_last_matching_line() {
        let text = "noise\nmetric=1.5 us\nmore\nbench_metric=2.25\nmetric=not-a-number\n";
        assert_eq!(parse_metric(text), Some(2.25));
        assert_eq!(parse_metric("metric=3\n"), Some(3.0));
        assert_eq!(parse_metric("nothing here"), None);
        assert_eq!(parse_metric("xmetric=3"), None);
    }

    #[test]
    fn median_uses_the_upper_middle() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 3.0);
        assert!(median(&[]).is_nan());
    }

    #[test]
    fn aa_floor_is_twice_the_worst_deviation_with_a_minimum() {
        // A/A B/A ratios 1.000, 1.004, 0.997; a cost metric turns them into gains
        // 1.000, 0.996016, 1.003009 -> worst deviation 1 - 1/1.004 -> floor 2x that.
        let runs = vec![
            run(0, 0, 100.0),
            run(0, 1, 100.0),
            run(1, 0, 100.0),
            run(1, 1, 100.4),
            run(2, 0, 100.0),
            run(2, 1, 99.7),
        ];
        let report = Report {
            rounds: 3,
            runs,
            higher_is_better: false,
        };
        let (floor, dev) = report.aa_floor();
        let worst = 1.0 - 1.0 / 1.004;
        assert!((dev - worst).abs() < 1e-12);
        assert!((floor - 2.0 * worst).abs() < 1e-12);
        // A perfectly stable A/A still gets the 0.3% minimum.
        let stable = Report {
            rounds: 2,
            runs: vec![
                run(0, 0, 10.0),
                run(0, 1, 10.0),
                run(1, 0, 10.0),
                run(1, 1, 10.0),
            ],
            higher_is_better: false,
        };
        assert_eq!(stable.aa_floor(), (0.003, 0.0));
    }

    #[test]
    fn gain_follows_the_metric_direction() {
        // B's metric is 90% of A's: a 10% win as a cost, a 10% loss as throughput.
        let mk = || vec![run(0, 0, 100.0), run(0, 1, 90.0)];
        let cost = Report {
            rounds: 1,
            runs: mk(),
            higher_is_better: false,
        };
        assert!((cost.gain() - 1.0 / 0.9).abs() < 1e-12);
        let throughput = Report {
            rounds: 1,
            runs: mk(),
            higher_is_better: true,
        };
        assert!((throughput.gain() - 0.9).abs() < 1e-12);
    }

    #[test]
    fn verdict_needs_a_floor_agreement_and_a_stable_baseline() {
        let mk = |b: [f64; 2]| Report {
            rounds: 2,
            runs: vec![
                run(0, 0, 100.0),
                run(0, 1, b[0]),
                run(1, 0, 100.0),
                run(1, 1, b[1]),
            ],
            higher_is_better: false,
        };
        assert!(mk([90.0, 90.0]).verdict(0.003).starts_with("KEEP B"));
        assert!(mk([100.1, 100.1]).verdict(0.003).starts_with("NEUTRAL"));
        // One round wins, the other loses: no keep even though the arms' medians differ.
        let mixed = mk([90.0, 110.0]);
        assert!(mixed.gain() < 1.0);
        assert!(mixed.verdict(0.003).contains("rounds disagree"));
    }

    #[test]
    fn drift_refuses_a_winner_when_it_exceeds_half_the_delta() {
        // B is 2% faster, but A drifts 2% across rounds: no winner.
        let runs = vec![
            run(0, 0, 100.0),
            run(0, 1, 98.0),
            run(1, 0, 101.0),
            run(1, 1, 99.0),
            run(2, 0, 102.0),
            run(2, 1, 100.0),
        ];
        let report = Report {
            rounds: 3,
            runs,
            higher_is_better: false,
        };
        let drift = report.baseline_drift();
        assert!(drift > 0.01, "drift {drift}");
        let delta = (report.gain() - 1.0).abs();
        assert!(drift > delta / 2.0);
        assert!(report.verdict(0.003).starts_with("INCONCLUSIVE"));
    }

    #[test]
    fn measure_labels_both_sides_of_an_identical_arm() {
        let arm = parse_arm(r#"A=sh -c "echo bench_metric=42""#, 0).unwrap();
        let report = measure(&arm, &arm, 2, 2, false).unwrap();
        assert_eq!(report.runs.len(), 8);
        assert_eq!(report.arm_runs(0).len(), 4);
        assert_eq!(report.arm_runs(1).len(), 4);
        assert!((report.ratio() - 1.0).abs() < 1e-12);
        assert_eq!(report.aa_floor(), (0.003, 0.0));
        // Placements cycle with the round even when both arms are one command.
        assert_eq!(report.runs[0].placement, 0);
        assert_eq!(report.runs[4].placement, 1);
        assert!(report.runs.iter().all(|r| r.from_child && r.metric == 42.0));
    }

    #[test]
    fn ratio_and_drift_of_a_stable_pair() {
        let runs = vec![
            run(0, 0, 100.0),
            run(0, 1, 90.0),
            run(1, 0, 100.0),
            run(1, 1, 90.0),
        ];
        let report = Report {
            rounds: 2,
            runs,
            higher_is_better: false,
        };
        assert!((report.ratio() - 0.9).abs() < 1e-12);
        assert!((report.gain() - 1.0 / 0.9).abs() < 1e-12);
        assert_eq!(report.baseline_drift(), 0.0);
        assert_eq!(report.pair_gains(), vec![1.0 / 0.9, 1.0 / 0.9]);
    }
}
