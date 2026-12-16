//! Replay a witness. Optionally remove chunks, then simplify bytes while
//! preserving the complete set of observed failures and the expected fault kind.
use serde_json::{json, Value};
use std::{env, fs};
use synbit_fuzz::Worker;

fn signature(evidence: &Value) -> Value {
    json!([
        evidence["issues"],
        evidence["expected_fault"]["kind"],
        evidence["python"]["fault"]["kind"],
        evidence["rust"]["fault"]["kind"]
    ])
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(
        args.len() == 3 || (args.len() == 5 && args[3] == "--minimize"),
        "replay TARGET FILE [--minimize OUTPUT]"
    );
    let target = &args[1];
    let mut input = fs::read(&args[2]).unwrap();
    match target.as_str() {
        "decode" => return synbit_fuzz::decode(&input),
        "verify" => return synbit_fuzz::verify(&input),
        _ => {}
    }
    let mut worker = Worker::new("replay");
    if args.len() == 5 {
        let initial = worker.run(target, &input);
        assert!(!initial["issues"].as_array().unwrap().is_empty());
        let wanted = signature(&initial);
        let mut width = input.len() / 2;
        while width != 0 {
            let mut start = 0;
            while input.len() > width && start + width <= input.len() {
                let mut smaller = input.clone();
                smaller.drain(start..start + width);
                if signature(&worker.run(target, &smaller)) == wanted {
                    input = smaller;
                } else {
                    start += 1;
                }
            }
            width /= 2;
        }
        for i in 0..input.len() {
            for bit in (0..8).rev() {
                let mut smaller = input.clone();
                smaller[i] &= !(1 << bit);
                if smaller != input && signature(&worker.run(target, &smaller)) == wanted {
                    input = smaller;
                }
            }
        }
        fs::write(&args[4], &input).unwrap();
    }
    println!("{}", worker.run(target, &input));
}
