mod generate;

use generate::{generate, word};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};
use synbit_core::{cpu, progfile, Program};

fn round_trip(program: &Program) {
    let bytes = progfile::encode(program).unwrap();
    assert_eq!(progfile::decode(&bytes).unwrap(), *program);
}

pub fn decode(data: &[u8]) {
    // Always test the exact stream, including damaged headers and CRCs.
    if let Ok(p) = progfile::decode(data) {
        round_trip(&p);
    }
    // Also exercise the parser beyond the checksum, even with an empty corpus.
    let mut bytes = progfile::encode(&generate(data, false).program).unwrap();
    let end = bytes.len() - 4;
    let index = word(data, 0) as usize % end;
    bytes[index] ^= data.last().copied().unwrap_or(0);
    let mut crc = !0u32;
    for byte in &bytes[..end] {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb88320 } else { 0 };
        }
    }
    bytes[end..].copy_from_slice(&(!crc).to_le_bytes());
    if let Ok(p) = progfile::decode(&bytes) {
        round_trip(&p);
    }
}

pub fn verify(data: &[u8]) {
    let mut p = generate(data, false).program;
    synbit_core::verify(&p).unwrap();
    let n = word(data, 1);
    let i = n as usize % p.code.len();
    let count = (n % 20) as usize;
    match data.first().copied().unwrap_or(0) % 12 {
        0 => p.code = data.chunks(4).map(|chunk| word(chunk, 0)).collect(),
        1 => p.code[i] = word(data, 5),
        2 => p.n_regs = (n % 260) as usize,
        3 => p.budget = n,
        4 => p.scalars = vec!["u32".into(); count],
        5 => p.arrays = vec!["i32".into(); count],
        6 => p.shared = vec![word(data, 5) % 4098; count],
        7 => p.arrays[0] = "f32".into(),
        8 => p.returns = if n & 1 == 0 { "none" } else { "unknown" }.into(),
        9 => p.consts.truncate(count),
        10 => p.code.resize(if n & 1 == 0 { 65535 } else { 65536 }, 41),
        _ => p.code[i] ^= n,
    }
    if synbit_core::verify(&p).is_ok() {
        round_trip(&p);
    }
}

pub struct Worker {
    process: Child,
    reader: BufReader<ChildStdout>,
    aggregate: bool,
}

impl Worker {
    pub fn new(target: &str) -> Self {
        let root = env::var_os("SYNBIT_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
        let mut cmd = Command::new("python3");
        let aggregate = target != "replay" && env::var_os("SYNBIT_FINDINGS").is_some();
        if !aggregate {
            cmd.env_remove("SYNBIT_FINDINGS");
        }
        let mut process = cmd
            .current_dir(root)
            .args(["-B", "-u", "-c", include_str!("../worker.py"), target])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("start Python reference");
        let reader = BufReader::new(process.stdout.take().unwrap());
        Self {
            process,
            reader,
            aggregate,
        }
    }

    pub fn run(&mut self, target: &str, data: &[u8]) -> Value {
        assert!(matches!(target, "differential" | "fault_semantics"));
        let case = generate(data, target == "fault_semantics");
        synbit_core::verify(&case.program).expect("generator produced invalid input");
        let mut arrays = case.arrays.clone();
        let (out, fault) = match cpu::run(&case.program, case.n, &[], &mut arrays) {
            Ok(out) => (Some(out), Value::Null),
            Err(message) => {
                let (kind, pc) = match message.split_once(" at pc ") {
                    Some(("index out of bounds", pc)) => {
                        ("index out of bounds", Some(pc.parse::<usize>().unwrap()))
                    }
                    None if message == "loop budget exhausted" => ("loop budget exhausted", None),
                    _ => panic!("unexpected CPU error: {message}"),
                };
                (None, json!({"kind":kind, "tid":null, "pc":pc}))
            }
        };
        let request = json!({
            "input":data, "program":case.program, "arrays":case.arrays, "n":case.n,
            "expected_fault":case.expected_fault,
            "rust":{"out":out, "fault":fault, "arrays":arrays}
        });
        let stdin = self.process.stdin.as_mut().unwrap();
        writeln!(stdin, "{request}").unwrap();
        stdin.flush().unwrap();
        let mut response = String::new();
        self.reader.read_line(&mut response).unwrap();
        serde_json::from_str(&response).expect("Python reference did not return a result")
    }
}

thread_local! {
    static WORKER: RefCell<Option<Worker>> = const { RefCell::new(None) };
}

pub fn execute(target: &str, data: &[u8]) {
    WORKER.with(|slot| {
        let mut slot = slot.borrow_mut();
        let worker = slot.get_or_insert_with(|| Worker::new(target));
        let issues = worker.run(target, data);
        for issue in issues.as_array().unwrap() {
            // Exact mismatches are counted and persisted by worker.py in collection
            // mode. Unknown differences and all errors outside this mode abort.
            assert!(
                worker.aggregate
                    && matches!(
                        issue.as_str().unwrap(),
                        "missing_tid"
                            | "missing_pc"
                            | "rust_rollback"
                            | "python_rollback"
                            | "rust_priority"
                            | "python_priority"
                    ),
                "{target}: {issues}"
            );
        }
    });
}
