use std::io::{self, Read};
fn main() {
    let mut input = String::new();
    let result = io::stdin()
        .read_to_string(&mut input)
        .map_err(|e| e.to_string())
        .and_then(|_| synbit_core::dispatch(&input));
    match result {
        Ok(value) => println!("{}", serde_json::json!({"ok": value})),
        Err(error) => {
            eprintln!("{}", serde_json::json!({"error": error}));
            std::process::exit(1);
        }
    }
}
