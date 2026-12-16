#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    synbit_fuzz::execute("fault_semantics", data);
});
