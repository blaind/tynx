//! The default device is chosen once per process, so each test starts one of its own.
#![cfg(all(
    any(feature = "wgpu", feature = "vulkan"),
    feature = "flex",
    not(target_family = "wasm")
))]

use std::{env, process::Command};

use burn::tensor::{Device, Distribution, Tensor};

/// CubeCL refuses this before it looks for a graphics card, so the setup fails on every computer.
const BROKEN: (&str, &str) = ("CUBECL_WGPU_MAX_TASKS", "0");

/// What an ignored test of this file writes to the error output if no GPU can be set up.
fn without_a_gpu(test: &str) -> String {
    let output = Command::new(env::current_exe().unwrap())
        .args(["--exact", test, "--ignored", "--nocapture"])
        .env(BROKEN.0, BROKEN.1)
        .output()
        .unwrap();
    let written = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{written}");
    let ran = String::from_utf8(output.stdout).unwrap();
    assert!(ran.contains("1 passed"), "{ran}");
    written
}

#[test]
fn a_gpu_that_cannot_be_set_up_is_replaced_by_the_cpu() {
    let written = without_a_gpu("compute_twice_on_the_default_device");
    let warnings: Vec<_> = written
        .lines()
        .filter(|line| line.contains("tynx"))
        .collect();
    assert_eq!(warnings.len(), 1, "{written}");
    let start = "tynx: no usable GPU device found; falling back to the Flex CPU backend (tried ";
    assert!(warnings[0].starts_with(start), "{written}");
    let reason = "tasks_max must be greater than zero)";
    assert!(warnings[0].ends_with(reason), "{written}");
}

#[test]
#[ignore = "started by the test above"]
fn compute_twice_on_the_default_device() {
    for _ in 0..2 {
        let device = tynx::default_device();
        assert_eq!(device, Device::flex());
        let sum = Tensor::<1>::ones([3], &device).sum();
        assert_eq!(sum.into_scalar::<f32>(), 3.0);
    }
}

/// The fallback would tell that a device was asked for.
#[test]
fn a_seed_creates_no_device() {
    let written = without_a_gpu("the_same_seed_gives_the_same_numbers");
    assert!(!written.contains("tynx"), "{written}");
}

#[test]
#[ignore = "started by the test above"]
fn the_same_seed_gives_the_same_numbers() {
    let numbers = |seed| {
        tynx::seed(seed);
        let random = Tensor::<1>::random([8], Distribution::Default, &Device::flex());
        random.into_data()
    };
    assert_eq!(numbers(7), numbers(7));
    assert_ne!(numbers(7), numbers(8));
}
