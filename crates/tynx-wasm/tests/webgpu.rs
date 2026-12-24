#![cfg(all(target_arch = "wasm32", feature = "webgpu"))]

mod common;

use std::{
    pin::pin,
    task::{Context, Poll, Waker},
};

use tynx_wasm::{WasmSession, WasmTensor};
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

/// `y = NonZero(x)`, whose run waits for the values of `x`.
const NON_ZERO_MODEL: &[u8] = &[
    0x08, 0x07, 0x3a, 0x42, 0x0a, 0x0f, 0x0a, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x07, 0x4e, 0x6f,
    0x6e, 0x5a, 0x65, 0x72, 0x6f, 0x12, 0x08, 0x6e, 0x6f, 0x6e, 0x5f, 0x7a, 0x65, 0x72, 0x6f, 0x5a,
    0x0f, 0x0a, 0x01, 0x78, 0x12, 0x0a, 0x0a, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0a, 0x02, 0x08, 0x03,
    0x62, 0x14, 0x0a, 0x01, 0x79, 0x12, 0x0f, 0x0a, 0x0d, 0x08, 0x07, 0x12, 0x09, 0x0a, 0x02, 0x08,
    0x01, 0x0a, 0x03, 0x12, 0x01, 0x6e, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d,
];

/// `y = Cast(x)` from bytes to floats, the first step of many image models.
const BYTES_MODEL: &[u8] = &[
    0x08, 0x07, 0x3a, 0x41, 0x0a, 0x17, 0x0a, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x04, 0x43, 0x61,
    0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x12, 0x04, 0x63,
    0x61, 0x73, 0x74, 0x5a, 0x0f, 0x0a, 0x01, 0x78, 0x12, 0x0a, 0x0a, 0x08, 0x08, 0x02, 0x12, 0x04,
    0x0a, 0x02, 0x08, 0x03, 0x62, 0x0f, 0x0a, 0x01, 0x79, 0x12, 0x0a, 0x0a, 0x08, 0x08, 0x01, 0x12,
    0x04, 0x0a, 0x02, 0x08, 0x03, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d,
];

/// `y = ReduceSum(x)` over all values.
const SUM_MODEL: &[u8] = &[
    0x08, 0x08, 0x3a, 0x46, 0x0a, 0x22, 0x0a, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x09, 0x52, 0x65,
    0x64, 0x75, 0x63, 0x65, 0x53, 0x75, 0x6d, 0x2a, 0x0f, 0x0a, 0x08, 0x6b, 0x65, 0x65, 0x70, 0x64,
    0x69, 0x6d, 0x73, 0x18, 0x00, 0xa0, 0x01, 0x02, 0x12, 0x01, 0x67, 0x5a, 0x10, 0x0a, 0x01, 0x78,
    0x12, 0x0b, 0x0a, 0x09, 0x08, 0x01, 0x12, 0x05, 0x0a, 0x03, 0x12, 0x01, 0x6e, 0x62, 0x0b, 0x0a,
    0x01, 0x79, 0x12, 0x06, 0x0a, 0x04, 0x08, 0x01, 0x12, 0x00, 0x42, 0x02, 0x10, 0x0d,
];

#[wasm_bindgen_test]
async fn runs_onnx_on_swiftshader_webgpu() {
    // The second session reuses the WebGPU runtime the first one registered.
    for _ in 0..2 {
        let session = WasmSession::with_webgpu(common::SIGN_MODEL)
            .await
            .expect("create WebGPU session");
        let output = session
            .run(vec![-2.0, 0.0, 3.0], vec![3])
            .await
            .expect("run Sign model");

        assert_eq!(output, [-1.0, 0.0, 1.0]);
    }
}

#[wasm_bindgen_test]
async fn runs_named_tensors_on_webgpu() {
    let session = WasmSession::with_webgpu(common::SIGN_MODEL)
        .await
        .expect("create WebGPU session");

    common::runs_named_tensors(&session).await;
}

/// A dropped read must not leave its staging buffer behind for the next read of that size.
#[wasm_bindgen_test]
async fn a_dropped_run_does_not_break_later_ones() {
    let session = WasmSession::with_webgpu(NON_ZERO_MODEL)
        .await
        .expect("create WebGPU session");
    let run = || {
        let bytes = [2.0_f32, 0.0, 3.0].iter().flat_map(|x| x.to_le_bytes());
        let input = WasmTensor::new("float32", bytes.collect(), &[3]).unwrap();
        session.run_tensors(vec!["x".to_string()], vec![input])
    };

    for _ in 0..5 {
        let mut dropped = pin!(run());
        let mut context = Context::from_waker(Waker::noop());
        if let Poll::Ready(outputs) = dropped.as_mut().poll(&mut context) {
            panic!("a run ended without waiting: {:?}", outputs.err());
        }
    }

    for _ in 0..2 {
        let outputs = run().await.expect("run after dropped ones");
        let positions = [0_i64, 2].iter().flat_map(|x| x.to_le_bytes());
        assert_eq!(outputs[0].dims(), [1, 2]);
        assert_eq!(outputs[0].bytes(), positions.collect::<Vec<_>>());
    }
}

/// WebGPU has no 8-bit integers, so the bytes become floats before they reach it.
#[wasm_bindgen_test]
async fn takes_an_image_of_bytes() {
    let session = WasmSession::with_webgpu(BYTES_MODEL)
        .await
        .expect("create WebGPU session");
    let image = WasmTensor::new("uint8", vec![0, 128, 255], &[3]).unwrap();

    let outputs = session
        .run_tensors(vec!["x".to_string()], vec![image])
        .await
        .expect("run Cast model");

    let floats = [0.0_f32, 128.0, 255.0].iter().flat_map(|x| x.to_le_bytes());
    assert_eq!(outputs[0].element_type(), "float32");
    assert_eq!(outputs[0].bytes(), floats.collect::<Vec<_>>());
}

/// A 32-bit float cannot count on from 16,777,216, so the ones are lost if they are added to it one
/// after the other.
#[wasm_bindgen_test]
async fn a_long_sum_keeps_its_digits() {
    let session = WasmSession::with_webgpu(SUM_MODEL)
        .await
        .expect("create WebGPU session");
    let mut values = vec![1.0; 1 << 16];
    values[0] = 16_777_216.0;

    let output = session
        .run(values, vec![1 << 16])
        .await
        .expect("run ReduceSum model");

    let missing = 16_777_216 + (1 << 16) - 1 - output[0] as i64;
    // Only those that are added in one step with the large number: a row of 256
    assert!(missing.abs() < 256, "{missing} are missing");
}
