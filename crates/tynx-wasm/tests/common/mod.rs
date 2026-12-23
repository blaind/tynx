use tynx_wasm::{WasmSession, WasmTensor};

pub const SIGN_MODEL: &[u8] = &[
    0x08, 0x07, 0x12, 0x0c, 0x62, 0x61, 0x63, 0x6b, 0x65, 0x6e, 0x64, 0x2d, 0x74, 0x65, 0x73, 0x74,
    0x3a, 0x3b, 0x0a, 0x0c, 0x0a, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x04, 0x53, 0x69, 0x67, 0x6e,
    0x12, 0x09, 0x74, 0x65, 0x73, 0x74, 0x5f, 0x73, 0x69, 0x67, 0x6e, 0x5a, 0x0f, 0x0a, 0x01, 0x78,
    0x12, 0x0a, 0x0a, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0a, 0x02, 0x08, 0x0b, 0x62, 0x0f, 0x0a, 0x01,
    0x79, 0x12, 0x0a, 0x0a, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0a, 0x02, 0x08, 0x0b, 0x42, 0x04, 0x0a,
    0x00, 0x10, 0x0d,
];

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Named tensors go in and come out with their types and dimensions, and wrong ones are errors.
pub async fn runs_named_tensors(session: &WasmSession) {
    let tensor = |kind: &str, bytes: Vec<u8>, dims: &[u32]| WasmTensor::new(kind, bytes, dims);
    let values = floats(&[-2.0, 0.0, 3.0]);
    let run =
        |name: &str, tensor: WasmTensor| session.run_tensors(vec![name.to_string()], vec![tensor]);

    let input = tensor("float32", values.clone(), &[3]).unwrap();
    let outputs = run("x", input).await.expect("run Sign model");

    assert_eq!(session.input_types(), ["float32"]);
    assert_eq!(session.output_types(), ["float32"]);
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].element_type(), "float32");
    assert_eq!(outputs[0].dims(), [3]);
    assert_eq!(outputs[0].bytes(), floats(&[-1.0, 0.0, 1.0]));

    let input = || tensor("float32", values.clone(), &[3]).unwrap();
    assert!(run("y", input()).await.is_err());
    assert!(
        run("x", tensor("int32", values.clone(), &[3]).unwrap())
            .await
            .is_err()
    );
    assert!(session.run_tensors(Vec::new(), Vec::new()).await.is_err());
    assert!(tensor("float32", values.clone(), &[4]).is_err());
    assert!(tensor("text", values.clone(), &[3]).is_err());
}
