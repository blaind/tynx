//! Flex must round the convolution result once, after accumulating the products.
#![cfg(feature = "flex")]

mod common;

use burn::tensor::{DType, Device, TensorData};
use common::*;
use half::f16;

fn half(name: &'static str, dims: &[usize], values: &[f32]) -> Tensor {
    let data = values
        .iter()
        .copied()
        .map(f16::from_f32)
        .collect::<Vec<_>>();
    Tensor {
        name,
        data: TensorData::new(data, dims),
    }
}

fn convolution(
    rank: usize,
    op: &'static str,
    values: &[f32],
    weights: &[f32],
    bias: Option<f32>,
) -> Model {
    let mut shape = vec![1; rank];
    // Sum over input channels for the transpose and over space for the forward pass.
    let axis = if op == "Conv" { rank - 1 } else { 1 };
    shape[axis] = values.len();
    let mut kernel = shape.clone();
    if op == "ConvTranspose" {
        kernel.swap(0, 1);
    }
    let mut constants = vec![half("w", &kernel, weights)];
    let mut names = vec!["x", "w"];
    if let Some(bias) = bias {
        constants.push(half("b", &[1], &[bias]));
        names.push("b");
    }
    Model {
        name: op,
        inputs: vec![half("x", &shape, values)],
        constants,
        nodes: vec![node(op, &names, &["y"])],
        outputs: vec![("y", FLOAT16, rank)],
    }
}

#[test]
fn half_convolutions_accumulate_in_single_precision() {
    let device = Device::flex();
    for rank in 3..=5 {
        for op in ["Conv", "ConvTranspose"] {
            for (values, weights, bias, expected) in [
                (&[2048., 1., 1., -2048.][..], &[1.; 4][..], Some(0.25), 2.25),
                (&[256., -256., 1.][..], &[256., 256., 1.][..], None, 1.),
            ] {
                let model = convolution(rank, op, values, weights, bias);
                let session = model.prepare(&device);
                let mut outputs = session.run(model.env(&device)).unwrap();
                let y = outputs
                    .remove("y")
                    .unwrap()
                    .into_tensor()
                    .unwrap()
                    .into_data();
                assert_eq!(y.dtype(), DType::F16);
                assert_eq!(y.shape().to_vec(), vec![1; rank]);
                assert_eq!(
                    y.iter::<f32>().collect::<Vec<_>>(),
                    [expected],
                    "{op} rank {rank}"
                );
            }
        }
    }
}
