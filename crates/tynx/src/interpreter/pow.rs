//! ONNX Pow execution.

use burn::tensor::{DType, Device};
use onnx_ir::node::pow::PowNode;

use super::{Env, resolve};
use crate::{DynInt, DynTensor, Result, Scalar, TynxError, Value};

pub(super) fn pow(node: &PowNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let base = resolve::at(env, &node.name, &node.inputs, 0, device)?;
    let exponent = resolve::at(env, &node.name, &node.inputs, 1, device)?;

    let output = match (base, exponent) {
        (Value::Tensor(base), Value::Tensor(exponent)) => {
            Value::Tensor(base.powf_broadcast(exponent)?)
        }
        (Value::Tensor(base), Value::Int(exponent)) => {
            let dtype = base.dtype();
            Value::Tensor(base.powf_broadcast(exponent.to_float(dtype))?)
        }
        (Value::Tensor(base), Value::Scalar(exponent)) => Value::Tensor(match exponent {
            Scalar::F64(exponent) => base.powf_scalar(exponent),
            exponent => base.powi_scalar(scalar_as_i64(exponent)),
        }),
        (Value::Int(base), Value::Int(exponent)) => Value::Int(base.powi_broadcast(exponent)?),
        (Value::Int(base), Value::Tensor(exponent)) => {
            Value::Int(raise_integers_to_float_exponents(base, exponent)?)
        }
        (Value::Int(base), Value::Scalar(exponent)) => match exponent {
            Scalar::F64(exponent) if !fits_integer_power(exponent) => {
                let output_dtype = base.dtype();
                Value::Int(
                    base.to_float(DType::F64)
                        .powf_scalar(exponent)
                        .to_int(output_dtype),
                )
            }
            exponent => Value::Int(base.powi_scalar(scalar_as_i64(exponent))),
        },
        (Value::Scalar(base), Value::Scalar(exponent)) => {
            Value::Scalar(pow_scalars(base, exponent))
        }
        (base, exponent) => {
            return Err(TynxError::TypeMismatch(format!(
                "unsupported Pow operands: {base:?} and {exponent:?}"
            )));
        }
    };

    Ok(vec![output])
}

/// Raise integer bases to floating-point exponents, truncating the result as ONNX does.
///
/// Whole non-negative exponents use exact integer powers. A GPU `pow` is accurate only to a few
/// ULP, so truncating its `5^3 = 124.99998` would return 124.
fn raise_integers_to_float_exponents(base: DynInt, exponent: DynTensor) -> Result<DynInt> {
    let output_dtype = base.dtype();
    let whole = exponent
        .clone()
        .equal_broadcast(exponent.clone().floor())?
        .and_broadcast(exponent.clone().greater_equal_scalar(0.0))?;
    let exact = base
        .clone()
        .powi_broadcast(exponent.clone().clip(Some(0.0), None).to_int(output_dtype))?;
    let truncated = base
        .to_float(exponent.dtype())
        .powf_broadcast(exponent)?
        .to_int(output_dtype);
    DynInt::where_select(whole, exact, truncated)
}

/// Burn's scalar integer power takes an `i32` exponent and panics beyond it.
fn fits_integer_power(exponent: f64) -> bool {
    (0.0..=f64::from(i32::MAX)).contains(&exponent) && exponent.fract() == 0.0
}

fn scalar_as_i64(value: Scalar) -> i64 {
    match value {
        Scalar::F64(value) => value as i64,
        Scalar::I64(value) => value,
        Scalar::U64(value) => value.min(i64::MAX as u64) as i64,
        Scalar::Bool(value) => i64::from(value),
    }
}

fn pow_scalars(base: Scalar, exponent: Scalar) -> Scalar {
    let exponent = exponent.as_f64();
    match base {
        Scalar::F64(base) => Scalar::F64(base.powf(exponent)),
        Scalar::I64(base) => Scalar::I64((base as f64).powf(exponent) as i64),
        Scalar::U64(base) => Scalar::U64((base as f64).powf(exponent) as u64),
        Scalar::Bool(base) => Scalar::Bool(base && exponent != 0.0),
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{TensorData, Tolerance};
    use onnx_ir::{DType, node::pow::PowNodeBuilder};

    use super::*;
    use crate::tensor::device_support::test_devices;

    #[test]
    fn raises_float_tensor_to_broadcast_exponents() {
        let node = PowNodeBuilder::new("pow")
            .input_tensor("base", 2, DType::F32)
            .input_tensor("exponent", 1, DType::F32)
            .output_tensor("output", 2, DType::F32)
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "base".to_string(),
            Value::from_tensor_data(
                TensorData::new(vec![2.0_f32, 3.0, 4.0, 5.0], [2, 2]),
                2,
                &device,
            )
            .unwrap(),
        );
        env.insert(
            "exponent".to_string(),
            Value::from_tensor_data(TensorData::new(vec![2.0_f32, 3.0], [2]), 1, &device).unwrap(),
        );

        let output = pow(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data();

        // ONNX gives Pow no accuracy bound and its backend tests compare it with rtol 1e-3. WGSL
        // and SPIR-V `pow` is exp2(y * log2(x)) within several ULP (3^3 is 27.000002 on Vulkan).
        output.assert_approx_eq::<f32>(
            &TensorData::new(vec![4.0_f32, 27.0, 16.0, 125.0], [2, 2]),
            Tolerance::relative(1e-5),
        );
    }

    #[test]
    fn raises_integers_to_whole_float_exponents_exactly() {
        let node = PowNodeBuilder::new("pow")
            .input_tensor("base", 1, DType::I64)
            .input_tensor("exponent", 1, DType::F32)
            .output_tensor("output", 1, DType::I64)
            .build();
        for device in test_devices() {
            let mut env = Env::new();
            env.insert(
                "base".to_string(),
                Value::from_tensor_data(
                    TensorData::new(vec![2_i64, 5, 10, 12, -3, 7, 3], [7]),
                    1,
                    &device,
                )
                .unwrap(),
            );
            env.insert(
                "exponent".to_string(),
                Value::from_tensor_data(
                    TensorData::new(vec![0.5_f32, 3.0, 3.0, 3.0, 3.0, -1.0, 2.5], [7]),
                    1,
                    &device,
                )
                .unwrap(),
            );

            let output = pow(&node, &env, &device)
                .unwrap()
                .pop()
                .unwrap()
                .into_int()
                .unwrap();

            assert_eq!(output.dtype(), DType::I64);
            // Fractional and negative exponents truncate toward zero: 2^0.5, 7^-1, 3^2.5.
            assert_eq!(
                output.into_data().iter::<i64>().collect::<Vec<_>>(),
                [1, 125, 1000, 1728, -27, 0, 15]
            );
        }
    }

    #[test]
    fn raises_integers_to_a_whole_float_scalar_exactly() {
        let node = PowNodeBuilder::new("pow")
            .input_tensor("base", 1, DType::I64)
            .input_scalar("exponent", DType::F32)
            .output_tensor("output", 1, DType::I64)
            .build();
        for device in test_devices() {
            let mut env = Env::new();
            env.insert(
                "base".to_string(),
                Value::from_tensor_data(TensorData::new(vec![5_i64, 12, -3], [3]), 1, &device)
                    .unwrap(),
            );
            env.insert("exponent".to_string(), Value::Scalar(Scalar::F64(3.0)));

            let output = pow(&node, &env, &device)
                .unwrap()
                .pop()
                .unwrap()
                .into_int()
                .unwrap();

            assert_eq!(
                output.into_data().iter::<i64>().collect::<Vec<_>>(),
                [125, 1728, -27]
            );
        }
    }

    #[test]
    fn keeps_the_float_power_for_scalar_exponents_beyond_i32() {
        let node = PowNodeBuilder::new("pow")
            .input_tensor("base", 1, DType::I64)
            .input_scalar("exponent", DType::F32)
            .output_tensor("output", 1, DType::I64)
            .build();
        // WGPU float64 `pow` kernels crash the NVIDIA driver, so this runs on Flex only.
        let device = Device::flex();
        let mut env = Env::new();
        env.insert(
            "base".to_string(),
            Value::from_tensor_data(TensorData::new(vec![1_i64, 0, -1], [3]), 1, &device).unwrap(),
        );
        env.insert("exponent".to_string(), Value::Scalar(Scalar::F64(4e9)));

        let output = pow(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_int()
            .unwrap();

        assert_eq!(
            output.into_data().iter::<i64>().collect::<Vec<_>>(),
            [1, 0, 1]
        );
    }
}
