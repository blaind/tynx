use burn::tensor::{Device, Tensor, activation};
use onnx_ir::node::lstm::{LstmActivationFunction, LstmDirection, LstmNode};

use super::{Env, common};
use crate::{Result, TynxError, Value, session::check_cancelled};

pub(in crate::interpreter) fn lstm(
    node: &LstmNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    if node.config.has_peephole || node.inputs.get(7).is_some_and(|input| !input.is_optional()) {
        return Err(TynxError::UnsupportedOp("LSTM peepholes".to_string()));
    }
    let input = common::required_rank3(env, &node.name, &node.inputs, 0, device)?;
    let weight = common::required_rank3(env, &node.name, &node.inputs, 1, device)?;
    let recurrent = common::required_rank3(env, &node.name, &node.inputs, 2, device)?;
    let bias = common::optional_rank2(env, &node.inputs, 3, device)?;
    let initial_hidden = common::optional_rank3(env, &node.inputs, 5, device)?;
    let initial_cell = common::optional_rank3(env, &node.inputs, 6, device)?;
    let input = common::time_major(input, node.config.batch_first);
    let initial_hidden =
        initial_hidden.map(|value| common::direction_major(value, node.config.batch_first));
    let initial_cell =
        initial_cell.map(|value| common::direction_major(value, node.config.batch_first));
    let [sequence, batch, input_size] = input.dims();
    common::validate_sequence_length("LSTM", sequence)?;
    let lengths = common::sequence_lengths(env, &node.inputs, batch, sequence, device)?;
    let directions = node.config.direction.num_directions();
    let hidden = node.config.hidden_size;
    if hidden == 0 || hidden.checked_mul(8).is_none() {
        return Err(TynxError::Shape(format!(
            "invalid LSTM hidden size {hidden}"
        )));
    }
    if weight.dims() != [directions, 4 * hidden, input_size]
        || recurrent.dims() != [directions, 4 * hidden, hidden]
    {
        return Err(TynxError::Shape(format!(
            "LSTM weights have shapes {:?} and {:?}, expected [{directions}, {}, {input_size}] and [{directions}, {}, {hidden}]",
            weight.dims(),
            recurrent.dims(),
            4 * hidden,
            4 * hidden
        )));
    }
    if let Some(bias) = &bias
        && bias.dims() != [directions, 8 * hidden]
    {
        return Err(TynxError::Shape(format!(
            "LSTM bias has shape {:?}, expected [{directions}, {}]",
            bias.dims(),
            8 * hidden
        )));
    }
    for (name, state) in [("initial_h", &initial_hidden), ("initial_c", &initial_cell)] {
        if let Some(state) = state
            && state.dims() != [directions, batch, hidden]
        {
            return Err(TynxError::Shape(format!(
                "LSTM {name} has shape {:?}, expected [{directions}, {batch}, {hidden}]",
                state.dims()
            )));
        }
    }

    let states = [sequence, directions, batch, hidden];
    common::check_outputs(node.outputs.len(), states, input.dtype(), device)?;
    let run = |index, reverse| {
        let slice = |value: &Tensor<3>| value.clone().narrow(0, index, 1);
        let direction = Direction {
            weight: slice(&weight),
            recurrent: slice(&recurrent),
            bias: bias.as_ref().map(|value| value.clone().narrow(0, index, 1)),
            initial_hidden: initial_hidden.as_ref().map(slice),
            initial_cell: initial_cell.as_ref().map(slice),
            reverse,
        };
        run_direction(node, input.clone(), direction, lengths.as_deref(), device)
    };
    let (sequence_output, hidden_output, cell_output) = match node.config.direction {
        LstmDirection::Forward => run(0, false)?,
        LstmDirection::Reverse => run(0, true)?,
        LstmDirection::Bidirectional => {
            let (y, h, c) = run(0, false)?;
            let (yr, hr, cr) = run(1, true)?;
            (
                Tensor::cat(vec![y, yr], 1),
                Tensor::cat(vec![h, hr], 0),
                Tensor::cat(vec![c, cr], 0),
            )
        }
    };
    let (sequence_output, hidden_output, cell_output) = common::output_layout_lstm(
        sequence_output,
        hidden_output,
        cell_output,
        node.config.batch_first,
    );
    let mut outputs = vec![
        Value::Tensor(sequence_output),
        Value::Tensor(hidden_output),
        Value::Tensor(cell_output),
    ];
    outputs.truncate(node.outputs.len());
    Ok(outputs)
}

struct Direction {
    weight: Tensor<3>,
    recurrent: Tensor<3>,
    bias: Option<Tensor<2>>,
    initial_hidden: Option<Tensor<3>>,
    initial_cell: Option<Tensor<3>>,
    reverse: bool,
}

fn run_direction(
    node: &LstmNode,
    input: Tensor<3>,
    direction: Direction,
    lengths: Option<&[usize]>,
    device: &Device,
) -> Result<(Tensor<4>, Tensor<3>, Tensor<3>)> {
    let Direction {
        weight,
        recurrent,
        bias,
        initial_hidden,
        initial_cell,
        reverse,
    } = direction;
    let [sequence, batch, input_size] = input.dims();
    let hidden = node.config.hidden_size;
    let dtype = input.dtype();
    let weight = weight.cast(dtype).reshape([4 * hidden, input_size]);
    let recurrent = recurrent.cast(dtype).reshape([4 * hidden, hidden]);
    let (input_bias, recurrent_bias) = match bias {
        Some(bias) => {
            let bias = bias.cast(dtype).reshape([8 * hidden]);
            (
                bias.clone()
                    .narrow(0, 0, 4 * hidden)
                    .reshape([1, 4 * hidden]),
                bias.narrow(0, 4 * hidden, 4 * hidden)
                    .reshape([1, 4 * hidden]),
            )
        }
        None => (
            Tensor::<2>::zeros([1, 4 * hidden], (device, dtype)),
            Tensor::<2>::zeros([1, 4 * hidden], (device, dtype)),
        ),
    };
    let projected = input
        .reshape([sequence * batch, input_size])
        .matmul(weight.transpose())
        .reshape([sequence, batch, 4 * hidden])
        .add(input_bias.reshape([1, 1, 4 * hidden]));
    let mut hidden_state = common::initial_state(
        initial_hidden,
        batch,
        hidden,
        dtype,
        device,
        "LSTM initial_h",
    )?;
    let mut cell_state =
        common::initial_state(initial_cell, batch, hidden, dtype, device, "LSTM initial_c")?;
    // A zero-length lane returns zero final states even with nonzero initial states.
    if lengths.is_some_and(|values| values.contains(&0))
        && let Some(mask) = common::active_mask(lengths, 0, batch, dtype, device)
    {
        hidden_state = hidden_state.mul(mask.clone());
        cell_state = cell_state.mul(mask);
    }
    let recurrent = recurrent.transpose();
    let zero = Tensor::<3>::zeros([1, batch, hidden], (device, dtype));
    let mut outputs = vec![zero; sequence];
    for step in 0..sequence {
        check_cancelled()?;
        let timestep = if reverse { sequence - step - 1 } else { step };
        let gates = projected
            .clone()
            .narrow(0, timestep, 1)
            .reshape([batch, 4 * hidden])
            .add(hidden_state.clone().matmul(recurrent.clone()))
            .add(recurrent_bias.clone());
        let input_gate = activate(
            common::clip(gates.clone().narrow(1, 0, hidden), node.config.clip),
            node.config.gate_activation,
        )?;
        let output_gate = activate(
            common::clip(gates.clone().narrow(1, hidden, hidden), node.config.clip),
            node.config.gate_activation,
        )?;
        let forget_gate = if node.config.input_forget {
            input_gate.clone().mul_scalar(-1.0).add_scalar(1.0)
        } else {
            activate(
                common::clip(
                    gates.clone().narrow(1, 2 * hidden, hidden),
                    node.config.clip,
                ),
                node.config.gate_activation,
            )?
        };
        let candidate = activate(
            common::clip(gates.narrow(1, 3 * hidden, hidden), node.config.clip),
            node.config.cell_activation,
        )?;
        let next_cell = forget_gate
            .mul(cell_state.clone())
            .add(input_gate.mul(candidate));
        let next_hidden = output_gate.mul(activate(
            common::clip(next_cell.clone(), node.config.clip),
            node.config.hidden_activation,
        )?);
        let mask = common::active_mask(lengths, timestep, batch, dtype, device);
        let (next_hidden, output) = common::masked_state(next_hidden, hidden_state, mask.clone());
        let (next_cell, _) = common::masked_state(next_cell, cell_state, mask);
        hidden_state = next_hidden;
        cell_state = next_cell;
        outputs[timestep] = output.reshape([1, batch, hidden]);
    }
    let sequence_output = Tensor::cat(outputs, 0).reshape([sequence, 1, batch, hidden]);
    let hidden_output = hidden_state.reshape([1, batch, hidden]);
    let cell_output = cell_state.reshape([1, batch, hidden]);
    Ok((sequence_output, hidden_output, cell_output))
}

fn activate(tensor: Tensor<2>, kind: LstmActivationFunction) -> Result<Tensor<2>> {
    Ok(match kind {
        LstmActivationFunction::Sigmoid => activation::sigmoid(tensor),
        LstmActivationFunction::Tanh => tensor.tanh(),
        LstmActivationFunction::Relu => activation::relu(tensor),
        other => {
            return Err(TynxError::UnsupportedOp(format!(
                "LSTM activation {other:?}"
            )));
        }
    })
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use onnx_ir::{
        DType,
        node::lstm::{LstmConfig, LstmNodeBuilder},
    };

    use super::*;
    use crate::{CancelToken, session::CancelScope};

    fn bidirectional(batch_first: bool) -> (LstmNode, Env, Device) {
        let node = LstmNodeBuilder::new("lstm")
            .input_tensor("x", 3, DType::F32)
            .input_tensor("w", 3, DType::F32)
            .input_tensor("r", 3, DType::F32)
            .input_tensor("b", 2, DType::F32)
            .input_tensor("lengths", 1, DType::I32)
            .input_tensor("h", 3, DType::F32)
            .input_tensor("c", 3, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .output_tensor("yh", 3, DType::F32)
            .output_tensor("yc", 3, DType::F32)
            .config(LstmConfig {
                input_size: 1,
                hidden_size: 1,
                direction: LstmDirection::Bidirectional,
                has_bias: true,
                has_initial_h: true,
                has_initial_c: true,
                has_peephole: false,
                batch_first,
                clip: None,
                input_forget: false,
                gate_activation: LstmActivationFunction::Sigmoid,
                cell_activation: LstmActivationFunction::Tanh,
                hidden_activation: LstmActivationFunction::Tanh,
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        let mut put = |name: &str, data: Vec<f32>, shape: Vec<usize>| {
            let rank = shape.len();
            env.insert(
                name.into(),
                Value::from_tensor_data(TensorData::new(data, shape), rank, &device).unwrap(),
            );
        };
        put(
            "w",
            vec![0.1, 0.2, -0.3, 0.4, -0.4, 0.3, 0.2, -0.1],
            vec![2, 4, 1],
        );
        put(
            "r",
            vec![0.4, 0.2, 0.3, -0.1, -0.2, 0.1, 0.3, 0.4],
            vec![2, 4, 1],
        );
        put(
            "b",
            vec![
                0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7,
                -0.8,
            ],
            vec![2, 8],
        );
        if batch_first {
            put("x", vec![1., 2., 3., -1., -2., -3.], vec![2, 3, 1]);
            put("h", vec![0.1, 0.3, 0.2, 0.4], vec![2, 2, 1]);
            put("c", vec![-0.1, -0.3, -0.2, -0.4], vec![2, 2, 1]);
        } else {
            put("x", vec![1., -1., 2., -2., 3., -3.], vec![3, 2, 1]);
            put("h", vec![0.1, 0.2, 0.3, 0.4], vec![2, 2, 1]);
            put("c", vec![-0.1, -0.2, -0.3, -0.4], vec![2, 2, 1]);
        }
        env.insert("lengths".into(), Value::Shape(vec![3, 2]));
        (node, env, device)
    }

    fn assert_values(actual: &Value, shape: &[usize], expected: &[f32]) {
        let tensor = actual.clone().into_tensor().unwrap();
        assert_eq!(tensor.dims(), shape);
        let values = tensor.into_data().iter::<f32>().collect::<Vec<_>>();
        assert_eq!(values.len(), expected.len());
        for (x, y) in values.iter().zip(expected) {
            assert!((x - y).abs() < 1e-5, "{x} != {y}");
        }
    }

    #[test]
    fn bidirectional_lstm_matches_onnx_runtime_in_both_layouts() {
        // ONNX Runtime CPU layout 0, with batch-first expectations transposed.
        for batch_first in [false, true] {
            let (node, env, device) = bidirectional(batch_first);
            let values = lstm(&node, &env, &device).unwrap();
            assert_eq!(values.len(), 3);
            if batch_first {
                assert_values(
                    &values[0],
                    &[2, 3, 2, 1],
                    &[
                        0.37086624,
                        -0.11576513,
                        0.6079205,
                        -0.11608371,
                        0.7149093,
                        -0.128204,
                        0.16605806,
                        -0.10902389,
                        0.2520412,
                        -0.08624838,
                        0.,
                        0.,
                    ],
                );
                assert_values(
                    &values[1],
                    &[2, 2, 1],
                    &[0.7149093, -0.11576513, 0.2520412, -0.10902389],
                );
                assert_values(
                    &values[2],
                    &[2, 2, 1],
                    &[1.337295, -0.3192826, 0.44220513, -0.47147074],
                );
            } else {
                assert_values(
                    &values[0],
                    &[3, 2, 2, 1],
                    &[
                        0.37086624,
                        0.16605806,
                        -0.11576513,
                        -0.10902389,
                        0.6079205,
                        0.2520412,
                        -0.11608371,
                        -0.08624838,
                        0.7149093,
                        0.,
                        -0.128204,
                        0.,
                    ],
                );
                assert_values(
                    &values[1],
                    &[2, 2, 1],
                    &[0.7149093, 0.2520412, -0.11576513, -0.10902389],
                );
                assert_values(
                    &values[2],
                    &[2, 2, 1],
                    &[1.337295, 0.44220513, -0.3192826, -0.47147074],
                );
            }
        }
    }

    #[test]
    fn empty_batch_lane_has_zero_states_despite_initial_values() {
        let (node, mut env, device) = bidirectional(false);
        env.insert("lengths".into(), Value::Shape(vec![3, 0]));
        let values = lstm(&node, &env, &device).unwrap();
        assert_values(
            &values[0],
            &[3, 2, 2, 1],
            &[
                0.37086624,
                0.,
                -0.11576513,
                0.,
                0.6079205,
                0.,
                -0.11608371,
                0.,
                0.7149093,
                0.,
                -0.128204,
                0.,
            ],
        );
        assert_values(&values[1], &[2, 2, 1], &[0.7149093, 0., -0.11576513, 0.]);
        assert_values(&values[2], &[2, 2, 1], &[1.337295, 0., -0.3192826, 0.]);
    }

    #[test]
    fn rejects_missing_direction_before_slicing() {
        for (name, dims) in [
            ("w", vec![1, 4, 1]),
            ("r", vec![1, 4, 1]),
            ("b", vec![1, 8]),
            ("h", vec![1, 2, 1]),
            ("c", vec![1, 2, 1]),
        ] {
            let (node, mut env, device) = bidirectional(false);
            let rank = dims.len();
            let bad = TensorData::new(vec![0f32; dims.iter().product()], dims);
            env.insert(
                name.into(),
                Value::from_tensor_data(bad, rank, &device).unwrap(),
            );
            assert!(
                matches!(lstm(&node, &env, &device), Err(TynxError::Shape(_))),
                "{name}"
            );
        }
    }

    #[test]
    fn zero_weights_keep_zero_cell_and_hidden_states() {
        let node = LstmNodeBuilder::new("lstm")
            .input_tensor("x", 3, DType::F32)
            .input_tensor("w", 3, DType::F32)
            .input_tensor("r", 3, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .output_tensor("yh", 3, DType::F32)
            .output_tensor("yc", 3, DType::F32)
            .config(LstmConfig {
                input_size: 1,
                hidden_size: 1,
                direction: LstmDirection::Forward,
                has_bias: false,
                has_initial_h: false,
                has_initial_c: false,
                has_peephole: false,
                batch_first: false,
                clip: None,
                input_forget: false,
                gate_activation: LstmActivationFunction::Sigmoid,
                cell_activation: LstmActivationFunction::Tanh,
                hidden_activation: LstmActivationFunction::Tanh,
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        for (name, size) in [("x", 1), ("w", 4), ("r", 4)] {
            env.insert(
                name.into(),
                Value::from_tensor_data(
                    TensorData::new(vec![0.0_f32; size], [1, size, 1]),
                    3,
                    &device,
                )
                .unwrap(),
            );
        }

        let output = lstm(&node, &env, &device).unwrap();

        for value in &output[1..] {
            assert_eq!(
                value
                    .clone()
                    .into_tensor()
                    .unwrap()
                    .into_data()
                    .iter::<f32>()
                    .collect::<Vec<_>>(),
                [0.0]
            );
        }
    }
    #[test]
    fn checks_cancellation_at_every_step_of_both_directions() {
        // Three steps forward, then three in reverse.
        let (node, env, device) = bidirectional(false);
        for (checks, cancelled) in [(0, true), (4, true), (6, false)] {
            let _scope = CancelScope::enter(Some(CancelToken::cancelling_after(checks)));
            let result = lstm(&node, &env, &device);
            assert_eq!(
                result.err(),
                cancelled.then_some(TynxError::Cancelled),
                "token cancelling after {checks} checks"
            );
        }
    }
}
