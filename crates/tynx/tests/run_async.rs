//! `PreparedSession::run_async` against `PreparedSession::run`.
//!
//! Every operator that reads a setting or its data on the host appears once with a value that the
//! model computes on the device. The futures are polled by hand, as a frame loop would do it.

mod common;

use std::{
    future::Future,
    pin::{Pin, pin},
    task::Poll,
    time::Duration,
};

use burn::tensor::Device;
use common::*;
use tynx::{CancelToken, Env, RunOptions, TynxError, onnx_ir::NodeProto};

fn data(env: Env) -> Vec<(String, Vec<usize>, Vec<f64>)> {
    let mut values = env
        .into_iter()
        .map(|(name, value)| {
            let data = drive(value.into_data_async()).0.unwrap();
            let shape = data.shape().iter().copied().collect();
            (name, shape, data.iter::<f64>().collect())
        })
        .collect::<Vec<_>>();
    values.sort_by(|left, right| left.0.cmp(&right.0));
    values
}

/// Nodes that turn the inputs `raw` into `setting` = `raw` + 1 on the device.
fn computed(setting: &str) -> NodeProto {
    node("Add", &["raw", "one"], &[setting])
}

/// One operator on `x` whose second input is the setting `values`, computed on the device.
fn with_setting(name: &'static str, x: Tensor, values: &[i64], operator: NodeProto) -> Model {
    let raw = values.iter().map(|value| value - 1).collect::<Vec<_>>();
    let rank = x.data.rank();
    Model {
        name,
        inputs: vec![x, ints("raw", &raw)],
        constants: vec![ints("one", &[1])],
        nodes: vec![computed("setting"), operator],
        outputs: vec![("y", FLOAT, rank)],
    }
}

impl Model {
    fn constants(mut self, constants: &[Tensor]) -> Self {
        self.constants.extend_from_slice(constants);
        self
    }

    fn inputs(mut self, inputs: &[Tensor]) -> Self {
        self.inputs.extend_from_slice(inputs);
        self
    }

    /// Nodes before the operator that use the setting.
    fn before(mut self, nodes: &[NodeProto]) -> Self {
        let end = self.nodes.len() - 1;
        self.nodes.splice(end..end, nodes.iter().cloned());
        self
    }

    fn outputs(mut self, outputs: &[Output]) -> Self {
        self.outputs = outputs.to_vec();
        self
    }
}

/// `scalar` = the only element of `setting`, which the operator that makes it has to read.
fn scalar_setting() -> NodeProto {
    node("Squeeze", &["setting"], &["scalar"])
}

fn setting_models() -> Vec<Model> {
    let y = || ramp("x", &[2, 3]);
    let image = || ramp("x", &[1, 2, 4, 4]);
    vec![
        with_setting(
            "Reshape",
            y(),
            &[3, 2],
            node("Reshape", &["x", "setting"], &["y"]),
        ),
        with_setting(
            "Expand",
            y(),
            &[2, 2, 3],
            node("Expand", &["x", "setting"], &["y"]),
        )
        .outputs(&[("y", FLOAT, 3)]),
        with_setting(
            "Tile",
            y(),
            &[1, 2],
            node("Tile", &["x", "setting"], &["y"]),
        ),
        with_setting(
            "Unsqueeze",
            y(),
            &[1],
            node("Unsqueeze", &["x", "setting"], &["y"]),
        )
        .outputs(&[("y", FLOAT, 3)]),
        with_setting(
            "Squeeze",
            ramp("x", &[2, 1, 3]),
            &[1],
            node("Squeeze", &["x", "setting"], &["y"]),
        )
        .outputs(&[("y", FLOAT, 2)]),
        with_setting(
            "Squeeze to a scalar",
            floats("x", &[1], &[2.5]),
            &[0],
            node("Squeeze", &["x", "setting"], &["y"]),
        )
        .outputs(&[("y", FLOAT, 0)]),
        with_setting(
            "ConstantOfShape",
            y(),
            &[2, 3],
            node("ConstantOfShape", &["setting"], &["y"]),
        ),
        with_setting(
            "Slice",
            y(),
            &[1],
            node("Slice", &["x", "setting", "end", "axis"], &["y"]),
        )
        .constants(&[ints("end", &[3]), ints("axis", &[1])]),
        with_setting(
            "Split",
            y(),
            &[1, 2],
            node("Split", &["x", "setting"], &["y", "z"]).int("axis", 1),
        )
        .outputs(&[("y", FLOAT, 2), ("z", FLOAT, 2)]),
        with_setting(
            "ReduceSum",
            y(),
            &[1],
            node("ReduceSum", &["x", "setting"], &["y"]),
        ),
        with_setting(
            "Pad with sizes",
            y(),
            &[1, 0, 0, 2],
            node("Pad", &["x", "setting"], &["y"]),
        ),
        with_setting(
            "Pad with a value",
            y(),
            &[7],
            node("Pad", &["x", "pads", "value"], &["y"]),
        )
        .constants(&[ints("pads", &[1, 0, 0, 2])])
        .before(&[
            scalar_setting(),
            node("Cast", &["scalar"], &["value"]).int("to", FLOAT.into()),
        ]),
        with_setting("Clip", y(), &[1], node("Clip", &["x", "", "value"], &["y"])).before(&[
            scalar_setting(),
            node("Cast", &["scalar"], &["value"]).int("to", FLOAT.into()),
        ]),
        with_setting(
            "TopK",
            y(),
            &[2],
            node("TopK", &["x", "setting"], &["y", "z"]),
        )
        .outputs(&[("y", FLOAT, 2), ("z", INT64, 2)]),
        with_setting(
            "CumSum",
            y(),
            &[1],
            node("CumSum", &["x", "scalar"], &["y"]),
        )
        .before(&[scalar_setting()]),
        with_setting(
            "Trilu",
            ramp("x", &[3, 3]),
            &[1],
            node("Trilu", &["x", "scalar"], &["y"]),
        )
        .before(&[scalar_setting()]),
        with_setting(
            "OneHot",
            floats("x", &[2], &[-1.0, 3.0]),
            &[4],
            node("OneHot", &["indices", "setting", "x"], &["y"]),
        )
        .constants(&[ints("indices", &[0, 3])])
        .outputs(&[("y", FLOAT, 2)]),
        with_setting(
            "Resize to sizes",
            image(),
            &[1, 2, 6, 3],
            node("Resize", &["x", "", "", "setting"], &["y"]).text("mode", "linear"),
        ),
        with_setting(
            "Resize by scales",
            image(),
            &[1, 1, 2, 3],
            node("Resize", &["x", "", "scales"], &["y"]).text("mode", "nearest"),
        )
        .before(&[node("Cast", &["setting"], &["scales"]).int("to", FLOAT.into())]),
        with_setting(
            "HannWindow",
            y(),
            &[8],
            node("HannWindow", &["scalar"], &["y"]),
        )
        .before(&[scalar_setting()])
        .outputs(&[("y", FLOAT, 1)]),
        with_setting(
            "MelWeightMatrix",
            y(),
            &[4],
            node(
                "MelWeightMatrix",
                &["scalar", "length", "rate", "lower", "upper"],
                &["y"],
            ),
        )
        .before(&[scalar_setting()])
        .constants(&[
            int_matrix("length", &[], &[16]),
            int_matrix("rate", &[], &[8000]),
            floats("lower", &[], &[0.0]),
            floats("upper", &[], &[4000.0]),
        ]),
        with_setting(
            "Attention with key lengths",
            ramp("x", &[2, 1, 3, 4]),
            &[3, 2],
            node("Attention", &["x", "x", "x", "", "", "", "setting"], &["y"]),
        ),
        with_setting(
            "MatMulInteger with a zero point",
            y(),
            &[3],
            node("MatMulInteger", &["left", "right", "zero"], &["y"]),
        )
        .inputs(&[
            int_matrix("a", &[2, 2], &[1, 2, 3, 4]),
            int_matrix("b", &[2, 2], &[5, 6, 7, 8]),
        ])
        .before(&[
            node("Cast", &["a"], &["left"]).int("to", 3),
            node("Cast", &["b"], &["right"]).int("to", 3),
            node("Cast", &["setting"], &["zero"]).int("to", 3),
        ])
        .outputs(&[("y", 6, 2)]),
        with_setting(
            "Range",
            y(),
            &[5],
            node("Range", &["start", "scalar", "delta"], &["y"]),
        )
        .before(&[scalar_setting()])
        .constants(&[
            int_matrix("start", &[], &[0]),
            int_matrix("delta", &[], &[2]),
        ])
        .outputs(&[("y", INT64, 1)]),
    ]
}

/// Operators that compute their data on the host.
fn host_models() -> Vec<Model> {
    let model = |name, inputs: Vec<Tensor>, operator, outputs: &[Output]| Model {
        name,
        inputs,
        constants: Vec::new(),
        nodes: vec![node("Neg", &["x"], &["negative"]), operator],
        outputs: outputs.to_vec(),
    };
    vec![
        model(
            "GridSample over a volume",
            vec![ramp("x", &[1, 1, 3, 3, 3]), ramp("grid", &[1, 2, 2, 2, 3])],
            node("GridSample", &["negative", "grid"], &["y"]).text("mode", "linear"),
            &[("y", FLOAT, 5)],
        ),
        model(
            "GridSample with cubic mode",
            vec![ramp("x", &[1, 1, 4, 4]), ramp("grid", &[1, 2, 2, 2])],
            node("GridSample", &["negative", "grid"], &["y"]).text("mode", "cubic"),
            &[("y", FLOAT, 4)],
        ),
        model(
            "Det of one matrix",
            vec![ramp("x", &[3, 3])],
            node("Det", &["negative"], &["y"]),
            &[("y", FLOAT, 0)],
        ),
        model(
            "NonZero",
            vec![floats("x", &[2, 3], &[0.0, 1.0, 0.0, 2.0, 0.0, 3.0])],
            node("NonZero", &["negative"], &["y"]),
            &[("y", INT64, 2)],
        ),
        model(
            "a scalar result",
            vec![ramp("x", &[2, 3])],
            node("ReduceSum", &["negative"], &["y"]).int("keepdims", 0),
            &[("y", FLOAT, 0)],
        ),
    ]
}

/// `If`, `Loop` and `Scan` whose bodies read settings, then `NonZero`, `Range`, `Reshape` and
/// `Resize` on what they computed.
fn control_flow_model() -> Model {
    let branch = |op: &str| {
        body(
            &[],
            vec![
                node(op, &["loop_state", "one_float"], &["branch"]),
                node("Reshape", &["branch", "flat"], &["branch_out"]),
            ],
            &[("branch_out", FLOAT, 1)],
        )
    };
    // The condition of the loop and the sizes of its slices come from device tensors.
    let loop_body = body(
        &[("i", INT64, 0), ("go", BOOL, 0), ("state", FLOAT, 2)],
        vec![
            node("Add", &["state", "x"], &["next"]),
            node("ReduceSum", &["next"], &["total"]).int("keepdims", 0),
            node("Less", &["total", "limit"], &["go_on"]),
            node("Reshape", &["next", "flat"], &["seen"]),
        ],
        &[("go_on", BOOL, 0), ("next", FLOAT, 2), ("seen", FLOAT, 1)],
    );
    let scan_body = body(
        &[("sum", FLOAT, 1), ("row", FLOAT, 1)],
        vec![
            node("Add", &["sum", "row"], &["sum_out"]),
            node("Reshape", &["sum_out", "flat"], &["row_out"]),
        ],
        &[("sum_out", FLOAT, 1), ("row_out", FLOAT, 1)],
    );
    Model {
        name: "control flow",
        inputs: vec![
            floats("x", &[2, 3], &[1.0, 0.0, 2.0, 0.0, 3.0, 0.5]),
            ints("raw", &[-2]),
        ],
        constants: vec![
            ints("one", &[1]),
            floats("one_float", &[1], &[1.0]),
            floats("limit", &[], &[20.0]),
            int_matrix("trips", &[], &[10]),
            floats("zero_row", &[3], &[0.0, 0.0, 0.0]),
            floats("threshold", &[1], &[5.0]),
            int_matrix("start", &[], &[0]),
            int_matrix("delta", &[], &[1]),
            ints("image", &[1, 1, 2, 3]),
            ints("batch", &[1, 1]),
        ],
        nodes: vec![
            computed("flat"),
            node("Loop", &["trips", "", "x"], &["loop_state", "seen_all"]).graph("body", loop_body),
            node("ReduceMax", &["loop_state"], &["peak"]).int("keepdims", 0),
            node("Greater", &["peak", "threshold"], &["is_large"]),
            node("If", &["is_large"], &["chosen"])
                .graph("then_branch", branch("Mul"))
                .graph("else_branch", branch("Sub")),
            node("Scan", &["zero_row", "x"], &["last_sum", "sums"])
                .int("num_scan_inputs", 1)
                .graph("body", scan_body),
            node("NonZero", &["x"], &["where"]),
            node("ReduceMax", &["where"], &["count"]).int("keepdims", 0),
            node("Range", &["start", "count", "delta"], &["range"]),
            node("Reshape", &["loop_state", "image"], &["picture"]),
            node(
                "Slice",
                &["where", "start_row", "one", "start_row"],
                &["row"],
            ),
            node("ReduceMax", &["where", "columns"], &["bounds"]).int("keepdims", 0),
            node("Add", &["bounds", "three"], &["target"]),
            node("Concat", &["batch", "target"], &["sizes"]).int("axis", 0),
            node("Resize", &["picture", "", "", "sizes"], &["resized"]).text("mode", "linear"),
        ],
        outputs: vec![
            ("seen_all", FLOAT, 2),
            ("chosen", FLOAT, 1),
            ("last_sum", FLOAT, 1),
            ("sums", FLOAT, 2),
            ("where", INT64, 2),
            ("range", INT64, 1),
            ("row", INT64, 2),
            ("resized", FLOAT, 4),
        ],
    }
    .constants(&[
        ints("start_row", &[0]),
        ints("columns", &[1]),
        ints("three", &[3]),
    ])
}

/// Compare one asynchronous run with the synchronous one, and return how often it was pending.
fn assert_same(model: &Model, device: &Device) -> usize {
    let session = model.prepare(device);
    let expected = session
        .run(model.env(device))
        .unwrap_or_else(|error| panic!("{}: {error}", model.name));
    let (actual, pending) = drive(session.run_async(model.env(device)));
    let actual = actual.unwrap_or_else(|error| panic!("{}: {error}", model.name));
    assert_eq!(data(actual), data(expected), "{}", model.name);
    pending
}

/// Whether reads of this device take time, so that an asynchronous run has to be polled again.
fn has_late_reads(device: &Device) -> bool {
    *device != Device::flex()
}

#[test]
fn settings_that_the_model_computes_match_a_synchronous_run() {
    let device = tynx::default_device();
    let mut total = 0;
    for model in setting_models() {
        let pending = assert_same(&model, &device);
        println!("{}: pending {pending} times", model.name);
        total += pending;
    }
    // The device may be faster than one poll, but not every time.
    assert!(total > 0 || !has_late_reads(&device));
}

#[test]
fn operators_that_compute_on_the_host_match_a_synchronous_run() {
    let device = tynx::default_device();
    let mut total = 0;
    for model in host_models() {
        let pending = assert_same(&model, &device);
        println!("{}: pending {pending} times", model.name);
        total += pending;
    }
    // The device may be faster than one poll, but not every time.
    assert!(total > 0 || !has_late_reads(&device));
}

#[test]
fn control_flow_matches_a_synchronous_run() {
    let device = tynx::default_device();
    let model = control_flow_model();

    let pending = assert_same(&model, &device);

    println!("{}: pending {pending} times", model.name);
    assert!(pending > 0 || !has_late_reads(&device));
}

#[test]
fn a_run_stops_when_it_is_cancelled_while_it_waits() {
    let device = tynx::default_device();
    let model = control_flow_model();
    let session = model.prepare(&device);
    let token = CancelToken::new();
    let options = RunOptions::new().with_cancel(token.clone());
    let mut run = pin!(session.run_async_with(model.env(&device), &options));
    if !has_late_reads(&device) {
        token.cancel();
    }
    let first = poll(run.as_mut());
    token.cancel();

    let result = match first {
        Poll::Ready(result) => result,
        Poll::Pending => drive(run).0,
    };

    assert_eq!(result.unwrap_err(), TynxError::Cancelled);
    // The session and the thread are as before.
    assert_same(&model, &device);
}

#[test]
fn runs_of_one_session_can_take_turns() {
    let device = tynx::default_device();
    let model = control_flow_model();
    let session = model.prepare(&device);
    let expected = data(session.run(model.env(&device)).unwrap());
    let token = CancelToken::new();
    let options = RunOptions::new().with_cancel(token.clone());
    let mut runs = [None, None, Some(options)]
        .into_iter()
        .map(|options| {
            let env = model.env(&device);
            let run: Pin<Box<dyn Future<Output = _> + Send>> = match options {
                Some(options) => Box::pin(session.run_async_with(env, &options)),
                None => Box::pin(session.run_async(env)),
            };
            (run, None)
        })
        .collect::<Vec<_>>();
    token.cancel();

    while runs.iter().any(|(_, result)| result.is_none()) {
        for (run, result) in &mut runs {
            if result.is_none()
                && let Poll::Ready(outputs) = poll(run.as_mut())
            {
                *result = Some(outputs);
            }
        }
        std::thread::sleep(Duration::from_micros(50));
    }

    let mut results = runs.into_iter().filter_map(|(_, result)| result);
    assert_eq!(data(results.next().unwrap().unwrap()), expected);
    assert_eq!(data(results.next().unwrap().unwrap()), expected);
    assert_eq!(results.next().unwrap().unwrap_err(), TynxError::Cancelled);
}

#[test]
fn a_run_with_a_budget_pauses_between_nodes() {
    let device = tynx::default_device();
    let model = control_flow_model();
    let session = model.prepare(&device);
    let expected = data(session.run(model.env(&device)).unwrap());
    let run = |budget| {
        let options = RunOptions::new().with_poll_budget(budget);
        drive(session.run_async_with(model.env(&device), &options))
    };

    let (outputs, pending) = run(Duration::ZERO);
    assert_eq!(data(outputs.unwrap()), expected);
    // The bodies of the loop and the scan pause as well.
    assert!(pending > session.graph().nodes.len(), "{pending} pauses");

    let (outputs, pending) = run(Duration::from_secs(3600));
    assert_eq!(data(outputs.unwrap()), expected);
    assert!(pending == 0 || has_late_reads(&device), "{pending} pauses");
}

#[test]
fn a_run_can_be_dropped_in_the_middle() {
    let device = tynx::default_device();
    let model = control_flow_model();
    let session = model.prepare(&device);
    let expected = data(session.run(model.env(&device)).unwrap());
    let options = RunOptions::new().with_poll_budget(Duration::ZERO);

    for polls in [0, 1, 2, 5, 9, 17] {
        let mut run = Box::pin(session.run_async_with(model.env(&device), &options));
        for _ in 0..polls {
            assert!(poll(run.as_mut()).is_pending());
        }
        drop(run);
        assert_eq!(data(session.run(model.env(&device)).unwrap()), expected);
    }
}

#[test]
fn a_run_outlives_its_session_and_moves_between_threads() {
    let device = tynx::default_device();
    let model = control_flow_model();
    let session = model.prepare(&device);
    let expected = data(session.run(model.env(&device)).unwrap());
    let run = session.run_async(model.env(&device));
    drop(session);

    let actual = std::thread::spawn(move || data(drive(run).0.unwrap()));

    assert_eq!(actual.join().unwrap(), expected);
}

#[test]
fn an_asynchronous_run_keeps_the_workspace_limit() {
    let device = tynx::default_device();
    let model = &host_models()[4];
    let options = RunOptions::new().with_workspace_limit(1);

    let (result, _) = drive(
        model
            .prepare(&device)
            .run_async_with(model.env(&device), &options),
    );

    assert!(matches!(
        result.unwrap_err(),
        TynxError::WorkspaceLimit { limit: 1, .. }
    ));
}

/// Operators may only read through the gate that an asynchronous run can suspend.
///
/// The names after the first line are Burn operations that read their data back inside.
#[test]
fn the_interpreter_reads_only_through_the_gate() {
    let forbidden = [
        ".into_data()",
        ".to_data()",
        ".into_scalar_data()",
        "try_into_data",
        "read_sync",
        "block_on",
        ".nonzero()",
        ".argwhere()",
        ".mask_select(",
        ".sort",
        "argsort(",
        "svd(",
        ".sync()",
    ];
    let mut folders = vec![std::path::PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/interpreter"
    ))];
    let mut files = 0;
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
                continue;
            }
            let source = std::fs::read_to_string(&path).unwrap();
            let code = source.split("\n#[cfg(test)]\nmod tests").next().unwrap();
            for (index, line) in code.lines().enumerate() {
                // Tensors have neither of them.
                let host_sort = line.contains("sort_unstable()") || line.contains(".sort_by(");
                let read = forbidden.iter().find(|read| line.contains(**read));
                assert!(
                    read.is_none() || host_sort,
                    "{}:{}: {line}",
                    path.display(),
                    index + 1
                );
            }
            files += 1;
        }
    }
    assert!(files > 40, "found only {files} files");
}
