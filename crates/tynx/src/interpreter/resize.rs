//! ONNX Resize execution for NCW and NCHW tensors.

use burn::tensor::{Device, TensorData};
use onnx_ir::node::resize::{
    CoordinateTransformMode, NearestMode, ResizeMode, ResizeNode, ResizeScales, ResizeSizes,
};

use super::{Env, resolve, shape};
use crate::{DynInt, DynTensor, Result, TynxError, Value};

/// Largest Resize output, in elements.
const MAX_OUTPUT_ELEMENTS: usize = i32::MAX as usize;

pub(super) fn resize(node: &ResizeNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let mut value = resolve::first(env, &node.name, &node.inputs, device)?;
    let dims = shape::value_dims(&value);
    if !matches!(dims.len(), 3 | 4) {
        return Err(TynxError::UnsupportedOp(format!(
            "Resize rank {} (only NCW and NCHW are supported)",
            dims.len()
        )));
    }
    if node.config.antialias != 0 || node.config.exclude_outside != 0 {
        return Err(TynxError::UnsupportedOp(
            "Resize with antialias or exclude_outside".into(),
        ));
    }
    let geometry = resolve_geometry(node, env, device, &dims)?;
    let crop_roi = resolve_crop_roi(node, env, device)?;
    if dims.len() == 3 && crop_roi.is_some() {
        return Err(TynxError::UnsupportedOp(
            "Resize tf_crop_and_resize on NCW".into(),
        ));
    }
    for (axis, (output_size, scale)) in (2..dims.len()).zip(geometry) {
        let roi = crop_roi.and_then(|roi| roi.for_axis(axis));
        value = match node.config.mode {
            ResizeMode::Nearest => {
                let indices = nearest_indices(
                    dims[axis],
                    output_size,
                    scale,
                    &node.config.coordinate_transformation_mode,
                    &node.config.nearest_mode,
                    roi,
                )?;
                let indices =
                    DynInt::from_data(TensorData::new(indices, [output_size]), 1, device)?;
                match value {
                    Value::Tensor(tensor) => Value::Tensor(tensor.select(axis, indices)?),
                    Value::Int(tensor) => Value::Int(tensor.select(axis, indices)?),
                    Value::Bool(tensor) => Value::Bool(tensor.select(axis, indices)?),
                    other => {
                        return Err(TynxError::TypeMismatch(format!(
                            "Resize expects a tensor, got {other:?}"
                        )));
                    }
                }
            }
            ResizeMode::Linear | ResizeMode::Cubic => match value {
                Value::Tensor(tensor) => Value::Tensor(interpolate_axis(
                    tensor,
                    axis,
                    dims[axis],
                    output_size,
                    scale,
                    roi,
                    node,
                    device,
                )?),
                other => {
                    return Err(TynxError::TypeMismatch(format!(
                        "linear and cubic Resize require a float tensor, got {other:?}"
                    )));
                }
            },
        };
    }
    Ok(vec![value])
}

fn resolve_geometry(
    node: &ResizeNode,
    env: &Env,
    device: &Device,
    dims: &[usize],
) -> Result<Vec<(usize, f64)>> {
    let geometry = resolve_unbounded_geometry(node, env, device, dims)?;
    // Bound the whole output before any index buffer is allocated: an allocation that fails
    // aborts the process, and tensor indices are 32-bit on GPU backends.
    let elements = geometry
        .iter()
        .try_fold(
            dims[0].max(1) * dims[1].max(1),
            |total: usize, &(size, _)| total.checked_mul(size),
        )
        .filter(|&total| total <= MAX_OUTPUT_ELEMENTS);
    if elements.is_none() {
        return Err(TynxError::Shape(format!(
            "Resize output exceeds {MAX_OUTPUT_ELEMENTS} elements"
        )));
    }
    Ok(geometry)
}

fn resolve_unbounded_geometry(
    node: &ResizeNode,
    env: &Env,
    device: &Device,
    dims: &[usize],
) -> Result<Vec<(usize, f64)>> {
    if dims[2..].contains(&0) {
        return Err(TynxError::Shape(
            "Resize dimensions must be positive".into(),
        ));
    }
    if let Some(sizes) = &node.config.sizes {
        let sizes = match sizes {
            ResizeSizes::Static(sizes) => sizes.clone(),
            ResizeSizes::Runtime(reference) => shape::value_to_i64s(resolve::setting(
                env,
                &node.name,
                &node.inputs,
                reference.input_index,
                device,
            )?)?
            .into_iter()
            .map(|size| {
                usize::try_from(size).map_err(|_| {
                    TynxError::Shape(format!("Resize size must be non-negative, got {size}"))
                })
            })
            .collect::<Result<Vec<_>>>()?,
        };
        let sizes = spatial_values(&sizes, dims, &dims[..2], "sizes")?;
        if sizes
            .iter()
            .any(|&size| size == 0 || size > isize::MAX as usize / size_of::<i64>())
        {
            return Err(TynxError::Shape(
                "Resize output sizes must be positive and fit an index buffer".into(),
            ));
        }
        return Ok(sizes
            .iter()
            .zip(&dims[2..])
            .map(|(&size, &input)| (size, size as f64 / input as f64))
            .collect());
    }

    let scales = match node.config.scales.as_ref() {
        Some(ResizeScales::Static(scales)) => scales.clone(),
        Some(ResizeScales::Runtime(reference)) => float_values(
            resolve::setting(env, &node.name, &node.inputs, reference.input_index, device)?,
            "scales",
        )?,
        None => return Err(TynxError::Shape("Resize requires scales or sizes".into())),
    };
    let scales = spatial_values(&scales, dims, &[1., 1.], "scales")?;
    if !scales.iter().all(|scale| scale.is_finite() && *scale > 0.0) {
        return Err(TynxError::Shape(format!(
            "Resize scales must be finite and positive, got {scales:?}"
        )));
    }
    scales
        .iter()
        .zip(&dims[2..])
        .map(|(&scale, &input)| {
            let size = (input as f32 * scale).floor();
            if size < 1.0 || size >= (isize::MAX as usize / size_of::<i64>()) as f32 {
                return Err(TynxError::Shape(format!("invalid Resize dimension {size}")));
            }
            Ok((size as usize, f64::from(scale)))
        })
        .collect()
}

// onnx-ir strips the batch and channel fields from constant inputs.
fn spatial_values<'a, T: PartialEq>(
    values: &'a [T],
    dims: &[usize],
    prefix: &[T],
    name: &str,
) -> Result<&'a [T]> {
    if values.len() == dims.len() - 2 {
        return Ok(values);
    }
    if values.len() != dims.len() {
        return Err(TynxError::Shape(format!(
            "Resize {name} has {} entries for rank {}",
            values.len(),
            dims.len()
        )));
    }
    if &values[..2] != prefix {
        return Err(TynxError::UnsupportedOp(format!(
            "Resize {name} changes batch or channels"
        )));
    }
    Ok(&values[2..])
}

fn float_values(value: Value, name: &str) -> Result<Vec<f32>> {
    match value {
        Value::Tensor(tensor) => Ok(tensor.read()?.iter::<f32>().collect()),
        Value::Shape(values) => Ok(values.into_iter().map(|value| value as f32).collect()),
        other => Err(TynxError::TypeMismatch(format!(
            "Resize {name} must be a float tensor, got {other:?}"
        ))),
    }
}

#[derive(Debug, Clone, Copy)]
struct CropRoi {
    height: [f64; 2],
    width: [f64; 2],
}

impl CropRoi {
    fn for_axis(self, axis: usize) -> Option<[f64; 2]> {
        match axis {
            2 => Some(self.height),
            3 => Some(self.width),
            _ => None,
        }
    }
}

fn resolve_crop_roi(node: &ResizeNode, env: &Env, device: &Device) -> Result<Option<CropRoi>> {
    if !matches!(
        node.config.coordinate_transformation_mode,
        CoordinateTransformMode::TfCropAndResize
    ) {
        return Ok(None);
    }
    if node.config.extrapolation_value != 0.0 {
        return Err(TynxError::UnsupportedOp(
            "Resize tf_crop_and_resize with nonzero extrapolation".into(),
        ));
    }
    let roi = float_values(
        resolve::setting(env, &node.name, &node.inputs, 1, device)?,
        "roi",
    )?;
    let [
        n_start,
        c_start,
        h_start,
        w_start,
        n_end,
        c_end,
        h_end,
        w_end,
    ] = roi.as_slice()
    else {
        return Err(TynxError::Shape(format!(
            "Resize tf_crop_and_resize ROI must have 8 NCHW values, got {}",
            roi.len()
        )));
    };
    if !roi.iter().all(|value| value.is_finite()) {
        return Err(TynxError::Shape(
            "Resize tf_crop_and_resize ROI must be finite".into(),
        ));
    }
    if (*n_start, *c_start, *n_end, *c_end) != (0.0, 0.0, 1.0, 1.0) {
        return Err(TynxError::UnsupportedOp(
            "Resize tf_crop_and_resize over batch or channel axes".into(),
        ));
    }
    Ok(Some(CropRoi {
        height: [f64::from(*h_start), f64::from(*h_end)],
        width: [f64::from(*w_start), f64::from(*w_end)],
    }))
}

fn nearest_indices(
    input_size: usize,
    output_size: usize,
    scale: f64,
    transform: &CoordinateTransformMode,
    nearest: &NearestMode,
    crop_roi: Option<[f64; 2]>,
) -> Result<Vec<i64>> {
    if input_size == 0 || output_size == 0 {
        return Err(TynxError::Shape(
            "Resize dimensions must be positive".into(),
        ));
    }
    (0..output_size)
        .map(|output| {
            let source =
                source_coordinate(output, input_size, output_size, scale, transform, crop_roi)?;
            if crop_roi.is_some() && !(0.0..=(input_size - 1) as f64).contains(&source) {
                return Err(TynxError::UnsupportedOp(
                    "nearest Resize tf_crop_and_resize extrapolation".into(),
                ));
            }
            let index = match nearest {
                NearestMode::RoundPreferFloor => (source - 0.5).ceil(),
                NearestMode::RoundPreferCeil => (source + 0.5).floor(),
                NearestMode::Floor => source.floor(),
                NearestMode::Ceil => source.ceil(),
            };
            Ok(index.clamp(0.0, (input_size - 1) as f64) as i64)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn interpolate_axis(
    tensor: DynTensor,
    axis: usize,
    input_size: usize,
    output_size: usize,
    scale: f64,
    crop_roi: Option<[f64; 2]>,
    node: &ResizeNode,
    device: &Device,
) -> Result<DynTensor> {
    let tap_count = match node.config.mode {
        ResizeMode::Linear => 2,
        ResizeMode::Cubic => 4,
        ResizeMode::Nearest => unreachable!(),
    };
    let mut tap_indices = vec![Vec::with_capacity(output_size); tap_count];
    let mut tap_weights = vec![Vec::with_capacity(output_size); tap_count];
    for output in 0..output_size {
        let source = source_coordinate(
            output,
            input_size,
            output_size,
            scale,
            &node.config.coordinate_transformation_mode,
            crop_roi,
        )?;
        let extrapolated =
            crop_roi.is_some() && !(0.0..=(input_size.saturating_sub(1)) as f64).contains(&source);
        let base = source.floor() as i64;
        if tap_count == 2 {
            let fraction = source - source.floor();
            tap_indices[0].push(clamp_index(base, input_size));
            tap_indices[1].push(clamp_index(base + 1, input_size));
            tap_weights[0].push(if extrapolated {
                0.0
            } else {
                (1.0 - fraction) as f32
            });
            tap_weights[1].push(if extrapolated { 0.0 } else { fraction as f32 });
        } else {
            for tap in 0..4 {
                let index = base + tap as i64 - 1;
                tap_indices[tap].push(clamp_index(index, input_size));
                tap_weights[tap].push(if extrapolated {
                    0.0
                } else {
                    cubic_weight(source - index as f64, node.config.cubic_coeff_a as f64) as f32
                });
            }
        }
    }

    let dtype = tensor.dtype();
    let mut output: Option<DynTensor> = None;
    for (indices, weights) in tap_indices.into_iter().zip(tap_weights) {
        let indices = DynInt::from_data(TensorData::new(indices, [output_size]), 1, device)?;
        let selected = tensor.clone().select(axis, indices)?;
        let mut weight_dims = vec![1; tensor.rank()];
        weight_dims[axis] = output_size;
        let weights = DynTensor::from_data(TensorData::new(weights, [output_size]), 1, device)?
            .cast(dtype)
            .reshape(weight_dims)?;
        let weighted = selected.mul_broadcast(weights)?;
        output = Some(match output {
            Some(accumulated) => accumulated.add_broadcast(weighted)?,
            None => weighted,
        });
    }
    output.ok_or_else(|| TynxError::Shape("Resize interpolation has no taps".into()))
}

fn source_coordinate(
    output: usize,
    input_size: usize,
    output_size: usize,
    scale: f64,
    transform: &CoordinateTransformMode,
    crop_roi: Option<[f64; 2]>,
) -> Result<f64> {
    let output = output as f64;
    Ok(match transform {
        CoordinateTransformMode::PytorchHalfPixel if output_size == 1 => 0.0,
        // Float32 coordinates preserve the half-sample midpoint at reciprocal scales.
        CoordinateTransformMode::HalfPixel | CoordinateTransformMode::PytorchHalfPixel => {
            f64::from((output as f32 + 0.5) / scale as f32 - 0.5)
        }
        CoordinateTransformMode::AlignCorners => {
            let nominal_output_size = input_size as f64 * scale;
            if output_size == 1 || nominal_output_size <= 1.0 {
                0.0
            } else {
                output * (input_size - 1) as f64 / (nominal_output_size - 1.0)
            }
        }
        // ONNX float scales round a reciprocal such as 1 / (1 / 300) before floor.
        CoordinateTransformMode::Asymmetric => f64::from(output as f32 / scale as f32),
        CoordinateTransformMode::TfHalfPixelForNn => (output + 0.5) / scale,
        CoordinateTransformMode::TfCropAndResize => {
            let [start, end] = crop_roi.ok_or_else(|| {
                TynxError::Shape("Resize tf_crop_and_resize is missing ROI values".into())
            })?;
            let last = input_size.saturating_sub(1) as f64;
            if output_size > 1 {
                start * last + output * (end - start) * last / (output_size - 1) as f64
            } else {
                0.5 * (start + end) * last
            }
        }
    })
}

fn clamp_index(index: i64, size: usize) -> i64 {
    index.clamp(0, size as i64 - 1)
}

fn cubic_weight(distance: f64, coefficient: f64) -> f64 {
    let distance = distance.abs();
    if distance <= 1.0 {
        (coefficient + 2.0) * distance.powi(3) - (coefficient + 3.0) * distance.powi(2) + 1.0
    } else if distance < 2.0 {
        coefficient * distance.powi(3) - 5.0 * coefficient * distance.powi(2)
            + 8.0 * coefficient * distance
            - 4.0 * coefficient
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use onnx_ir::{
        DType,
        ir::RuntimeInputRef,
        node::resize::{ResizeConfig, ResizeNodeBuilder},
    };

    use super::*;

    fn resize_1d(data: Vec<f32>, shape: [usize; 3], config: ResizeConfig) -> Result<DynTensor> {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 3, DType::F32)
            .output_tensor("y", 3, DType::F32)
            .config(config)
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(TensorData::new(data, shape), 3, &device)?,
        );
        resize(&node, &env, &device)?.remove(0).into_tensor()
    }

    fn nearest(scale: f32) -> ResizeConfig {
        ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: NearestMode::Floor,
            scales: Some(ResizeScales::Static(vec![scale])),
            ..Default::default()
        }
    }

    #[test]
    fn ncw_resizes_only_time_and_preserves_singletons() {
        let x = vec![0., 4., 8., 12.];
        let y = resize_1d(x.clone(), [1, 2, 2], nearest(2.)).unwrap();
        assert_eq!(y.dims(), [1, 2, 4]);
        assert_eq!(
            y.into_data().iter::<f32>().collect::<Vec<_>>(),
            [0., 0., 4., 4., 8., 8., 12., 12.]
        );
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            sizes: Some(ResizeSizes::Static(vec![4])),
            ..Default::default()
        };
        let y = resize_1d(x, [1, 2, 2], config.clone()).unwrap();
        assert_eq!(y.dims(), [1, 2, 4]);
        assert_eq!(
            y.into_data().iter::<f32>().collect::<Vec<_>>(),
            [0., 1., 3., 4., 8., 9., 11., 12.]
        );
        let y = resize_1d(vec![7., 9.], [2, 1, 1], config).unwrap();
        assert_eq!(y.dims(), [2, 1, 4]);
        assert_eq!(
            y.into_data().iter::<f32>().collect::<Vec<_>>(),
            [7., 7., 7., 7., 9., 9., 9., 9.]
        );
    }

    #[test]
    fn ncw_interpolates_large_and_reciprocal_scales() {
        let linear = |scale| ResizeConfig {
            mode: ResizeMode::Linear,
            scales: Some(ResizeScales::Static(vec![scale])),
            ..Default::default()
        };
        let y = resize_1d(vec![0., 1.], [1, 1, 2], linear(300.)).unwrap();
        assert_eq!(y.dims(), [1, 1, 600]);
        for (i, sample) in y.into_data().iter::<f32>().enumerate() {
            let expected = ((i as f32 + 0.5) / 300. - 0.5).clamp(0., 1.);
            assert!((sample - expected).abs() < 1e-6);
        }
        let ramp = (0..600).map(|i| i as f32).collect::<Vec<_>>();
        let y = resize_1d(ramp.clone(), [1, 1, 600], linear(1. / 300.)).unwrap();
        assert_eq!(y.dims(), [1, 1, 2]);
        let actual = y.into_data().iter::<f32>().collect::<Vec<_>>();
        assert!((actual[0] - 149.5).abs() < 0.0001 && (actual[1] - 449.5).abs() < 0.0001);
        let y = resize_1d(ramp, [1, 1, 600], nearest(1. / 300.)).unwrap();
        assert_eq!(y.into_data().iter::<f32>().collect::<Vec<_>>(), [0., 300.]);
        let alternating = (0..24000).map(|i| (i % 2) as f32).collect();
        let y = resize_1d(alternating, [1, 1, 24000], linear(1. / 300.)).unwrap();
        assert_eq!(y.into_data().iter::<f32>().collect::<Vec<_>>(), [0.5; 80]);
    }

    #[test]
    fn ncw_accepts_full_runtime_sizes_and_rejects_nonspatial_changes() {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 3, DType::F32)
            .input_tensor("sizes", 1, DType::I64)
            .output_tensor("y", 3, DType::F32)
            .config(ResizeConfig {
                sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                    name: "sizes".into(),
                    input_index: 1,
                })),
                ..Default::default()
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(TensorData::new(vec![2f32, 4.], [1, 1, 2]), 3, &device)
                .unwrap(),
        );
        env.insert("sizes".into(), Value::Shape(vec![1, 1, 4]));
        let y = resize(&node, &env, &device)
            .unwrap()
            .remove(0)
            .into_tensor()
            .unwrap();
        assert_eq!(y.dims(), [1, 1, 4]);
        for sizes in [
            vec![2, 1, 4],
            vec![1, 2, 4],
            vec![1, 1, 0],
            vec![1, 4],
            vec![i64::MAX],
            vec![1, 1, 1 << 40],
        ] {
            env.insert("sizes".into(), Value::Shape(sizes));
            assert!(resize(&node, &env, &device).is_err());
        }
        for scale in [0., f32::NAN, f32::INFINITY, 0.1, 1e12] {
            assert!(resize_1d(vec![1., 2.], [1, 1, 2], nearest(scale)).is_err());
        }
    }

    #[test]
    fn linearly_resizes_a_spatial_crop() {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("roi", 1, DType::F32)
            .input_tensor("sizes", 1, DType::I64)
            .output_tensor("y", 4, DType::F32)
            .config(ResizeConfig {
                mode: ResizeMode::Linear,
                sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                    name: "sizes".into(),
                    input_index: 2,
                })),
                coordinate_transformation_mode: CoordinateTransformMode::TfCropAndResize,
                ..Default::default()
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(
                TensorData::new(
                    (1..=16).map(|value| value as f32).collect::<Vec<_>>(),
                    [1, 1, 4, 4],
                ),
                4,
                &device,
            )
            .unwrap(),
        );
        env.insert(
            "roi".into(),
            Value::from_tensor_data(
                TensorData::new(vec![0.0_f32, 0.0, 0.4, 0.6, 1.0, 1.0, 0.6, 0.8], [8]),
                1,
                &device,
            )
            .unwrap(),
        );
        env.insert(
            "sizes".into(),
            Value::from_tensor_data(TensorData::new(vec![1_i64, 1, 3, 3], [4]), 1, &device)
                .unwrap(),
        );

        let output = resize(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap();

        assert_eq!(output.dims(), [1, 1, 3, 3]);
        let output = output.into_data().iter::<f32>().collect::<Vec<_>>();
        let expected = [7.6_f32, 7.9, 8.2, 8.8, 9.1, 9.4, 10.0, 10.3, 10.6];
        assert!(
            output
                .iter()
                .zip(expected)
                .all(|(actual, expected)| (actual - expected).abs() < 1e-5)
        );
    }

    #[test]
    fn nearest_asymmetric_floor_repeats_source_cells() {
        assert_eq!(
            nearest_indices(
                2,
                4,
                2.0,
                &CoordinateTransformMode::Asymmetric,
                &NearestMode::Floor,
                None,
            )
            .unwrap(),
            [0, 0, 1, 1]
        );
    }

    #[test]
    fn nearest_align_corners_reaches_both_edges() {
        assert_eq!(
            nearest_indices(
                3,
                5,
                5.0 / 3.0,
                &CoordinateTransformMode::AlignCorners,
                &NearestMode::RoundPreferFloor,
                None,
            )
            .unwrap(),
            [0, 0, 1, 1, 2]
        );
    }

    #[test]
    fn cubic_weights_interpolate_and_sum_to_one() {
        let weights = (-1..=2)
            .map(|index| cubic_weight(0.25 - index as f64, -0.75))
            .sum::<f64>();
        assert!((weights - 1.0).abs() < 1e-12);
    }
}
