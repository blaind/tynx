//! Shared eager and ONNX GridSample execution.

use burn::tensor::{
    Bool, Device, Int, Slice, Tensor, TensorData,
    ops::{GridSampleOptions, GridSamplePaddingMode as BurnPaddingMode, InterpolateMode},
};
use onnx_ir::node::grid_sample::{
    GridSampleMode as OnnxGridSampleMode, GridSampleNode, GridSamplePaddingMode as OnnxPaddingMode,
};

use super::{Env, resolve, shape};
use crate::{DynTensor, Result, TynxError, Value, workspace::check_result};

/// Interpolation algorithm used by [`grid_sample_values`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridSampleMode {
    /// Bilinear interpolation for rank-4 input and trilinear interpolation for rank-5 input.
    Bilinear,
    /// Select the nearest input value, rounding halfway coordinates to even.
    Nearest,
    /// Bicubic interpolation for rank-4 input.
    Bicubic,
}

/// Behavior for sampling coordinates outside the input extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridSamplePaddingMode {
    /// Return zero outside the input extent.
    Zeros,
    /// Clamp coordinates to the closest border value.
    Border,
    /// Reflect coordinates at the input boundaries.
    Reflection,
}

pub(super) fn execute_node(
    node: &GridSampleNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let input = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?;
    let grid = resolve::at(env, &node.name, &node.inputs, 1, device)?.into_tensor()?;
    let mode = match node.config.mode {
        OnnxGridSampleMode::Bilinear => GridSampleMode::Bilinear,
        OnnxGridSampleMode::Nearest => GridSampleMode::Nearest,
        OnnxGridSampleMode::Bicubic => GridSampleMode::Bicubic,
    };
    let padding_mode = match node.config.padding_mode {
        OnnxPaddingMode::Zeros => GridSamplePaddingMode::Zeros,
        OnnxPaddingMode::Border => GridSamplePaddingMode::Border,
        OnnxPaddingMode::Reflection => GridSamplePaddingMode::Reflection,
    };

    let (input_dims, grid_dims) = (input.dims(), grid.dims());
    if input_dims.len() == grid_dims.len() && input_dims.len() > 2 {
        let output_dims = [&input_dims[..2], &grid_dims[1..grid_dims.len() - 1]].concat();
        check_result(&output_dims, input.dtype(), device)?;
    }

    Ok(vec![Value::Tensor(grid_sample_values(
        input,
        grid,
        mode,
        padding_mode,
        node.config.align_corners,
    )?)])
}

/// Sample rank-4 images or rank-5 volumes at normalized grid coordinates.
///
/// Input layouts are `(N, C, H, W)` and `(N, C, D, H, W)`; grid layouts are
/// `(N, H, W, 2)` and `(N, D, H, W, 3)` respectively.
pub fn grid_sample_values(
    input: DynTensor,
    grid: DynTensor,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> Result<DynTensor> {
    let input_device = input.device();
    let grid_device = grid.device();
    if input_device.clone().inner() != grid_device.clone().inner() {
        return Err(TynxError::TensorDeviceMismatch {
            operation: "grid_sample".to_string(),
            left: format!("{input_device:?}"),
            right: format!("{grid_device:?}"),
        });
    }
    shape::check_not_empty("GridSample", &input.dims())?;
    shape::check_not_empty("GridSample", &grid.dims())?;
    let grid = grid.cast(input.dtype());

    match (input, grid) {
        (DynTensor::R4(input), DynTensor::R4(grid)) => grid_sample_2d(
            input,
            grid,
            mode,
            padding_mode,
            align_corners,
            &input_device,
        ),
        (DynTensor::R5(input), DynTensor::R5(grid)) => grid_sample_3d(
            input,
            grid,
            mode,
            padding_mode,
            align_corners,
            &input_device,
        ),
        (input, grid) if input.rank() != grid.rank() => Err(TynxError::Shape(format!(
            "grid_sample input and grid ranks differ: {} and {}",
            input.rank(),
            grid.rank()
        ))),
        (input, _) => Err(TynxError::UnsupportedOp(format!(
            "grid_sample rank {} (only 2D and 3D spatial sampling are supported)",
            input.rank()
        ))),
    }
}

fn grid_sample_2d(
    input: Tensor<4>,
    grid: Tensor<4>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
    device: &Device,
) -> Result<DynTensor> {
    let input_dims = input.dims();
    let grid_dims = grid.dims();
    if grid_dims[3] != 2 {
        return Err(TynxError::Shape(format!(
            "grid_sample 2D grid last dimension must be 2, got {}",
            grid_dims[3]
        )));
    }
    if input_dims[0] != grid_dims[0] {
        return Err(TynxError::Shape(format!(
            "grid_sample batch dimensions differ: {} and {}",
            input_dims[0], grid_dims[0]
        )));
    }

    if input_dims[2] == 0 || input_dims[3] == 0 {
        return Err(TynxError::Shape(
            "grid_sample input spatial dimensions must be positive".into(),
        ));
    }

    let mode = match mode {
        GridSampleMode::Bilinear => InterpolateMode::Bilinear,
        GridSampleMode::Nearest => {
            return Ok(nearest_grid_sample(
                input,
                grid,
                padding_mode,
                align_corners,
            ));
        }
        GridSampleMode::Bicubic => {
            return bicubic_grid_sample(input, grid, &padding_mode, align_corners, device);
        }
    };
    let padding_mode = match padding_mode {
        GridSamplePaddingMode::Zeros => BurnPaddingMode::Zeros,
        GridSamplePaddingMode::Border => BurnPaddingMode::Border,
        GridSamplePaddingMode::Reflection => BurnPaddingMode::Reflection,
    };
    let options = GridSampleOptions::new(mode)
        .with_padding_mode(padding_mode)
        .with_align_corners(align_corners);

    Ok(DynTensor::R4(input.grid_sample_2d(grid, options)))
}

fn grid_sample_3d(
    input: Tensor<5>,
    grid: Tensor<5>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
    device: &Device,
) -> Result<DynTensor> {
    let input_dims = input.dims();
    let grid_dims = grid.dims();
    if grid_dims[4] != 3 {
        return Err(TynxError::Shape(format!(
            "grid_sample 3D grid last dimension must be 3, got {}",
            grid_dims[4]
        )));
    }
    if input_dims[0] != grid_dims[0] {
        return Err(TynxError::Shape(format!(
            "grid_sample batch dimensions differ: {} and {}",
            input_dims[0], grid_dims[0]
        )));
    }
    if input_dims[2] == 0 || input_dims[3] == 0 || input_dims[4] == 0 {
        return Err(TynxError::Shape(
            "grid_sample input spatial dimensions must be positive".into(),
        ));
    }
    if matches!(mode, GridSampleMode::Bicubic) {
        return Err(TynxError::UnsupportedOp(
            "GridSample bicubic mode requires a rank-4 input".to_string(),
        ));
    }

    volumetric_grid_sample(input, grid, &mode, &padding_mode, align_corners, device)
}

fn volumetric_grid_sample(
    input: Tensor<5>,
    grid: Tensor<5>,
    mode: &GridSampleMode,
    padding: &GridSamplePaddingMode,
    align_corners: bool,
    device: &Device,
) -> Result<DynTensor> {
    let [batch, channels, input_depth, input_height, input_width] = input.dims();
    let [_, output_depth, output_height, output_width, _] = grid.dims();
    if input_depth == 0 || input_height == 0 || input_width == 0 {
        return Err(TynxError::Shape(
            "GridSample input spatial dimensions must be positive".into(),
        ));
    }
    let dtype = input.dtype();
    let input = DynTensor::R5(input)
        .read()?
        .iter::<f64>()
        .collect::<Vec<_>>();
    let grid = DynTensor::R5(grid)
        .read()?
        .iter::<f64>()
        .collect::<Vec<_>>();
    let mut output =
        Vec::with_capacity(batch * channels * output_depth * output_height * output_width);

    for n in 0..batch {
        for c in 0..channels {
            for output_z in 0..output_depth {
                for output_y in 0..output_height {
                    for output_x in 0..output_width {
                        let grid_offset = (((n * output_depth + output_z) * output_height
                            + output_y)
                            * output_width
                            + output_x)
                            * 3;
                        let source_x = denormalize(grid[grid_offset], input_width, align_corners);
                        let source_y =
                            denormalize(grid[grid_offset + 1], input_height, align_corners);
                        let source_z =
                            denormalize(grid[grid_offset + 2], input_depth, align_corners);
                        let value = match mode {
                            GridSampleMode::Bilinear => sample_trilinear(
                                &input,
                                n,
                                c,
                                [source_z, source_y, source_x],
                                [channels, input_depth, input_height, input_width],
                                padding,
                                align_corners,
                            ),
                            GridSampleMode::Nearest => sample_value_3d(
                                &input,
                                n,
                                c,
                                source_z.round_ties_even() as i64,
                                source_y.round_ties_even() as i64,
                                source_x.round_ties_even() as i64,
                                [channels, input_depth, input_height, input_width],
                                padding,
                                align_corners,
                            ),
                            GridSampleMode::Bicubic => {
                                return Err(TynxError::UnsupportedOp(
                                    "GridSample bicubic dispatch invariant".to_string(),
                                ));
                            }
                        };
                        output.push(value);
                    }
                }
            }
        }
    }

    Ok(DynTensor::from_data(
        TensorData::new(
            output,
            [batch, channels, output_depth, output_height, output_width],
        ),
        5,
        device,
    )?
    .cast(dtype))
}

#[allow(clippy::too_many_arguments)]
fn sample_trilinear(
    input: &[f64],
    batch: usize,
    channel: usize,
    coordinates: [f64; 3],
    dims: [usize; 4],
    padding: &GridSamplePaddingMode,
    align_corners: bool,
) -> f64 {
    let [z, y, x] = coordinates;
    let z0 = z.floor() as i64;
    let y0 = y.floor() as i64;
    let x0 = x.floor() as i64;
    let z_weight = z - z0 as f64;
    let y_weight = y - y0 as f64;
    let x_weight = x - x0 as f64;
    let mut value = 0.0;

    for z_offset in 0..=1 {
        let z_mix = if z_offset == 0 {
            1.0 - z_weight
        } else {
            z_weight
        };
        for y_offset in 0..=1 {
            let y_mix = if y_offset == 0 {
                1.0 - y_weight
            } else {
                y_weight
            };
            for x_offset in 0..=1 {
                let x_mix = if x_offset == 0 {
                    1.0 - x_weight
                } else {
                    x_weight
                };
                value += sample_value_3d(
                    input,
                    batch,
                    channel,
                    z0 + z_offset,
                    y0 + y_offset,
                    x0 + x_offset,
                    dims,
                    padding,
                    align_corners,
                ) * z_mix
                    * y_mix
                    * x_mix;
            }
        }
    }
    value
}

#[allow(clippy::too_many_arguments)]
fn sample_value_3d(
    input: &[f64],
    batch: usize,
    channel: usize,
    z: i64,
    y: i64,
    x: i64,
    dims: [usize; 4],
    padding: &GridSamplePaddingMode,
    align_corners: bool,
) -> f64 {
    let [channels, depth, height, width] = dims;
    let Some(z) = padded_index(z, depth, padding, align_corners) else {
        return 0.0;
    };
    let Some(y) = padded_index(y, height, padding, align_corners) else {
        return 0.0;
    };
    let Some(x) = padded_index(x, width, padding, align_corners) else {
        return 0.0;
    };
    input[(((batch * channels + channel) * depth + z) * height + y) * width + x]
}

fn bicubic_grid_sample(
    input: Tensor<4>,
    grid: Tensor<4>,
    padding: &GridSamplePaddingMode,
    align_corners: bool,
    device: &Device,
) -> Result<DynTensor> {
    let [batch, channels, input_height, input_width] = input.dims();
    let [_, output_height, output_width, _] = grid.dims();
    if input_height == 0 || input_width == 0 {
        return Err(TynxError::Shape(
            "GridSample input spatial dimensions must be positive".into(),
        ));
    }
    let dtype = input.dtype();
    let input = DynTensor::R4(input)
        .read()?
        .iter::<f64>()
        .collect::<Vec<_>>();
    let grid = DynTensor::R4(grid)
        .read()?
        .iter::<f64>()
        .collect::<Vec<_>>();
    let mut output = Vec::with_capacity(batch * channels * output_height * output_width);

    for n in 0..batch {
        for c in 0..channels {
            for output_y in 0..output_height {
                for output_x in 0..output_width {
                    let grid_offset =
                        ((n * output_height + output_y) * output_width + output_x) * 2;
                    let source_x = denormalize(grid[grid_offset], input_width, align_corners);
                    let source_y = denormalize(grid[grid_offset + 1], input_height, align_corners);
                    let base_x = source_x.floor() as i64;
                    let base_y = source_y.floor() as i64;
                    let mut value = 0.0;

                    for y_tap in -1..=2 {
                        let y = base_y + y_tap;
                        let y_weight = cubic_weight(source_y - y as f64);
                        for x_tap in -1..=2 {
                            let x = base_x + x_tap;
                            let x_weight = cubic_weight(source_x - x as f64);
                            value += sample_value(
                                &input,
                                n,
                                c,
                                y,
                                x,
                                [channels, input_height, input_width],
                                padding,
                                align_corners,
                            ) * y_weight
                                * x_weight;
                        }
                    }
                    output.push(value);
                }
            }
        }
    }

    Ok(DynTensor::from_data(
        TensorData::new(output, [batch, channels, output_height, output_width]),
        4,
        device,
    )?
    .cast(dtype))
}

fn denormalize(coordinate: f64, size: usize, align_corners: bool) -> f64 {
    if align_corners {
        (coordinate + 1.0) * (size.saturating_sub(1)) as f64 / 2.0
    } else {
        ((coordinate + 1.0) * size as f64 - 1.0) / 2.0
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_value(
    input: &[f64],
    batch: usize,
    channel: usize,
    y: i64,
    x: i64,
    dims: [usize; 3],
    padding: &GridSamplePaddingMode,
    align_corners: bool,
) -> f64 {
    let [channels, height, width] = dims;
    let Some(y) = padded_index(y, height, padding, align_corners) else {
        return 0.0;
    };
    let Some(x) = padded_index(x, width, padding, align_corners) else {
        return 0.0;
    };
    input[((batch * channels + channel) * height + y) * width + x]
}

fn padded_index(
    index: i64,
    size: usize,
    padding: &GridSamplePaddingMode,
    align_corners: bool,
) -> Option<usize> {
    match padding {
        GridSamplePaddingMode::Zeros => usize::try_from(index).ok().filter(|index| *index < size),
        GridSamplePaddingMode::Border => Some(index.clamp(0, size as i64 - 1) as usize),
        GridSamplePaddingMode::Reflection => {
            let (low, high) = if align_corners {
                (0.0, size.saturating_sub(1) as f64)
            } else {
                (-0.5, size as f64 - 0.5)
            };
            Some(reflect(index as f64, low, high).clamp(0.0, (size - 1) as f64) as usize)
        }
    }
}

fn reflect(coordinate: f64, low: f64, high: f64) -> f64 {
    let span = high - low;
    if span == 0.0 {
        return 0.0;
    }
    let distance = (coordinate - low).abs();
    let flips = (distance / span).floor() as i64;
    let remainder = distance - flips as f64 * span;
    if flips % 2 == 0 {
        low + remainder
    } else {
        high - remainder
    }
}

fn cubic_weight(distance: f64) -> f64 {
    const COEFFICIENT: f64 = -0.75;
    let distance = distance.abs();
    if distance <= 1.0 {
        (COEFFICIENT + 2.0) * distance.powi(3) - (COEFFICIENT + 3.0) * distance.powi(2) + 1.0
    } else if distance < 2.0 {
        COEFFICIENT * distance.powi(3) - 5.0 * COEFFICIENT * distance.powi(2)
            + 8.0 * COEFFICIENT * distance
            - 4.0 * COEFFICIENT
    } else {
        0.0
    }
}

/// Gather the nearest input value for every grid point.
///
/// Burn's CubeCL backends implement only bilinear `grid_sample_2d`, so nearest sampling is a
/// gather that every backend supports. Indices follow ONNX: round halfway coordinates to even,
/// then resolve padding on the rounded index.
fn nearest_grid_sample(
    input: Tensor<4>,
    grid: Tensor<4>,
    padding: GridSamplePaddingMode,
    align_corners: bool,
) -> DynTensor {
    let [batch, channels, height, width] = input.dims();
    let [_, output_height, output_width, _] = grid.dims();
    let points = output_height * output_width;
    let coordinate = |axis: usize| {
        grid.clone()
            .slice([
                Slice::full(),
                Slice::full(),
                Slice::full(),
                Slice::new(axis as isize, Some(axis as isize + 1), 1),
            ])
            .reshape([batch, 1, points])
    };
    let (x, x_inside) = nearest_index(coordinate(0), width, padding, align_corners);
    let (y, y_inside) = nearest_index(coordinate(1), height, padding, align_corners);

    let index = y
        .mul_scalar(width as i64)
        .add(x)
        .expand([batch, channels, points]);
    let mut output = input
        .reshape([batch, channels, height * width])
        .gather(2, index);
    if let (Some(x_inside), Some(y_inside)) = (x_inside, y_inside) {
        let outside = x_inside
            .bool_and(y_inside)
            .bool_not()
            .expand([batch, channels, points]);
        output = output.mask_fill(outside, 0.0);
    }
    DynTensor::R4(output.reshape([batch, channels, output_height, output_width]))
}

/// Map normalized coordinates to in-bounds source indices of an axis with `size` samples.
///
/// Zero padding also returns which rounded indices lie inside the input.
fn nearest_index(
    coordinate: Tensor<3>,
    size: usize,
    padding: GridSamplePaddingMode,
    align_corners: bool,
) -> (Tensor<3, Int>, Option<Tensor<3, Bool>>) {
    let last = (size - 1) as f64;
    let position = if align_corners {
        coordinate.add_scalar(1.0).mul_scalar(last / 2.0)
    } else {
        coordinate
            .add_scalar(1.0)
            .mul_scalar(size as f64 / 2.0)
            .sub_scalar(0.5)
    }
    .round();
    let inside = matches!(padding, GridSamplePaddingMode::Zeros).then(|| {
        position
            .clone()
            .greater_equal_elem(0.0)
            .bool_and(position.clone().lower_equal_elem(last))
    });
    let position = match padding {
        GridSamplePaddingMode::Zeros | GridSamplePaddingMode::Border => position,
        GridSamplePaddingMode::Reflection => reflect_position(position, size, align_corners),
    };
    // Clamping again after the conversion keeps NaN coordinates inside the gather.
    let index = position
        .clamp(0.0, last)
        .floor()
        .int()
        .clamp(0, size as i64 - 1);
    (index, inside)
}

/// Tensor form of [`padded_index`]'s reflection for rounded positions.
fn reflect_position(position: Tensor<3>, size: usize, align_corners: bool) -> Tensor<3> {
    let (low, high) = if align_corners {
        (0.0, (size - 1) as f64)
    } else {
        (-0.5, size as f64 - 0.5)
    };
    let span = high - low;
    if span == 0.0 {
        return position.zeros_like();
    }
    let distance = position.sub_scalar(low).abs();
    let flips = distance.clone().div_scalar(span).floor();
    let remainder = distance - flips.clone().mul_scalar(span);
    let odd = flips.remainder_scalar(2.0).equal_elem(1.0);
    remainder
        .clone()
        .add_scalar(low)
        .mask_where(odd, remainder.neg().add_scalar(high))
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use onnx_ir::{
        DType,
        node::grid_sample::{
            GridSampleConfig, GridSampleMode as OnnxGridSampleMode, GridSampleNodeBuilder,
        },
    };

    use super::*;

    #[test]
    fn samples_a_bilinear_center_point() {
        let node = GridSampleNodeBuilder::new("grid_sample")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("grid", 4, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(GridSampleConfig {
                mode: OnnxGridSampleMode::Bilinear,
                padding_mode: OnnxPaddingMode::Border,
                align_corners: true,
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(
                TensorData::new(vec![1.0_f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]),
                4,
                &device,
            )
            .unwrap(),
        );
        env.insert(
            "grid".into(),
            Value::from_tensor_data(
                TensorData::new(vec![0.0_f32, 0.0], [1, 1, 1, 2]),
                4,
                &device,
            )
            .unwrap(),
        );

        let output = execute_node(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [2.5]);
    }

    #[test]
    fn nearest_halfway_coordinates_round_to_even() {
        let node = GridSampleNodeBuilder::new("grid_sample")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("grid", 4, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(GridSampleConfig {
                mode: OnnxGridSampleMode::Nearest,
                align_corners: true,
                ..Default::default()
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(
                TensorData::new(vec![1.0_f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]),
                4,
                &device,
            )
            .unwrap(),
        );
        env.insert(
            "grid".into(),
            Value::from_tensor_data(
                TensorData::new(vec![0.0_f32, 0.0], [1, 1, 1, 2]),
                4,
                &device,
            )
            .unwrap(),
        );

        let output = execute_node(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [1.0]);
    }

    #[test]
    fn nearest_padding_matches_the_reference_on_the_default_device() {
        const HEIGHT: usize = 3;
        const WIDTH: usize = 4;
        // Every denormalized position is exact in f32, including the halfway ones.
        const X: [f64; 12] = [
            -2.75, -1.75, -1.25, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.25, 2.75,
        ];
        const Y: [f64; 12] = [
            1.0, 2.75, -1.0, 0.5, -2.75, 1.25, -0.25, 0.0, -1.25, 1.75, 0.25, -1.75,
        ];
        let device = Device::default();
        let input = (1..=HEIGHT * WIDTH)
            .map(|value| value as f64)
            .collect::<Vec<_>>();
        let grid = X
            .iter()
            .zip(Y)
            .flat_map(|(x, y)| [*x as f32, y as f32])
            .collect::<Vec<_>>();

        for padding in [
            GridSamplePaddingMode::Zeros,
            GridSamplePaddingMode::Border,
            GridSamplePaddingMode::Reflection,
        ] {
            for align_corners in [false, true] {
                let expected = X
                    .iter()
                    .zip(Y)
                    .map(|(x, y)| {
                        let x = denormalize(*x, WIDTH, align_corners).round_ties_even();
                        let y = denormalize(y, HEIGHT, align_corners).round_ties_even();
                        sample_value(
                            &input,
                            0,
                            0,
                            y as i64,
                            x as i64,
                            [1, HEIGHT, WIDTH],
                            &padding,
                            align_corners,
                        ) as f32
                    })
                    .collect::<Vec<_>>();
                let input = DynTensor::from_data(
                    TensorData::new(
                        input.iter().map(|value| *value as f32).collect(),
                        [1, 1, HEIGHT, WIDTH],
                    ),
                    4,
                    &device,
                )
                .unwrap();
                let grid = DynTensor::from_data(
                    TensorData::new(grid.clone(), [1, 1, X.len(), 2]),
                    4,
                    &device,
                )
                .unwrap();

                let output = grid_sample_values(
                    input,
                    grid,
                    GridSampleMode::Nearest,
                    padding,
                    align_corners,
                )
                .unwrap()
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>();

                assert_eq!(
                    output, expected,
                    "{padding:?}, align_corners={align_corners}"
                );
            }
        }
    }

    #[test]
    fn samples_a_bicubic_integer_coordinate() {
        let node = GridSampleNodeBuilder::new("grid_sample")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("grid", 4, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(GridSampleConfig {
                mode: OnnxGridSampleMode::Bicubic,
                padding_mode: OnnxPaddingMode::Border,
                align_corners: true,
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(TensorData::new(vec![1.0_f32], [1, 1, 1, 1]), 4, &device)
                .unwrap(),
        );
        env.insert(
            "grid".into(),
            Value::from_tensor_data(TensorData::new(vec![0.0_f32; 2], [1, 1, 1, 2]), 4, &device)
                .unwrap(),
        );

        let output = execute_node(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [1.0]);
    }

    #[test]
    fn samples_a_trilinear_center_point() {
        let node = GridSampleNodeBuilder::new("grid_sample")
            .input_tensor("x", 5, DType::F32)
            .input_tensor("grid", 5, DType::F32)
            .output_tensor("y", 5, DType::F32)
            .config(GridSampleConfig {
                mode: OnnxGridSampleMode::Bilinear,
                padding_mode: OnnxPaddingMode::Border,
                align_corners: true,
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(
                TensorData::new(
                    vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                    [1, 1, 2, 2, 2],
                ),
                5,
                &device,
            )
            .unwrap(),
        );
        env.insert(
            "grid".into(),
            Value::from_tensor_data(
                TensorData::new(vec![0.0_f32; 3], [1, 1, 1, 1, 3]),
                5,
                &device,
            )
            .unwrap(),
        );

        let output = execute_node(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [4.5]);
    }

    #[test]
    fn volumetric_nearest_halfway_coordinates_round_to_even() {
        let node = GridSampleNodeBuilder::new("grid_sample")
            .input_tensor("x", 5, DType::F32)
            .input_tensor("grid", 5, DType::F32)
            .output_tensor("y", 5, DType::F32)
            .config(GridSampleConfig {
                mode: OnnxGridSampleMode::Nearest,
                align_corners: true,
                ..Default::default()
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(
                TensorData::new(
                    vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                    [1, 1, 2, 2, 2],
                ),
                5,
                &device,
            )
            .unwrap(),
        );
        env.insert(
            "grid".into(),
            Value::from_tensor_data(
                TensorData::new(vec![0.0_f32; 3], [1, 1, 1, 1, 3]),
                5,
                &device,
            )
            .unwrap(),
        );

        let output = execute_node(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [1.0]);
    }
}
