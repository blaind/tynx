//! Shared spatial shape and padding helpers.

use burn::tensor::Tensor;
use onnx_ir::node::padding::{AutoPad, PaddingConfig1d, PaddingConfig2d, PaddingConfig3d};

use crate::{DynTensor, Result, TynxError};

pub(super) fn padding1d(
    input: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    padding: &PaddingConfig1d,
    auto_pad: &AutoPad,
    ceil_mode: bool,
) -> [(usize, usize); 1] {
    [resolve_axis(
        input,
        kernel,
        stride,
        dilation,
        padding.as_tuple(),
        auto_pad,
        ceil_mode,
    )]
}

/// Resolve ONNX two-dimensional explicit or automatic padding into axis start/end pairs.
pub fn padding2d(
    input: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    padding: &PaddingConfig2d,
    auto_pad: &AutoPad,
    ceil_mode: bool,
) -> [(usize, usize); 2] {
    let (top, left, bottom, right) = padding.as_tuple();
    [
        resolve_axis(
            input[0],
            kernel[0],
            stride[0],
            dilation[0],
            (top, bottom),
            auto_pad,
            ceil_mode,
        ),
        resolve_axis(
            input[1],
            kernel[1],
            stride[1],
            dilation[1],
            (left, right),
            auto_pad,
            ceil_mode,
        ),
    ]
}

pub(super) fn padding3d(
    input: [usize; 3],
    kernel: [usize; 3],
    stride: [usize; 3],
    dilation: [usize; 3],
    padding: &PaddingConfig3d,
    auto_pad: &AutoPad,
    ceil_mode: bool,
) -> [(usize, usize); 3] {
    let (front, top, left, back, bottom, right) = padding.as_tuple();
    [
        resolve_axis(
            input[0],
            kernel[0],
            stride[0],
            dilation[0],
            (front, back),
            auto_pad,
            ceil_mode,
        ),
        resolve_axis(
            input[1],
            kernel[1],
            stride[1],
            dilation[1],
            (top, bottom),
            auto_pad,
            ceil_mode,
        ),
        resolve_axis(
            input[2],
            kernel[2],
            stride[2],
            dilation[2],
            (left, right),
            auto_pad,
            ceil_mode,
        ),
    ]
}

fn resolve_axis(
    input: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    explicit: (usize, usize),
    auto_pad: &AutoPad,
    ceil_mode: bool,
) -> (usize, usize) {
    // `check_windows` refuses a stride of zero afterwards.
    let stride = stride.max(1);
    let effective_kernel = kernel
        .saturating_sub(1)
        .saturating_mul(dilation)
        .saturating_add(1);
    let (start, mut end) = match auto_pad {
        AutoPad::NotSet => explicit,
        AutoPad::Valid => (0, 0),
        AutoPad::SameUpper | AutoPad::SameLower => {
            let output = input.div_ceil(stride);
            let total = output
                .saturating_sub(1)
                .saturating_mul(stride)
                .saturating_add(effective_kernel)
                .saturating_sub(input);
            let small = total / 2;
            let large = total - small;
            if matches!(auto_pad, AutoPad::SameLower) {
                (large, small)
            } else {
                (small, large)
            }
        }
    };

    if ceil_mode {
        let padded = input.saturating_add(start).saturating_add(end);
        if padded >= effective_kernel {
            let numerator = padded - effective_kernel;
            let mut output = numerator.div_ceil(stride) + 1;
            if output > 0 && (output - 1).saturating_mul(stride) >= input.saturating_add(start) {
                output -= 1;
            }
            let required = output
                .saturating_sub(1)
                .saturating_mul(stride)
                .saturating_add(effective_kernel);
            end = end.saturating_add(required.saturating_sub(padded));
        }
    }
    (start, end)
}

/// Count the positions of a kernel, or refuse one that does not fit into the padded input.
///
/// Burn panics on some of them and returns made-up values for others.
pub(super) fn check_windows(
    input: &[usize],
    kernel: &[usize],
    stride: &[usize],
    dilation: &[usize],
    padding: &[(usize, usize)],
) -> Result<Vec<usize>> {
    let mut output = Vec::with_capacity(padding.len());
    for (axis, &(before, after)) in padding.iter().enumerate() {
        if kernel[axis] == 0 || stride[axis] == 0 || dilation[axis] == 0 {
            return Err(TynxError::Shape(
                "the kernel, stride and dilation must be positive".to_string(),
            ));
        }
        let extent = (kernel[axis] - 1)
            .saturating_mul(dilation[axis])
            .saturating_add(1);
        let padded = input[axis].saturating_add(before).saturating_add(after);
        if padded < extent {
            return Err(TynxError::Shape(format!(
                "a kernel over {extent} elements does not fit into {padded} elements of spatial axis {axis} for spatial size {input:?}"
            )));
        }
        output.push((padded - extent) / stride[axis] + 1);
    }
    Ok(output)
}

pub(super) fn rank3(tensor: DynTensor) -> Result<Tensor<3>> {
    match tensor {
        DynTensor::R3(tensor) => Ok(tensor),
        tensor => Err(TynxError::Shape(format!(
            "operation requires rank 3, got rank {}",
            tensor.rank()
        ))),
    }
}

pub(super) fn rank4(tensor: DynTensor) -> Result<Tensor<4>> {
    match tensor {
        DynTensor::R4(tensor) => Ok(tensor),
        tensor => Err(TynxError::Shape(format!(
            "operation requires rank 4, got rank {}",
            tensor.rank()
        ))),
    }
}

pub(super) fn rank5(tensor: DynTensor) -> Result<Tensor<5>> {
    match tensor {
        DynTensor::R5(tensor) => Ok(tensor),
        tensor => Err(TynxError::Shape(format!(
            "operation requires rank 5, got rank {}",
            tensor.rank()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_padding_places_extra_cell_at_the_expected_end() {
        assert_eq!(
            resolve_axis(4, 3, 2, 1, (0, 0), &AutoPad::SameUpper, false),
            (0, 1)
        );
        assert_eq!(
            resolve_axis(4, 3, 2, 1, (0, 0), &AutoPad::SameLower, false),
            (1, 0)
        );
    }

    #[test]
    fn ceil_mode_extends_only_the_trailing_padding() {
        assert_eq!(
            resolve_axis(4, 3, 2, 1, (0, 0), &AutoPad::NotSet, true),
            (0, 1)
        );
    }
}
