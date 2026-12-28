//! Long sums on a graphics card without subgroups, and in a browser.
//!
//! Burn has several kernels for a sum, but there it takes the one that adds up all values of a
//! result on one thread of the card. That is slow for few results of many values, and it loses
//! digits: a 32-bit float stays at 16,777,216 when ones are added to it. So a long sum is done in
//! steps here, each of them over a part of the values. Many threads share the first step, and no
//! value goes through many additions.

use burn::tensor::{DType, Tensor};

/// The most values that one step adds up, unless an axis of more is not worth a split.
const LONGEST_STEP: usize = 1024;

/// Sum over `axes` and keep them with a length of one, in as many steps as it takes.
pub(crate) fn sum_in_steps<const D: usize>(mut tensor: Tensor<D>, axes: &[usize]) -> Tensor<D> {
    let dims = tensor.dims();
    let mut axes = axes.to_vec();
    axes.sort_unstable_by_key(|&axis| dims[axis]);
    axes.dedup();

    // The longest axes first, because they leave the least behind.
    while let Some(axis) = axes.pop() {
        if dims[axis] > LONGEST_STEP {
            tensor = sum_long_axis(tensor, axis);
            continue;
        }
        let mut step = vec![axis];
        let mut count = dims[axis];
        while let Some(&next) = axes.last()
            && count * dims[next] <= LONGEST_STEP
        {
            count *= dims[next];
            step.push(next);
            axes.pop();
        }
        tensor = tensor.sum_dims(&step);
    }
    tensor
}

/// Sum over one axis in rows of about the square root of its length.
fn sum_long_axis<const D: usize>(tensor: Tensor<D>, axis: usize) -> Tensor<D> {
    let dims = tensor.dims();
    let length = dims[axis];
    let row = length.isqrt().next_power_of_two();
    let rows = length / row;
    let before = dims[..axis].iter().product::<usize>();
    let after = dims[axis + 1..].iter().product::<usize>();
    let flat = tensor.reshape([before, length, after]);
    let head = flat.clone().narrow(1, 0, rows * row);
    let mut sum: Tensor<2> = if after == 1 {
        // An axis of one at the end would keep the kernel from adding several values at a time.
        let steps = head.reshape([before, rows, row]).sum_dim(2);
        steps.reshape([before, rows]).sum_dim(1)
    } else {
        let steps = head.reshape([before, rows, row, after]).sum_dim(2);
        let sum = steps.reshape([before, rows, after]).sum_dim(1);
        sum.reshape([before, after])
    };
    if !length.is_multiple_of(row) {
        let rest = flat.narrow(1, rows * row, length % row).sum_dim(1);
        sum = sum + rest.reshape([before, after]);
    }
    let mut output = dims;
    output[axis] = 1;
    sum.reshape(output)
}

/// Whether a sum over `axes` is worth more than one step.
pub(crate) fn is_long(dims: &[usize], axes: &[usize]) -> bool {
    count(dims, axes) > LONGEST_STEP
}

/// The number of values that go into each result.
fn count(dims: &[usize], axes: &[usize]) -> usize {
    let reduced = (0..dims.len()).filter(|axis| axes.contains(axis));
    reduced.map(|axis| dims[axis]).product()
}

/// The mean over `axes`, by [`sum_in_steps`].
pub(crate) fn mean_in_steps<const D: usize>(tensor: Tensor<D>, axes: &[usize]) -> Tensor<D> {
    let count = count(&tensor.dims(), axes);
    // A finite mean may have a sum or a divisor outside the range of half precision.
    let dtype = tensor.dtype();
    if matches!(dtype, DType::F16 | DType::BF16) {
        return sum_in_steps(tensor.cast(DType::F32), axes)
            .div_scalar(count as f64)
            .cast(dtype);
    }
    sum_in_steps(tensor, axes).div_scalar(count as f64)
}

#[cfg(test)]
mod tests {
    use burn::tensor::{DType, Device, Tensor, TensorData};

    use super::{is_long, mean_in_steps, sum_in_steps};

    fn numbers<const D: usize>(dims: [usize; D]) -> Tensor<D> {
        // Whole numbers with sums below 2^24, so that every order of additions has the same result
        let values = (0..dims.iter().product::<usize>()).map(|index| (index % 7) as f32);
        Tensor::from_data(TensorData::new(values.collect(), dims), &Device::flex())
    }

    fn check<const D: usize>(dims: [usize; D], axes: &[usize]) {
        let tensor = numbers(dims);
        let expected = tensor.clone().sum_dims(axes);
        let actual = sum_in_steps(tensor.clone(), axes);
        assert_eq!(actual.dims(), expected.dims(), "{dims:?} over {axes:?}");
        assert_eq!(
            actual.into_data(),
            expected.into_data(),
            "{dims:?} over {axes:?}"
        );

        let expected = tensor.clone().mean_dims(axes).into_data();
        let actual = mean_in_steps(tensor, axes).into_data();
        actual.assert_approx_eq::<f32>(&expected, Default::default());
    }

    #[test]
    fn steps_have_the_result_of_one_sum() {
        check([5000], &[0]);
        check([4096], &[0]);
        check([3, 5000, 2], &[1]);
        check([1025, 3], &[0]);
        check([2, 4, 64, 65], &[2, 3]);
        check([2, 4, 64, 65], &[3, 0, 2]);
        check([20, 3, 20, 20], &[0, 2, 3]);
        check([2, 1500, 1100], &[1, 2]);
        check([3, 4], &[0, 1]);
        check([3, 4], &[]);
    }

    #[test]
    fn half_mean_keeps_the_sum_and_divisor_in_single_precision() {
        for (length, value) in [(4096, 32.0_f32), (131072, 0.25)] {
            let input = Tensor::<1>::from_data(
                TensorData::new(vec![value; length], [length]),
                &Device::flex(),
            )
            .cast(DType::F16);
            let mean = mean_in_steps(input, &[0]);
            assert_eq!(mean.dtype(), DType::F16);
            assert_eq!(mean.into_data().iter::<f32>().next(), Some(value));
        }
    }

    #[test]
    fn only_long_sums_take_steps() {
        assert!(is_long(&[2, 1025], &[1]) && is_long(&[2, 64, 64], &[2, 1]));
        assert!(!is_long(&[2, 1024], &[1]) && !is_long(&[5000, 4], &[1]) && !is_long(&[5000], &[]));
    }
}
