//! What Tynx knows about the kernels of Burn, for work that does not measure them.
//!
//! Burn has several kernels for most operations and lets CubeCL measure which one is the fastest.
//! On untuned streams, the tuner can use these ratings to choose among candidates.
//! Builds without Burn autotuning, such as the npm package, select the default matrix strategy
//! directly.

use std::{any::Any, sync::Once};

use cubecl_runtime::tune::set_guess_hint;
use cubek_matmul::tune_key::MatmulAutotuneKey;

/// The multiplications of a matrix product from which on `gemm` is a bad choice.
const LARGE_PRODUCT: usize = 1 << 30;

/// Let untuned work use the ratings. Later calls do nothing.
pub(crate) fn register_guesses() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| set_guess_hint(rate));
}

/// Rate a kernel for the matrix product that `key` describes, or `None` for anything else.
///
/// `gemm` is the best or close to it for all but large products, and it compiles fast. On a desktop
/// GPU it takes a quarter of the time of the next best for a vector of 4096 times a square matrix.
/// For two matrices of 2048 x 2048, the others, which work in tiles, are six to ten times as fast.
/// But they take the driver several times as long to compile, and that is a pause in the first run.
fn rate(key: &dyn Any, kernel: &str) -> Option<i32> {
    let size = &key.downcast_ref::<MatmulAutotuneKey>()?.definition;
    let multiplications = size.m.saturating_mul(size.n).saturating_mul(size.k);
    match kernel {
        "gemm_None" if multiplications < LARGE_PRODUCT => Some(2),
        // Also for devices without the subgroups that `gemm` needs
        "matmul_simple_unit_min_tile_size" | "matmul_simple_vecmat" => Some(1),
        _ => None,
    }
}

// CubeCL's types come with this feature.
#[cfg(all(test, feature = "external-wgpu"))]
mod tests {
    use burn_std::{Shape, Strides};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_matmul::multi_level::{
        Strategy,
        routines::{TileSizeSelection, batch::simple_unit::SimpleUnitSelectionArgs},
    };
    use cubek_matmul::routine::BlueprintStrategy;

    use super::*;

    fn best(m: usize, k: usize, n: usize) -> String {
        let float = ElemType::Float(FloatKind::F32);
        let key = MatmulAutotuneKey::from_parts(
            &Shape::from([m, k]),
            &Shape::from([k, n]),
            &Strides::from([k, 1]),
            &Strides::from([n, 1]),
            Default::default(),
            Default::default(),
            float,
            float,
            float,
            None,
            None,
        );
        // Burn names its tunables after these.
        let tiles = |tile_size| {
            Strategy::SimpleUnit(BlueprintStrategy::Inferred(SimpleUnitSelectionArgs {
                tile_size,
            }))
        };
        [
            Strategy::Naive,
            tiles(TileSizeSelection::MinTileSize),
            tiles(TileSizeSelection::MaxTileSize),
            Strategy::Gemm(BlueprintStrategy::Inferred(Default::default())),
        ]
        .map(|kernel| kernel.to_string())
        .into_iter()
        .max_by_key(|kernel| rate(&key, kernel))
        .unwrap()
    }

    #[test]
    fn the_size_of_the_product_decides() {
        for (m, k, n) in [
            (1, 4096, 4096),
            (4096, 4096, 1),
            (3136, 96, 24),
            (512, 512, 512),
        ] {
            assert_eq!(best(m, k, n), "gemm_None", "{m} x {k} x {n}");
        }
        for (m, k, n) in [(1024, 1024, 1024), (2048, 2048, 2048)] {
            assert_eq!(
                best(m, k, n),
                "matmul_simple_unit_min_tile_size",
                "{m} x {k} x {n}"
            );
        }
    }

    #[test]
    fn other_keys_have_no_rating() {
        assert_eq!(rate(&"gemm_None", "gemm_None"), None);
    }
}
