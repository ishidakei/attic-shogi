//! Evaluation-layer NNUE support: loading and validating the `nn.bin` network
//! file, feature extraction, the accumulator, the forward pass and the SIMD
//! kernels.
//!
//! One network architecture is compiled in, selected by an `sfnn-*` cargo
//! feature; the private `arch` module holds everything that defines it.
//!
//! It may import State and Storage, never Protocol or Search.

mod aligned;
mod arch;
mod features;
mod finny;
mod loader;
mod network;
mod simd;
mod transformer;
mod types;

pub use aligned::Align64Alloc;
pub use arch::{
    FC_0_INPUT_DIMS, FC_0_OUTPUT_DIMS, FC_0_PADDED_INPUT_DIMS, FC_1_INPUT_DIMS, FC_1_OUTPUT_DIMS,
    FC_1_PADDED_INPUT_DIMS, FC_2_INPUT_DIMS, FC_2_OUTPUT_DIMS, FC_2_PADDED_INPUT_DIMS, HIDDEN_SIZE,
    HIDDEN1_DIMS, HIDDEN2_DIMS, LAYER_STACKS, MAX_ACTIVE_FEATURES, NUM_FEATURES, layer_stack_index,
};
pub use features::{
    FEATURE_DIMENSION, FeatureIndex, MoveDelta, PerspectiveDelta, active_features,
    active_features_both, requires_full_refresh,
};
pub use finny::FinnyCache;
pub use loader::{load_network, load_network_with_warnings};
pub use network::{FV_SCALE_DEFAULT, evaluate, evaluate_with, fv_scale, set_fv_scale};
pub use simd::{Backend, active_backend};
pub use transformer::{Accumulator, FT_OUTPUT_DIMS};
pub use types::{NetDims, NetHeader, NetworkStack, NnueError, NnueNetwork, NnueNetworkBuilder};
