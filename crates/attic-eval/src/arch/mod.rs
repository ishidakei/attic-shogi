//! The network architecture, fixed at build time by a cargo feature.
//!
//! Each architecture is one module, named after the reference engine's
//! edition, that defines the same set of items; the selected one is re-exported
//! here together with the widths that follow from it. The build script rejects
//! a build that selects no architecture or more than one, so exactly one
//! re-export below is ever active.
//!
//! An architecture module defines:
//!
//! - `NUM_FEATURES`, `MAX_ACTIVE_FEATURES`: the feature set's dimensions and
//!   the number of features active at once;
//! - `HIDDEN_SIZE`: the feature-transformer width per perspective;
//! - `HIDDEN1_DIMS`, `HIDDEN2_DIMS`: the outputs of L1 and L2 that go through
//!   the activations;
//! - `FC_0_HAS_SHORTCUT`: whether L1 has one more output, added directly to the
//!   network output;
//! - `LAYER_STACKS`, `layer_stack_index`: the number of layer stacks and the
//!   choice among them for a position;
//! - `ARCH_STRING`, `NNUE_HASH_VALUE`, `FT_HASH`, `NET_HASH`: the architecture
//!   string and the file, feature-transformer and layer-stack hashes of its
//!   network files.

#[cfg(feature = "sfnn-halfkahm2-1536-15-32-k3k3")]
mod sfnn_halfkahm2_1536_15_32_k3k3;
#[cfg(feature = "sfnn-halfkahm2-1536-15-32-k3k3")]
pub use sfnn_halfkahm2_1536_15_32_k3k3::{
    ARCH_STRING, FC_0_HAS_SHORTCUT, FT_HASH, HIDDEN_SIZE, HIDDEN1_DIMS, HIDDEN2_DIMS, LAYER_STACKS,
    MAX_ACTIVE_FEATURES, NET_HASH, NNUE_HASH_VALUE, NUM_FEATURES, layer_stack_index,
};

/// The file format pads each dense layer's weight rows to a multiple of this
/// many inputs.
const INPUT_PADDING: usize = 32;

pub const FC_0_OUTPUT_DIMS: usize = HIDDEN1_DIMS + FC_0_HAS_SHORTCUT as usize;
pub const FC_0_INPUT_DIMS: usize = HIDDEN_SIZE;
pub const FC_0_PADDED_INPUT_DIMS: usize = FC_0_INPUT_DIMS.next_multiple_of(INPUT_PADDING);

pub const FC_1_OUTPUT_DIMS: usize = HIDDEN2_DIMS;
pub const FC_1_INPUT_DIMS: usize = HIDDEN1_DIMS * 2;
pub const FC_1_PADDED_INPUT_DIMS: usize = FC_1_INPUT_DIMS.next_multiple_of(INPUT_PADDING);

pub const FC_2_OUTPUT_DIMS: usize = 1;
pub const FC_2_INPUT_DIMS: usize = HIDDEN2_DIMS;
pub const FC_2_PADDED_INPUT_DIMS: usize = FC_2_INPUT_DIMS.next_multiple_of(INPUT_PADDING);

/// The term L1 adds directly to the network output: its last output, raw and
/// possibly negative, or 0 in an architecture without the shortcut.
#[inline(always)]
pub fn shortcut_output(fc_0_out: &[i32; FC_0_OUTPUT_DIMS]) -> i32 {
    if FC_0_HAS_SHORTCUT {
        fc_0_out[FC_0_OUTPUT_DIMS - 1]
    } else {
        0
    }
}
