//! Parity on positions where a null-move search returns an unproven winning
//! score.
//!
//! At a cut node the side to move passes, and the reduced search that follows
//! can prove that the opponent is mated whatever it plays. The node does not
//! return that score, because a mate found below a pass is unproven. When the
//! null value only just fails low (`beta - 57 <= nullValue < beta`), the rest
//! of the node searches one ply shallower; a winning null value is not a fail
//! low, so the node keeps its full depth.
//!
//! The other `depth*_parity` suites never reach that state: it needs a cut node
//! deep enough for the pass to be followed by a real search, with a mate the
//! opponent cannot stop even with a free move, and a window that is not
//! already a mate score. Both positions here come from engine self-play, deep
//! in a decisive game. Reducing after a winning null value moves the depth-16
//! search to 558,223 nodes instead of 540,790, with another score. The depth-15
//! search reaches a winning null value only at a node where the shallower
//! search changes no count.
//!
//! The fixtures were captured from the **tournament** reference build
//! (`cargo xtask build-reference`) with Threads=1, no book, `usinewgame` before
//! the position, and an explicit `USI_Hash 64`, recorded as `hash_mb`.
//!
//! The searches reach repetitions on which the two repetition configurations
//! disagree, so the suite exists only in the `quick-draw` configuration, the
//! one that build compiles.
//!
//! Like the other real-network tests, the suite is skipped with a notice when
//! `nn.bin` is absent, so the default `cargo test` run stays green everywhere.

#![cfg(feature = "quick-draw")]

use std::path::PathBuf;

use attic_search::{QSearch, RootKind};
use attic_state::{Move, Position, format_usi_move, parse_sfen, parse_usi_move};
use attic_storage::TranspositionTable;
use serde::Deserialize;

/// `VALUE_MATE`.
const VALUE_MATE: i32 = 32000;
/// The `is_decisive` threshold.
const VALUE_TB_WIN_IN_MAX_PLY: i32 = VALUE_MATE - 246;
/// `Eval::PawnValue`.
const PAWN_VALUE: i32 = 90;

const FIXTURES: &[&str] = &["game-ply74-depth15.json", "game-ply75-depth16.json"];

#[derive(Debug, Deserialize)]
struct FixtureJson {
    sfen: String,
    #[serde(default)]
    moves: Vec<String>,
    depth: i32,
    /// `USI_Hash` in MiB the fixture was captured with; the table size changes
    /// node counts.
    hash_mb: usize,
    bestmove: String,
    score: ScoreJson,
    nodes: u64,
    /// The principal variation (desirable but not gated).
    #[serde(default)]
    pv: Vec<String>,
}

/// Fixture score: exactly one of `cp` or `mate` is present.
#[derive(Debug, Deserialize, PartialEq)]
struct ScoreJson {
    #[serde(default)]
    cp: Option<i32>,
    #[serde(default)]
    mate: Option<i32>,
}

fn nn_bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../eval/nn.bin")
}

fn load_fixture(name: &str) -> FixtureJson {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/search-null-win")
        .join(name);
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read fixture {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse fixture {name}: {e}"))
}

/// Parse the SFEN and apply the `moves` prefix.
fn setup(fixture: &FixtureJson) -> Position {
    let mut pos = parse_sfen(&fixture.sfen).expect("valid fixture SFEN");
    for usi in &fixture.moves {
        let m = parse_usi_move(usi, &pos).unwrap_or_else(|e| panic!("bad move {usi}: {e:?}"));
        pos.do_move(m);
    }
    pos
}

fn bestmove_usi(best_move: Move, kind: RootKind) -> String {
    match kind {
        RootKind::Resign => "resign".to_string(),
        RootKind::DeclarationWin => "win".to_string(),
        RootKind::Normal => format_usi_move(best_move),
    }
}

/// Format a search value as the reference USI layer does: a mate distance for a
/// decisive score, else centipawns.
fn format_score(v: i32) -> ScoreJson {
    if v.abs() >= VALUE_TB_WIN_IN_MAX_PLY {
        let distance = VALUE_MATE - v.abs();
        ScoreJson {
            cp: None,
            mate: Some(if v > 0 { distance } else { -distance }),
        }
    } else {
        ScoreJson {
            cp: Some(100 * v / PAWN_VALUE),
            mate: None,
        }
    }
}

fn assert_fixture(name: &str, net: &attic_eval::NnueNetwork) {
    let json = load_fixture(name);

    // A fresh table per fixture at the captured size: the fixture's fresh
    // process plus `usinewgame`.
    let mut tt = TranspositionTable::new();
    tt.resize(json.hash_mb);

    let pos = setup(&json);
    let outcome = {
        let mut search = QSearch::new(net, &tt);
        search.run_root(&pos, json.depth)
    };

    let got_best = bestmove_usi(outcome.best_move, outcome.kind);
    assert_eq!(
        got_best, json.bestmove,
        "{name}: bestmove mismatch (got {got_best}, want {})",
        json.bestmove
    );
    let got_score = format_score(outcome.score);
    assert_eq!(
        got_score, json.score,
        "{name}: score mismatch (raw value {})",
        outcome.score
    );
    assert_eq!(
        outcome.nodes, json.nodes,
        "{name}: node count mismatch (got {}, want {})",
        outcome.nodes, json.nodes
    );

    let got_pv: Vec<String> = outcome.pv.iter().map(|&m| format_usi_move(m)).collect();
    if got_pv != json.pv {
        eprintln!(
            "{name}: pv differs (got {got_pv:?}, want {:?}) — not gated",
            json.pv
        );
    }
}

/// Both fixtures pin `bestmove` / `score` / `nodes` hard, each an inseparable
/// triple. Skipped with a notice when `nn.bin` is absent.
#[test]
#[cfg_attr(miri, ignore)]
fn search_after_a_winning_null_score_matches_reference_fixtures() {
    let path = nn_bin_path();
    if !path.exists() {
        eprintln!(
            "skipping search_after_a_winning_null_score_matches_reference_fixtures: {} is not present (obtained out-of-band)",
            path.display()
        );
        return;
    }

    let net = attic_eval::load_network(&path).expect("real nn.bin should load and validate");

    for name in FIXTURES {
        assert_fixture(name, &net);
    }
}
