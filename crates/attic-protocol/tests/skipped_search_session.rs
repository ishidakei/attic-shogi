//! Session tests for the two roots the engine answers without searching: a
//! root with no legal move (`bestmove resign`) and a root that wins by
//! declaration (`bestmove win`).
//!
//! Each reply is one `info depth 0 ... nodes 0 ...` line whose PV is the reply
//! itself, then `bestmove`. Under `go ponder` and `go infinite` the reply is
//! held until `stop` (or, for ponder, `ponderhit`) arrives, as it is for a
//! searched root; under a plain `go` it comes at once.

mod common;

use std::time::Duration;

use common::{StreamHarness, TempDir, bestmove_lines, write_synthetic_nn_bin};

/// White to move, mated by the gold on 5b.
const MATED: &str = "4k4/4G4/3S5/9/9/9/9/9/4K4 w - 1";
/// Black's king on 5b with enough material to declare a win under the
/// 27-point rule.
const DECLARATION: &str = "+R+R+B+B5/3GKG3/2SGGGS2/9/9/9/9/9/4k4 b R 1";

/// How long a held reply is watched for before `stop` / `ponderhit` is sent.
const HOLD_MS: u64 = 300;

/// Start a session on `sfen` with the synthetic network loaded, and send `go`.
fn start(tag: &str, sfen: &str, go: &str) -> (StreamHarness, TempDir) {
    let dir = TempDir::new(tag);
    write_synthetic_nn_bin(dir.path());
    let h = StreamHarness::start();
    h.send("usi");
    h.send("setoption name Threads value 1");
    h.send(&format!(
        "setoption name EvalDir value {}",
        dir.path().to_str().unwrap()
    ));
    h.send("isready");
    assert!(h.wait_until(30000, |o| o.contains("readyok")), "readyok");
    h.send(&format!("position sfen {sfen}"));
    h.send(go);
    (h, dir)
}

/// No `bestmove` and no `info depth` line appears while the reply is held.
fn assert_held(h: &StreamHarness, what: &str) {
    std::thread::sleep(Duration::from_millis(HOLD_MS));
    let out = h.output();
    assert!(
        !out.contains("bestmove") && !out.contains("info depth"),
        "the reply must be held until {what}:\n{out}"
    );
}

/// Send `release`, then check the reply is exactly the `info depth 0` line and
/// `bestmove <token>`.
fn assert_released_by(h: StreamHarness, release: &str, score: &str, token: &str) {
    h.send(release);
    assert!(
        h.wait_until(5000, |o| o.contains("bestmove")),
        "`{release}` must release the reply:\n{}",
        h.output()
    );
    let out = h.quit_join();
    assert_reply(&out, score, token);
}

fn assert_reply(out: &str, score: &str, token: &str) {
    let infos: Vec<&str> = out
        .lines()
        .filter(|l| l.starts_with("info depth"))
        .collect();
    assert_eq!(infos.len(), 1, "one info line:\n{out}");
    let prefix = format!("info depth 0 multipv 1 score {score} nodes 0 nps 0 hashfull ");
    assert!(
        infos[0].starts_with(&prefix) && infos[0].ends_with(&format!(" pv {token}")),
        "info line {:?} must read `{prefix}... pv {token}`",
        infos[0]
    );
    assert_eq!(bestmove_lines(out), vec![token]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_legal_move_under_go_infinite_waits_for_stop() {
    let (h, _dir) = start("skip-inf", MATED, "go infinite");
    assert_held(&h, "stop");
    assert_released_by(h, "stop", "mate -1", "resign");
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_legal_move_under_go_ponder_waits_for_ponderhit() {
    let (h, _dir) = start(
        "skip-ponderhit",
        MATED,
        "go ponder btime 0 wtime 0 byoyomi 1000",
    );
    assert_held(&h, "ponderhit");
    assert_released_by(h, "ponderhit", "mate -1", "resign");
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_legal_move_under_go_ponder_waits_for_stop() {
    let (h, _dir) = start(
        "skip-ponderstop",
        MATED,
        "go ponder btime 0 wtime 0 byoyomi 1000",
    );
    assert_held(&h, "stop");
    assert_released_by(h, "stop", "mate -1", "resign");
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_legal_move_under_plain_go_replies_at_once() {
    let (h, _dir) = start("skip-plain", MATED, "go btime 0 wtime 0 byoyomi 1000");
    // Nothing but the `go` was sent, so the reply cannot be waiting on a
    // command.
    assert!(
        h.wait_until(5000, |o| o.contains("bestmove")),
        "a plain go must reply at once:\n{}",
        h.output()
    );
    let out = h.quit_join();
    assert_reply(&out, "mate -1", "resign");
}

#[test]
#[cfg_attr(miri, ignore)]
fn declaration_win_under_go_infinite_waits_for_stop() {
    let (h, _dir) = start("skip-declare", DECLARATION, "go infinite");
    assert_held(&h, "stop");
    assert_released_by(h, "stop", "mate 1", "win");
}

#[test]
#[cfg_attr(miri, ignore)]
fn declaration_win_under_plain_go_replies_at_once() {
    let (h, _dir) = start(
        "skip-declare-plain",
        DECLARATION,
        "go btime 0 wtime 0 byoyomi 1000",
    );
    assert!(
        h.wait_until(5000, |o| o.contains("bestmove")),
        "a plain go must reply at once:\n{}",
        h.output()
    );
    let out = h.quit_join();
    assert_reply(&out, "mate 1", "win");
}
