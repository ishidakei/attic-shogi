# search-null-win fixtures

Reference ground truth for searches that reach a null-move search returning an
unproven winning score. Consumed by
`crates/attic-search/tests/null_win_parity.rs`, which is compiled only in the
`quick-draw` configuration (the workspace default): both searches reach
repetitions on which the two repetition configurations disagree.

## Why this directory exists separately

At a cut node the search first tries passing the move. When the reduced search
after the pass still reaches beta, the node returns that value — unless it is a
winning score, which a search below a pass has not proven. When the value only
just falls short of beta (`beta - 57 <= value < beta`), the rest of the node is
searched one ply shallower. A winning value does not fall short of beta, so the
node keeps its full depth.

The fixtures under `tests/fixtures/search*` never reach that state, and neither
do the default `bench` positions up to depth 18. It needs a cut node deep
enough for the pass to be followed by a real search, a mate the opponent cannot
stop even with the extra move, and a search window that is not already a mate
score. The two positions here come from engine self-play, late in a decisive
game, and are given as the starting position plus the moves played.

| Fixture | Depth | Reference result | With the one-ply reduction after a winning value |
|---------|-------|------------------|--------------------------------------------------|
| `game-ply74-depth15.json` | 15 | S*6b / cp -4666 / 399,186 nodes | 399,186 nodes |
| `game-ply75-depth16.json` | 16 | 7c8b / cp 6147 / 540,790 nodes | 7c8b / cp 5954 / 558,223 nodes |

The ply-74 search reaches a winning null value once, at a node where searching
the rest one ply shallower changes no count, so only the ply-75 fixture tells
the two behaviours apart. The ply-74 fixture is kept as a search through the
same state.

## Schema

The `tests/fixtures/search/README.md` schema, plus `hash_mb`, the `USI_Hash`
(MiB) the capture ran with. The transposition table size changes node counts,
so the test sizes its table to this value.

## Fixed capture parameters

| Parameter | Value |
|-----------|-------|
| build | `tournament` (`cargo xtask build-reference`) |
| `Threads` | 1 |
| `BookFile` | `no_book` |
| `usinewgame` | sent before `position` |
| `USI_Hash` | 64 (MiB), explicit |

## Regenerating

```sh
# 1. Build the reference binary (tournament target, default).
cargo xtask build-reference

# 2. Place a YaneuraOu-compatible eval network at
#    eval/nn.bin (obtained out-of-band, never
#    committed).

# 3. Recapture each fixture from the moves it records.
STARTPOS="lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
F=tests/fixtures/search-null-win/game-ply74-depth15.json
cargo xtask capture-search --sfen "$STARTPOS" --depth 15 --hash 64 \
  --moves "$(jq -r '.moves | join(" ")' "$F")" --fixture "$F"
F=tests/fixtures/search-null-win/game-ply75-depth16.json
cargo xtask capture-search --sfen "$STARTPOS" --depth 16 --hash 64 \
  --moves "$(jq -r '.moves | join(" ")' "$F")" --fixture "$F"
```
