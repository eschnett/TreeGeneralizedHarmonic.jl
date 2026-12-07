# What every test file of the suite uses without saying so: `Test` and the two
# packages under test. A test file states its other `using`s itself, so that it
# runs on its own after the helper files (TreeAMR's TESTING.md, "Assigning a test
# to a tier"); until 2026-12-06 `runtests.jl` loaded these, and several files
# leaned on `using`s of the files before them.

using Test
using TreeAMR
using TreeGeneralizedHarmonic
