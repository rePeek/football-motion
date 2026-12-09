# Run from the project root; Python commands always use the Nix environment.
# Usage: nix develop --command just <recipe>

set positional-arguments

# List available commands.
default:
    @just --list

# Install Python dependencies from the lockfile.
sync:
    nix develop --command uv sync --locked

# Train with llc.yaml defaults; accepts overrides, e.g. just train --iterations 50.
train *args:
    nix develop --command uv run --locked python tools/train_ase.py "$@"

# Fresh training for approximately 100 hours (224000 iterations, not a wall-clock limit).
train-100h:
    nix develop --command uv run --locked python tools/train_ase.py --iterations 224000

# Package training inputs without starting training.
prepare *args:
    nix develop --command uv run --locked python tools/train_ase.py --prepare-only "$@"

# Run all project unit tests (does not start training).
test:
    nix develop --command uv run --locked python -m unittest discover -s tests -p 'test_*.py'

# Run only training configuration and sampling tests.
test-training:
    nix develop --command uv run --locked python -m unittest discover -s tests -p test_training.py
