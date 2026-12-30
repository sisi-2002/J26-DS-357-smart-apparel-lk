"""Reproducibility run: execute the LOCKED Novelty-2 main script once more, byte-for-byte, with only the output folder changed
(artifacts/novelty2 -> artifacts/novelty2_repro_env2), in the current Python environment.  The locked script and its lock check are untouched."""
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent
locked = RUNS / 'novelty2_style_novelty.py'
text = locked.read_text(encoding='utf-8')
needle = "('novelty2_smoke' if SMOKE else 'novelty2')"
assert text.count(needle) == 1, 'unexpected structure of the locked script'
text = text.replace(needle, "('novelty2_smoke' if SMOKE else 'novelty2_repro_env2')")
sys.argv = [str(locked)]
exec(compile(text, str(locked), 'exec'), {'__file__': str(locked), '__name__': '__main__'})
