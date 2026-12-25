# Counting static modes of near-extremal rotating black holes and black strings

**Arhan Canli** (Quantavane). Preprint, 26 December 2026, version 1.0: `paper/main.tex`, `paper/main.pdf`. Not peer reviewed.

## The question
A black string is a black hole times a line. At certain wave numbers k along the line it has a deformation that does not depend on time. There an instability of Gregory-Laflamme type can begin. Such a k is an onset; -k² is a negative eigenvalue of the Lichnerowicz operator of the hole. How many onsets are there when the hole rotates almost as fast as it can?

## What was known
- **Many negative modes near extremality, in numbers.** **O. J. C. Dias, R. Monteiro, J. E. Santos** ([arXiv:1106.4554](https://arxiv.org/abs/1106.4554)) counted one to six negative modes towards extremality for D = 7 holes with two equal spins. They expected infinitely many onset lines and named three possibilities for the way these approach extremality. The growth is their observation.
- **One onset for D = 5.** **O. J. C. Dias, T. Ishii, K. Murata, J. E. Santos, B. Way** ([arXiv:2211.02672](https://arxiv.org/abs/2211.02672)) computed the onset for the string over the D = 5 hole with equal spins up to 0.999996 of the extremal angular velocity, and the onsets of superradiant modes with two empirical formulas for the end points.
- **Other strings.** **B. Kleihaus, J. Kunz, E. Radu** ([arXiv:hep-th/0702053](https://arxiv.org/abs/hep-th/0702053)); **O. J. C. Dias, P. Figueras, R. Monteiro, H. S. Reall, J. E. Santos** ([arXiv:1001.4527](https://arxiv.org/abs/1001.4527)); for one spin **Dias, Figueras, Monteiro, Santos, R. Emparan** ([arXiv:0907.2248](https://arxiv.org/abs/0907.2248)).
- **The mechanism.** **M. Durkee, H. S. Reall** ([arXiv:1012.4805](https://arxiv.org/abs/1012.4805)) and **S. Hollands, A. Ishibashi** ([arXiv:1408.0801](https://arxiv.org/abs/1408.0801)): a field that is too strongly attracted in the throat makes an extremal hole unstable. **X. Bai** ([posted on 23 December 2026](https://github.com/OpenRSI-Foundation/physics-commons/issues/5518), not peer reviewed) extended the proof. **N. Iqbal, H. Liu, M. Mezei** ([arXiv:1108.0425](https://arxiv.org/abs/1108.0425)): the geometric sequence of onsets for scalar fields.

## The result
For Myers-Perry holes in dimension D = 2N+3 with all spins equal, without cosmological constant:
1. **Deformations with all symmetries of the hole.** The number of onsets, counted with multiplicity (at most 3), is at least c ln(1/(r₊T)) − C, with an explicit c > 0 (c > 0.41 for D = 5) and a constant C that is not computed. So it tends to infinity when the temperature T goes to zero. For D = 5 there are onsets for which k r₊ tends to √15. For each fixed k in an explicit interval there are infinitely many temperatures at which k is an onset.
2. **Modes of the D = 5 string with maximal charge 2m**, at the angular velocity Ω of the horizon: no onset if Ω r₊ ≤ (2m−1)/√(8m²−4m+1), infinitely many above this value. For T → 0 the largest one tends to √(2m²+4m−1)/r₊. These are formulas (4.13) and (4.15) of arXiv:2211.02672, found there from numerical solutions.
3. **One temperature, with computer assistance** (ball arithmetic). For D = 5 at 0.9995 of the extremal angular velocity there are at least three onsets of kind 1.
4. **A general theorem**: a lower bound for the number of onsets in linear Hamiltonian systems with a long throat.

A version of 1 holds for the static modes of the hole with a negative cosmological constant, and with a small positive one.

**In numbers only** (two programs, no error bounds), D = 5, kind 1:

| 1 − Ω/Ω_ext | 5·10⁻³ | 9·10⁻⁴ | 6·10⁻⁴ | 5·10⁻⁵ | 4·10⁻⁶ | 5·10⁻⁹ | 5·10⁻¹¹ |
|---|---|---|---|---|---|---|---|
| number of onsets | 1 | 1 | 3 | 3 | 5 | 7 | 9 |

## What is not shown
- Holes with unequal spins, even dimension, Kerr-(anti-)de Sitter, charged holes.
- Exact numbers or upper bounds for kind 1, and that there is only one onset away from extremality.
- On which side of the further onsets the string is unstable, and any instability of the hole itself.
- The limit k → 0, and with it the question of arXiv:1106.4554 about the lines where the hole itself becomes unstable.
- The search for earlier work has gaps; they are listed in the paper. There is no statement of priority.

## Programs
Python 3; NumPy for the counting programs, python-flint for `equations.py` and `certified_onsets.py`.

    cd programs
    ./run_and_check.sh python3 equations.py          # used in the proofs of 1: the equations, exactly modulo a prime
    ./run_and_check.sh python3 charged_modes.py      # used in the proof of 2: the equation of the charged modes, exactly modulo a prime
    ./run_and_check.sh python3 certified_onsets.py   # used in the proof of 3: signs in ball arithmetic
    ./run_and_check.sh python3 count_neutral.py      # numbers of onsets of kind 1, floating point
    ./run_and_check.sh python3 count_second.py       # the same for D = 5, second program
    ./run_and_check.sh python3 count_charged.py      # numbers of onsets of kind 2, floating point

Each program contains controls with a deliberate mistake, which have to be rejected.

## How it was made
AI tools were used for assistance in all parts of this work: finding and writing the proofs, the programs, the literature search, the internal checks and the text. The author takes responsibility for the content. Nobody outside the project has checked it.

## License
Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
