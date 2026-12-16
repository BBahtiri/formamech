# Paderborn rubber-metal bushing data: attribution and licence

`paderborn_bushings_characteristics.json` is derived from:

> Schütte, J. and Wohlleben, M. (2025). *Experimental Dataset: Force and Displacement
> Measurements of Four Rubber-Metal Bushing Types from a Passenger Car under Harmonic
> Displacement Excitation* (v1.0). Paderborn University, Chair of Dynamics and Mechatronics.
> Zenodo. https://doi.org/10.5281/zenodo.14851317

The dataset is licensed under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The derived table here is shared
under the same licence. The authors do not endorse FormaMech or this use of their data.

**Changes made.** FormaMech downloaded the four bushing archives as published (checked against
the MD5 sums in the Zenodo record), and reduced every dynamic run to its first-harmonic dynamic
stiffness and loss angle, plus phase-averaged hysteresis loops at 2 and 50 Hz and from the
quasi-static runs. The displacement gain was matched to the nominal amplitude of the 2 Hz run
of each amplitude folder; the published scripts' trigger-phase fit gives about 1 to 2 % less.
The raw signals are not included. `scripts/fetch_paderborn_bushings.py` re-creates this table
from the archives and records their SHA-256.
