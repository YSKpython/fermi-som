# fermi-som

Code accompanying the manuscript
**"Beyond *N*: A Synchronized Observability Model for the Fermi Paradox"**
(Y. S. Kılınç, 2026).

The Synchronized Observability Model (SOM) reformulates the *communication*
form of the Fermi paradox as a forward Poisson likelihood
`P(D=0) = exp(-lambda)` with `lambda = N_ever * kappa`, where `kappa` is the
per-civilization detection probability decomposed into five filters
(synchronization, spatial proximity, signal-class match, survey coverage,
recognition). A reporting transform, the Fermi Tension Index
`F = -log10 P(D=0)`, makes the tension boundary survey-comparable.

## Scripts

| File | Produces | Purpose |
|---|---|---|
| `fermi.py` | `fig1.png` | Minimal model + P(no detection) heatmap |
| `fermi_sensitivity.py` | `fig2.png` | Robustness: d_max and p_survey sensitivity |
| `fermi_v2_mc.py` | (console) | Retarded-time consistency check + slab/thin-disk audit |
| `fermi_empirical_F.py` | (console) | Wright "Cosmic Haystack" structure + F table |
| `fermi_forward_sim.py` | (console) | Full forward Monte Carlo (validates the +10.3% spatial error) |

## Reproducing the figures

```bash
pip install numpy matplotlib
python fermi.py              # -> fig1.png
python fermi_sensitivity.py  # -> fig2.png
```

`fig1.png` and `fig2.png` are the figures used in the manuscript.

## Survey-calibrated p_survey

The survey-coverage factor is built as a four-factor product
`f_sky * f_nu * f_t * f_pol` (sensitivity excluded; see the dimensional
allocation table in the paper). A Breakthrough-Listen log calibration can be
substituted by editing a single input block in `fermi_empirical_F.py`.

## License

MIT — see `LICENSE`.
