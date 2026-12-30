# Section VI-A: proposed manuscript revision

Review candidate only; no original manuscript or V2 Overleaf files modified. Replace only VI-A upon user approval. The two vector figures use actual audited numerical results and the archived held replay. The proposed table and text make the uncertainty, static census, and held-replay evidence self-contained. This is editing material, not supplementary publication content.

- Section_VIA_Revised.tex: complete LaTeX section replacement, with two figures and one table. Adjust existing cross-reference labels and figure paths to the V2 project at integration.
- Fig_VIA_Estimation.pdf: 7.10 x 2.62 in vector figure; Fig_VIA_Remap.pdf: 3.45 x 2.78 in vector figure. PNGs are review previews.
- Figure scripts reproduce both plots using their included archived and audited CSV inputs; from extraction root run python via_revision/make_via_estimation.py and python via_revision/make_via_remap.py (numpy, pandas, matplotlib).
- Original held replays and new deterministic audit are not a new controller or hardware experiment. The source commit is majid-moradikia/Wireless_Research@03428ec9750bfe805c88d6cbbe6786ff06918fc7. The prior deterministic audit contains the full numerical validation.
- IEEE review checks: separate recalibrated/reselected model census from original frozen map replay; phase starts overlap; original replay is conditional-risk averaging; near-threshold example deliberately selected; confidence bounds model-conditional; illustrative parameter box not fit to traffic observations. No new full manuscript compilation attempted in Overleaf before approval. Local TeX installation lacked the pdflatex format; vector figures independently inspected directly.

