# Model card: LeadMind T-learner

## Intended use
Educational demonstration of treatment-effect ranking for a simulated outreach intervention. The model is decision-support research only.

## Not intended for
- Real automated sales/contact decisions.
- Employment, credit, housing, health or other high-impact eligibility decisions.
- Use on real personal data without lawful basis, notice, consent where required, security review and impact assessment.
- Inferring sensitive traits or targeting protected groups.

## Training data
Synthetic leads generated in src/leadmind/synthetic.py. Treatment is randomized with a known probability. Features are non-sensitive simulated business variables: activity score, platform-fit score, company size, tenure, broad region and business segment. For model fitting, only the numeric features listed in app.py are used.

## Model
A T-learner fits one RandomForestClassifier on control rows and another on treatment rows. Predicted uplift is estimated as P(convert | treatment, X) minus P(convert | control, X).

## Evaluation
The app splits rows into train and holdout sets before model fitting. Holdout policy evaluation uses the known synthetic assignment propensity. Uplift@K is a descriptive treated-control difference in the selected subset; Qini-style area is a ranking diagnostic, not a guarantee of incremental business value.

## Known limitations
- T-learners can be high variance and sensitive to model misspecification.
- No confidence intervals are included in the demo dashboard.
- Simulated treatment assignment is randomized; real observational data can be confounded.
- Segment comparisons can be noisy, especially for small groups.
- A model can be well-ranked overall and still have poor subgroup calibration or harms.

## Monitoring and governance
Track assignment integrity, overlap, calibration, policy value, drift, subgroup uncertainty, complaints and opt-outs. Require a pre-registered randomized validation and human approval before any real policy change.
