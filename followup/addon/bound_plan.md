# A quantitative limit when two restoration operations have similar effects

This analysis followed the opposing-rating diagnostics. It measures a deterministic inequality. No model or hyperparameter is fitted on evaluation cases. Run it on every standard dataset and the three disjoint protocols used in the R8 matrix. Do not restrict the response calculation to conflicts. Keep the standard eligibility mask, response schedules and calibrated weights. The same two training-only assignments as for the rating analysis are used. Include compact and dedicated controls and the original independent two-unit selection on all mixed layouts. For each dataset, concatenate held-out folds before normalizing. Preserve all layouts in the output, even if the lower bound is loose.

For two targets A and V (audio polarity and visual polarity) denote their restored responses by D_j(A) and D_j(V). D_j is the intact response to replacing modality j. Define delta_j = ||D_j(A)-D_j(V)|| / ||D_j|| for j in {A,V}. Use identical donor schedules in all norms. For j=A the triangle inequality gives

||D_A|| <= ||D_A-D_A(V)|| + ||D_A(V)-D_A(A)|| + ||D_A(A)||.

The first and third terms, after normalization, are bounded by the errors for the V and A operations respectively. The other order holds for j=V. Thus the larger target-specific error is at least 50 max(0, 1 - min(delta_A, delta_V)) percent. This holds for both the four-response and six-check criteria and for identical masks implies the 50 percent bound. It does not assume linearity and is not a universal bound on a layout. The six-check error can be much larger. Report both the lower bound and observed maximum for each pair of operations, plus how often the same pair was selected across fits.

Replay only the stored trained choices. Save the raw response arrays and all assignments on the private server. Validate every original prediction and every physical replay against its stored inputs. Reuse the sign test selections exactly when available. No new labels or protocols are defined for these checks.
