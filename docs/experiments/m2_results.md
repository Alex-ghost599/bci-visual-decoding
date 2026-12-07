# Step 2 M2: Shared Semantic Projection

Sub-08 screen with the T2e2 recipe plus a residual image projection:

- Validation 10-fold: 25.50 / 55.60
- Test: 50.00 / 81.50

T2e2 reference on the same subject: Validation 32.35 / 66.45; Test 50.50 / 80.50.

The projection slightly changes the test mix (Top-1 -0.50, Top-5 +1.00) but
substantially degrades the 10-fold validation. It is **not promoted** and was
not run on all ten subjects.
