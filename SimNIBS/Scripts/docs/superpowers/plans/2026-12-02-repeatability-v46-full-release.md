# SimNIBS 4.6 full release implementation plan

1. Add failing tests for profile construction from the staged 30-file
   manifest and for runtime evidence generation.
2. Implement atomic campaign preparation and runtime probing commands.
3. Replace per-repeat CHARM initialization with one subject-level registration
   scaffold and direct fixed-label `meshmesh` generation; validate one
   corrected-label mesh per subject before releasing the arrays.
4. Add failing tests that require production-ready preflight, explicit
   `submit-full-1600` confirmation, and no pilot receipt variables.
5. Update the submitter without changing the 1,600-simulation scientific
   scope or existing stage implementations.
6. Add failing tests for exact post-campaign completeness and fixed-geometry
   validation, then implement the validator and dependent final stage.
7. Update operator documentation and run the complete repeatability-v2 test
   suite, shell syntax checks, diff checks, and a real local SimNIBS 4.6
   runtime probe before handing off HPC commands.
