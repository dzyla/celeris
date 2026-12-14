# Contributing to Celeris

Bug reports, data sets on which Celeris performs poorly, suggestions and code are welcome. Reports and suggestions in
issues are not contributions in the sense of the LICENSE and carry no terms.

## Reports and suggestions

Open a [GitHub issue](https://github.com/dzyla/celeris/issues). For a processing problem, give the job type, its
settings, the run log and, if the data are public, the EMPIAR or EMDB entry.

## Code and documentation

1. Read [DEVELOPING.md](DEVELOPING.md) for the code structure, the tests and the conventions every change follows.
   Its section "How a change is made" gives the workflow: one branch per change, a failing test first for a bug fix,
   the tests `scripts/affected_tests.py` picks, a second reviewer's reading of the diff, numbers for algorithm changes,
   and documentation in the same branch.
2. Make the change on a branch, with tests. Algorithm changes are checked on real data with the scripts in `scripts/`,
   and the pull request reports the numbers.
3. Preparing and testing a contribution is permitted under the noncommercial terms. Open a pull request and state in it: "I agree to the contribution terms in section 5 of the LICENSE file (version
   2026-11-27); I have the right to grant them, and my employer or institution, if it holds rights in this work, has
   agreed." Every co-author of the pull request's commits posts the same statement. Name any third-party material in
   the change, with its licence.

## Terms

Celeris is licensed for noncommercial use, with commercial licences granted through CU Anschutz Innovations, and is
planned to become open source. To allow both, section 5 of the [LICENSE](LICENSE) file applies to every contribution:

- The contributor keeps the copyright and grants The Regents of the University of Colorado and Dawid Zyla, and their
  successors and assigns, a perpetual, irrevocable licence, including a patent licence, to use the contribution and to
  sublicense it under any terms, including commercial licences and open-source licences.
- The contributor represents that they have the right to grant this; if an employer or institution holds rights in the
  work, it must agree.
- Every merged contribution is credited in the version history, the [CONTRIBUTORS](CONTRIBUTORS) file and the release
  notes; a contributor may ask not to be named. Co-authorship of publications follows the usual authorship criteria.
- A contribution gives no right to payment, royalties or a share of licence income.

The LICENSE file is the binding text.
