# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Small references for the Live cards. Only the page fetches images and pick coordinates, for one stem."""
import math

from .project import Job, Project


def _finite(value):
    return value if value is not None and math.isfinite(value) else None


def attach(project: Project, row: dict, job: Job | None):
    """Inside status()'s catalog batch, find the last completion, even when workers finish out of import order.
    Resolve just that movie's stem and source image. No job history, stats files, pick tables or images on a poll.
    """
    if job is None or not row.get("done"):
        return
    with project._db() as c:
        if row["stage"] == "motion":
            result = c.execute(
                "SELECT v.stem, m.created, m.ctf_fit_res FROM "
                "(SELECT movie_id, created, ctf_fit_res FROM micrographs WHERE job_id=? "
                " ORDER BY created DESC, movie_id DESC LIMIT 1) m JOIN movies v ON v.id=m.movie_id",
                (job.id,)).fetchone()
            if result:
                stem, created, fit = result
                row["preview"] = dict(stem=stem, mc=job.id, image_t=created, ctf_fit_a=_finite(fit))
        elif row["stage"] == "pick":
            from .pickthreshold import _applied
            row["picks_per_mic"] = round(row["picks"] / row["done"], 1)
            mc = job.params.get("micrographs")
            result = c.execute(
                "SELECT v.stem, m.created, p.created, p.n_kept, p.threshold FROM "
                "(SELECT movie_id, created, n_kept, threshold FROM picks WHERE job_id=? "
                " ORDER BY created DESC, movie_id DESC LIMIT 1) p JOIN movies v ON v.id=p.movie_id "
                "JOIN micrographs m ON m.job_id=? AND m.movie_id=p.movie_id", (job.id, mc)).fetchone()
            if result:
                stem, image_t, created, kept, threshold = result
                # Reflagging can replace a set of picks with as many others at the same threshold.
                row["preview"] = dict(stem=stem, mc=mc, image_t=image_t, created=created, picks=kept,
                                      threshold=_finite(threshold), rev=_applied(job.params))
