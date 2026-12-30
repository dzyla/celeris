# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tutorial datasets: public data downloaded at the user's request, then an ordinary project with ordinary queued jobs.

    betagal   beta-galactosidase, RELION's tutorial movies: 24 movies of EMPIAR-10204 from the PDBj / EMBL-EBI copies
              of EMPIAR (https; RELION's FTP archive as the fallback): 6.4 GB
    t20s      T20S proteasome, the 20 EMPIAR-10025 movies of cryoSPARC's tutorial, from the public archive: 43 GB
    hiv       tomography: HIV-1 Gag VLPs, tilt series TS_01 and TS_03 of RELION 5's subtomogram tutorial (EMPIAR-10164),
              82 tilt movies from the PDBj mirror of EMPIAR, one file at a time: 37.4 GB
    tmv       helical: tobacco mosaic virus, 75 motion-corrected micrographs of EMPIAR-13339 (from EMBL-EBI): 2.5 GB

    import celeris as cel
    cel.tutorial()                                  # the datasets, their sizes (nothing is downloaded)
    prj = cel.tutorial("betagal", "/data/learn")    # downloads, checks, queues the jobs; returns an api.Project
    celeris tutorial betagal -o /data/learn         # the same on the command line (asks first)
    the dashboard: Project > Tutorials...           # the same, with progress on the page

Nothing is fetched at import or without such a call. A download keeps <file>.part files: stopping (Ctrl-C, Stop on the
page, a killed process) loses nothing and the next start continues where it was. Every file is checked by size and
SHA-256 (recorded in `DATASETS`, from the download they were tested with). Sizes and free disk are shown before starting.

The chain is made by `build_chain` through api.Project.queue = jobs.new_job + scheduler.queue_job, with built-in
presets: there is no tutorial job type, every job is what the user could have made by hand. Rules:
- the Select job is mode "wait": the class choice is the learner's, never automatic;
- the symmetry is a setting stated from the literature (`Dataset.sym`), never inferred;
- Sharpen is the plain automatic global B-factor;
- a tomography dataset (kind "sta") queues the built-in workflow "Tilt series to a refined map" (`_sta_chain`), its
  asked-for settings from `Dataset.route`;
- a helical dataset (kind "helical") queues `_helical_chain`: filament picking, a C1 map, a Helical symmetry check of
  that map (a diagnostic: nothing waits for it), then helical refinements with the screw stated in `Dataset.route`
  (the deposited map's rise, twist and point group; the refinement refines rise and twist from there, it does not
  search for them).

Downloads: one stream per dataset unless `connections` says more (EBI's per-connection limit for T20S); a host that
refuses (HTTP 401 / 403 / 429 / 451 / 503, FTP 421 / 530) stops the download at once, nothing retried, the parts kept.
A connection refused at the TCP level is tried REFUSED_TRIES times within seconds, then the file's next host (EBI's web
server refused about one connection in four while its FTP server answered every time; a host that is down refuses
them all and holds the download about 7 s). A connection that cannot be made at all (a timeout, no route, no name: a
blocked port) is tried UNREACHABLE_TRIES times, then the next host; when no host of a file can be reached, a dataset
with a fallback (betagal: RELION's FTP archive) takes it, and otherwise the error names where else to get the files
(`alternatives`); a first `tutorial()` call that fetched nothing removes the project it made. Every tutorial file's first
host is https (tests/test_tutorial_sources.py). The tomography dataset comes from the PDBj mirror of EMPIAR; EMBL-EBI's
web server is only the second host of its two small .mdoc files (EMPIAR's FAQ points large downloads to Aspera or Globus: `Dataset.note`).

The dashboard side: tutorial_api.py, web/learn.js; the lessons over the job pages: learn.py.
"""
from __future__ import annotations

import argparse
import contextlib
import ftplib
import hashlib
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from . import pathmap
from . import netssl
from .siteconfig import Refused as _PolicyRefused

STATE = "tutorial.json"                 # in the project: which dataset, where its files are, the jobs made
PROGRESS = "tutorial_download.json"     # in the project: the download's state, written every second while it runs
DATA = "tutorial_data"                  # default folder of the files, inside the project
VERIFIED = ".verified.json"             # in the data folder: files already checked, by size and mtime
GB = 1e9
RETRIES = 6                             # attempts in a row without progress before a host counts as failed
REFUSED_TRIES = 4                       # connections refused at the TCP level in a row before the next host (each
                                        # counts in RETRIES too), waiting 1, 2, 4 s between them: EBI's web server
                                        # refused about one in four (four in a row: 0.4 %); a host that is down is left
                                        # after 7 s (RETRIES' back-off: 2 min)
REFUSED = (401, 403, 429, 451, 503)      # HTTP answers that refuse us: the download stops at the first, nothing retried
SMALL = 1_000_000                       # bytes: such a file comes whole from one host (a host change restarts it)
GONE = (404, 410)                       # this host lacks the file: the next host is tried, this one is not asked again
TIMEOUT_S = 60                          # a connection silent this long is dropped and tried again
CONNECT_TIMEOUT_S = 12                  # a host that does not answer a connection this long counts as unreachable now
UNREACHABLE_TRIES = 2                   # connections in a row that time out or find no route / name: the next host
                                        # (a network that blocks FTP or a host: ~25 s each, not RETRIES' back-off;
                                        # a cluster's nodes waited 429 s on a blocked FTP server)


@dataclass(frozen=True)
class File:
    name: str                           # path in the data folder
    urls: tuple                         # tried in order
    size: int                           # bytes
    sha256: str = ""                    # "": printed and kept in the progress file, not checked (only while adding a dataset)
    archive: bool = False               # a tar to unpack (then removed, see Member)


@dataclass(frozen=True)
class Member:
    name: str                           # path in the archive and in the data folder
    size: int
    sha256: str = ""


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str
    source: str                         # what it is and where it comes from, one sentence
    empiar: str
    emdb: str                           # a deposited map to compare with
    emdb_note: str
    sym: str
    sym_note: str
    params: dict                        # published microscope parameters
    params_source: str
    files: tuple
    members: tuple = ()
    connections: int = 1                # files fetched at once (EBI limits each connection to about 1 MB/s)
    project_gb: float = 10.0            # disk the project's own jobs took in our run
    chain: tuple = ()                   # (stage, type, preset, inputs, settings) in order
    time_note: str = ""
    refs: tuple = ()                    # citations.py keys
    licence: str = ""
    kind: str = "spa"                   # "spa" single particles, "sta" tomography and subtomogram averaging, "helical"
    note: str = ""                      # how else to fetch the files (shown before starting): Aspera, Globus
    route: dict = field(default_factory=dict)   # sta: workflow key -> the settings it asks for (paths relative to the data);
                                                # helical: the stated screw and the filament width / segment step
    fallback: "Source | None" = None    # another way to the same data, tried when no host of a file can be reached


@dataclass(frozen=True)
class Source:
    """A dataset's second way to the same data (Dataset.fallback): its own files, archive members, movie glob and the
    MotionCtf settings that depend on those files (gain path relative to the data folder, frames, dose)."""
    label: str                          # what it is, for the line that says it is tried
    files: tuple
    members: tuple = ()
    movies: str = ""                    # glob under the data folder
    motion: dict = field(default_factory=dict)


_EBI = ("https://ftp.ebi.ac.uk/empiar/world_availability/10025/data/14sep05c_raw_196/",
        "ftp://ftp.ebi.ac.uk/empiar/world_availability/10025/data/14sep05c_raw_196/")
_T20S_MOVIES = (                        # the 20 movies of cryoSPARC's T20S tutorial subset (same stems); 2,164,325,984 bytes each
    ("14sep05c_00024sq_00003hl_00002es", "db3de8e2eaef3c2337645503918ce3229b4b597304e54c8ed5e9222635aa0d9b"),
    ("14sep05c_00024sq_00003hl_00005es", "22c6f984ba2165421a3794cea1e13eafc3f3d1e7d76b6b8049d0681d70089dbe"),
    ("14sep05c_00024sq_00004hl_00002es", "72446689b5a87c108b9ed9bd82fd5bcdfcfaaf7b997bb21bfa275ffdeb0a1ada"),
    ("14sep05c_00024sq_00006hl_00003es", "b78a86c3710f7080791e929faa4cc2e8d004132ba46a2556e60ad30136e39779"),
    ("14sep05c_c_00003gr_00014sq_00002hl_00005es", "fc73507e21e90674d30d2f7cebd07e3c3981d2f9fb14e33c07841417863f645f"),
    ("14sep05c_c_00003gr_00014sq_00004hl_00004es", "b254ba48db30728a8cfedac61da196a56affa3c84c9986cefe9cab3666964ce7"),
    ("14sep05c_c_00003gr_00014sq_00005hl_00002es", "512c0da33e7e8bb908709becd36f9576e04f6767997911b8d1af1d717f388447"),
    ("14sep05c_c_00003gr_00014sq_00005hl_00003es", "323f39012433795d7fa8cfe1946ef2c3ea831e1698e043cf2df9f19c4cc28031"),
    ("14sep05c_c_00003gr_00014sq_00005hl_00005es", "800935f2febb747f8e37e0858b6120ac265396fa59669e4f06ca1c1208e61cb8"),
    ("14sep05c_c_00003gr_00014sq_00006hl_00002es", "b0f4a0b085ca96f6dd85d51d268ed42c474476a97044b9feb3ddec22535c8c1b"),
    ("14sep05c_c_00003gr_00014sq_00006hl_00003es", "62eb9aa1323d57fdbe17ff59c995699e753f7187dfcb21cfc85a41af1b2eba97"),
    ("14sep05c_c_00003gr_00014sq_00006hl_00005es", "5608dec3e70b3d20d039be1171003dfb440310ce66cefc91948857d89e19476e"),
    ("14sep05c_c_00003gr_00014sq_00007hl_00004es", "87ad12398eb4fbc800bb72ae3cd399562405c447c7e416876a29ad7d52c54e51"),
    ("14sep05c_c_00003gr_00014sq_00007hl_00005es", "b774057497f8711c45642fa5b1daa375899f7604a0f1591e14c20b1148b5adca"),
    ("14sep05c_c_00003gr_00014sq_00008hl_00005es", "de7d27a3b043b4e0172feebbffc85daf4a0f152f09394e7dfd2ffb90e6dd3b8e"),
    ("14sep05c_c_00003gr_00014sq_00009hl_00004es", "97ea5015a4b10bd633a70612a2558f36d5fc5865a715f613a8f0c57f9e737b2d"),
    ("14sep05c_c_00003gr_00014sq_00010hl_00002es", "e7f415a5e858d1c0d4240bbf4381b96deb8b25911265793dd2cc48e1ffa44802"),
    ("14sep05c_c_00003gr_00014sq_00011hl_00002es", "92eb8d7a480fefec18bc3cf6c0d520c8b441546a416e5d225d47a570d8a8fe0f"),
    ("14sep05c_c_00003gr_00014sq_00011hl_00003es", "0ffe3497f937ae6ae27912525ea6bb106c9271f070ab67ff0def0bfe9a26e117"),
    ("14sep05c_c_00003gr_00014sq_00011hl_00004es", "04530a8ada6103d4e57ec21ba48f417c44666755b9165046aabbd199444d4835"),
)
_T20S_GAIN = "norm-amibox05-0.mrc"


def _ebi(name: str, size: int, sha: str = "") -> File:
    return File(name, tuple(u + name for u in _EBI), size, sha)


# HIV-1 Gag VLPs (EMPIAR-10164), tilt series TS_01 and TS_03 of RELION 5's subtomogram tutorial: from the PDBj mirror of
# EMPIAR (one stream; EMBL-EBI's web server only as the second host of the two small .mdoc files: EMPIAR's FAQ points
# large downloads to Aspera or Globus). 41 movies per series, dose-symmetric order, all 455,648,384 bytes.
_PDBJ = "https://ftp.empiar.pdbj.org/archive/10164/data/"
_EBI_10164 = "https://ftp.ebi.ac.uk/empiar/world_availability/10164/data/"
_HIV_ANGLES = (0, 3, -3, -6, 6, 9, -9, -12, 12, 15, -15, -18, 18, 21, -21, -24, 24, 27, -27, -30, 30, 33, -33, -36, 36,
               39, -39, -42, 42, 45, -45, -48, 48, 51, -51, -54, 54, 57, -57, -60, 60)
_HIV_SERIES = ("TS_01", "TS_03")
_HIV_SHA = {                            # name -> SHA-256, from a download of the PDBj mirror
    "mdoc-files/TS_01.mrc.mdoc": "6aafd7bf079bf3e0dd342095f92991a1a1c3faf01c2f0692188eed303b3e2959",
    "mdoc-files/TS_03.mrc.mdoc": "e8a90dde5f486605fd19c8f49bc327009306e6b9ea6dcd748dd9b465265d96a5",
    "frames/TS_01_000_0.0.mrc": "117c303163480aa6bd3a1c1298c5635486dd077babce770dfcaf4ca944245039",
    "frames/TS_01_001_3.0.mrc": "aa3d6e4da6b1f05567613c1bfaff39c916aa20d64e88e4458037033e4cf87852",
    "frames/TS_01_002_-3.0.mrc": "93b806ccbdfe50af9783efdae724772150b445d08a6ca7c73a182e6ab2e9569f",
    "frames/TS_01_003_-6.0.mrc": "2de0ac2b8a9a380929a83ffd6a97611e5f8d443e9bae8e4ae2ffe1565f66c6a5",
    "frames/TS_01_004_6.0.mrc": "d50fc401ccbbd9543b772f40a49f06999962be805aa06ae0ccaa52725c92d9b8",
    "frames/TS_01_005_9.0.mrc": "55d64ca9d0c8cee88d8f5d39fc33571dd63792f1fc162d894a76a12856bc8a5d",
    "frames/TS_01_006_-9.0.mrc": "2285ef0c00413298b5f293a3c4cdc4acd3134b053f51dc7bcd6da7b02d9899ea",
    "frames/TS_01_007_-12.0.mrc": "86c4fc1feb918cd417a5aea915e262d8a93d48781b6a905b0de2a0b54a1a0ed9",
    "frames/TS_01_008_12.0.mrc": "a1bfeaf74bd16cdeb34c49da0a817bcd4f5906fa367c85146308f3e6313b33ac",
    "frames/TS_01_009_15.0.mrc": "30ed462a14aab98aec330c5588ef9454388c88ef72759745f39ca9d9afa883c9",
    "frames/TS_01_010_-15.0.mrc": "0e6de42283302c30c2084008b504bcde4bbef210b0ebda8e0163ebc835859658",
    "frames/TS_01_011_-18.0.mrc": "a0d18d5a157bbd148d699d817889b360d757fc0dd398cb943fe91a451c2d3b43",
    "frames/TS_01_012_18.0.mrc": "c21f6ff6a24e24169087bb884abf935a520f2bad809e482bfea8fd0eb7725bb1",
    "frames/TS_01_013_21.0.mrc": "044f0b18da63f6fb1822481205e074fed2fa7dda0a29e197673cfbd77b25ff76",
    "frames/TS_01_014_-21.0.mrc": "4334e0631199f9de3fc8c9e9428eeaa698d7a1edb0f7731f656ef3d3456e30de",
    "frames/TS_01_015_-24.0.mrc": "4b0417a06e886d7bca39edf7f42736513829d0aa2221dc71f259a85c3a2f3f37",
    "frames/TS_01_016_24.0.mrc": "5a776d66acda450ff7495970d0f58a0ed7142f68859f1fb11b9de772b1f6d725",
    "frames/TS_01_017_27.0.mrc": "84592897f8d51f1200f65c5185dd6f6016b11cffe689bdc6f962e14864f4d653",
    "frames/TS_01_018_-27.0.mrc": "628021c4d211253f039e7e8187641c26c79893a22ce4faaab813aed0b31132b6",
    "frames/TS_01_019_-30.0.mrc": "9ebd9b98e7ca64fb7042d1d192ff149f845b7656dd953991d75fad4e8b8869bb",
    "frames/TS_01_020_30.0.mrc": "e6780acb0df21aae077fb9a5fdaf80a1553cd0fb4a339482aa59799b2642029d",
    "frames/TS_01_021_33.0.mrc": "1709cc7ce9024327a24216a14c1ca1e39c2f11b61749d41c50748f4f66fb6303",
    "frames/TS_01_022_-33.0.mrc": "c1585ce8241cca48f2afd4f7cb7dc8bcd51cf95f766e13480af9b8f8dd68a00f",
    "frames/TS_01_023_-36.0.mrc": "966d8cd7a9dceae06ca575668110295b01742d36d0451b714e9fc613159c5c1b",
    "frames/TS_01_024_36.0.mrc": "524cf1655ca74f8012734eae24baa276201b8b841391566b8c6caa8786352ec4",
    "frames/TS_01_025_39.0.mrc": "d7172445bb10813f92a07cc277bf47d8361d6e9f2192b62018faaff133fe3673",
    "frames/TS_01_026_-39.0.mrc": "81961705be37552c8a77a03d89dd81b70f79e47d313c7c43b8e66740c71512fa",
    "frames/TS_01_027_-42.0.mrc": "c9f00beb25d586e4f46adebee295674132a37d69e58507f628d2f50ca0b356ed",
    "frames/TS_01_028_42.0.mrc": "45516ce6b826bfceb3f2975bb274cee8842543146d60da9fe99962703df15c4d",
    "frames/TS_01_029_45.0.mrc": "76ef934430a68b0047c506c5b550a000973aab0d0c539440078bd71ec2469107",
    "frames/TS_01_030_-45.0.mrc": "3becac9ae1afadd8fc5d03448953d154767dd6991604d12a17445c968c476314",
    "frames/TS_01_031_-48.0.mrc": "3fb29c4507564e683e67ba5c67de2c04573b7637dced2e3ea364f74f0d4299b6",
    "frames/TS_01_032_48.0.mrc": "bc2164a32461ee5e12a42ac669dc7440274d0bcdd4abee68ebe83a98eda0b53b",
    "frames/TS_01_033_51.0.mrc": "94ae0429eb82cc985e6035519c2642b89b1f743c703e61ff13b0158b2652d390",
    "frames/TS_01_034_-51.0.mrc": "b6edaa9a5f5d9a44cf464b9318e6544ec230cb6b75a72f1253d4c9c5c0a4499e",
    "frames/TS_01_035_-54.0.mrc": "427ed3898d26f29bfaefefdfc229ea2472a5cd764ff8c18aac00c43f5229c1bf",
    "frames/TS_01_036_54.0.mrc": "e6906715a75d97e035d51c678e91f5bd15902c49f2ab416b351630067ca42e3b",
    "frames/TS_01_037_57.0.mrc": "b38072f095d5e01ec2fe2d356b0e2d0933e8f657f7d2856ceea7dd176f6b5c29",
    "frames/TS_01_038_-57.0.mrc": "37236b31580f9af2a5042a7e6bead8bbc822ee2d9e3481fb51d9e13494143dcb",
    "frames/TS_01_039_-60.0.mrc": "9d6b1311e653535384de635e9600a4112381addd406613761bdd539f79b9641e",
    "frames/TS_01_040_60.0.mrc": "52ecb9325fb6ccae05ef804260fca672d9ec3595f33a57b3baae50e52d3bc5a3",
    "frames/TS_03_000_0.0.mrc": "bc27ebf3eb08d2800027517b7e6db1c410dcd7e0033999f9dee735cb42218e8f",
    "frames/TS_03_001_3.0.mrc": "15a1b752ad73c1fb54e5e07ea91c7d6737210342f44e3f31fb78bfc424635427",
    "frames/TS_03_002_-3.0.mrc": "7c53b7ddb45e753e53e12fc43ad9e8074feeabc4f7b5042bc3b092cc21915d9e",
    "frames/TS_03_003_-6.0.mrc": "95013ef2be49b84bca7946b2c358b58ba32d3c25cc6a8afd176bf701eaa65b82",
    "frames/TS_03_004_6.0.mrc": "b7da7d38c068c2c452ab365f29a877cb95efe720af8072557e569c80e9b70287",
    "frames/TS_03_005_9.0.mrc": "ad73dc6aa116277cd73bd028764422b2610db6eb1e3ef811be17bbe80b41e522",
    "frames/TS_03_006_-9.0.mrc": "f45a74104d7c6e3e15cd05417b1d4e42661ca110291c25fddef4228d3ecb4aaf",
    "frames/TS_03_007_-12.0.mrc": "ebe0070bf1a1fdf13cf428d592bfb9f14c1912574122df528fc12f63e2a9442b",
    "frames/TS_03_008_12.0.mrc": "5de3e5642dd6ab3df2112296020c38b9fec5ea5eddcba64c1c520dd1cca18197",
    "frames/TS_03_009_15.0.mrc": "5bf0797bfdabab8ac10444fa68fda0e1092652ba872add8815746e33252948d1",
    "frames/TS_03_010_-15.0.mrc": "710d15ebe07ab6ceeba818de9381faa2eccb02f323c1f1012db59883d44956d9",
    "frames/TS_03_011_-18.0.mrc": "846eba547f39426a75339d324d6e9e724e9df2ca52a093b0c32d4c8c55fac53d",
    "frames/TS_03_012_18.0.mrc": "2dda7f2fda35f2c7fe73830695f2a35e1865b654e831ab2f44e13545825a7a5a",
    "frames/TS_03_013_21.0.mrc": "7e7189264ad5ae9427c46c1d91bab15bc633e884588620099d029d52e9b9a477",
    "frames/TS_03_014_-21.0.mrc": "82cd6164b2f3d7f6f88176b09ca2b322c1039f554f16f2eea7c62a18ad79d3ff",
    "frames/TS_03_015_-24.0.mrc": "b692fa6d4f50ce2252dbbf50d0027c632ed316079766e5c5d01310514a32ab7c",
    "frames/TS_03_016_24.0.mrc": "94264a19a055d684136bacd89a5a26c776391a596d7182b68e732399e3e74c90",
    "frames/TS_03_017_27.0.mrc": "564852d08a0131eb0ef6789b2dd115b1f81a12d2c033c5d83ed6bbab72838334",
    "frames/TS_03_018_-27.0.mrc": "c0776429b5857d6e61e0500549ae3cc89a9a1861e9848d2a84cb5de19339c8f8",
    "frames/TS_03_019_-30.0.mrc": "39ccdd321d844f2fbf0bffc73871c593e785724501ae57490f570990f5a80600",
    "frames/TS_03_020_30.0.mrc": "98210fa3b17fd4e1d0655c349e7e7945291489bf55c1d3ef9bee8f32c48ecae0",
    "frames/TS_03_021_33.0.mrc": "fa67f298076ab142c4f6c38bdbd3b436d84b2f9fa6cdd017e31a90e277a72c38",
    "frames/TS_03_022_-33.0.mrc": "aa87d526515b39bc24d6f56b8028bc4b2af9eb825886109711b437ac43561e51",
    "frames/TS_03_023_-36.0.mrc": "19635671b9879ddae1d1f30aeb13ffd15412364d21ce30c143a705f298657916",
    "frames/TS_03_024_36.0.mrc": "3ea71ae9aab68aa45fbc4c286a387f461aed27689ac373420d6b04f53d1d2d9e",
    "frames/TS_03_025_39.0.mrc": "79639fbb169d6b97f051b70724e0e7403649b15726b106f506983b23e1fa562d",
    "frames/TS_03_026_-39.0.mrc": "9b45fde61a7349287c9ab1040441cc896636f0c4041ba843d6d82abbf6c0fca3",
    "frames/TS_03_027_-42.0.mrc": "909ae8c7e27c525174579470e48489eac71d67bc587a486b972a82b6b303f750",
    "frames/TS_03_028_42.0.mrc": "941af90a048a09ca046a1e7fccba16c574ec62fe0e2058b7f45abe267a6bbe7f",
    "frames/TS_03_029_45.0.mrc": "626aefa592a4a1b99e0b847bf25daeca110e070aa92af998c4dc5b5f397f7292",
    "frames/TS_03_030_-45.0.mrc": "f538a8d1ac6addf369048a168222f347bf5a3d05722d5d64d6ab97c99bbe7ba0",
    "frames/TS_03_031_-48.0.mrc": "2aaf7553a95a7c90e558fe1b87fec3f0d1ff33298e899832a1f7751dc04dc6ea",
    "frames/TS_03_032_48.0.mrc": "4b79a45f633cb0ccf2d1db54e5c95612b39b4e3835f014772dd2639fde0ac1a8",
    "frames/TS_03_033_51.0.mrc": "f2c0862962a5f98964bd6ee1ab2cd98d9a74e7bdd386a0298cd93d1ef9175f49",
    "frames/TS_03_034_-51.0.mrc": "3dc11771b51085d5057d55e3815769f01e49f5eb00223238ca6145de73be7b39",
    "frames/TS_03_035_-54.0.mrc": "0f19d2e89b48aa45b7a068aabb895a66098850cf3be97b707f4775ffe3492f68",
    "frames/TS_03_036_54.0.mrc": "b4cb68d201d616aeb49892112b1f6db159006360b7b0f7e05d69b4f2c8e6c5d3",
    "frames/TS_03_037_57.0.mrc": "b27d0235d0a71a66539b2a48125998ff484382590c57c0ac7411d9019622e188",
    "frames/TS_03_038_-57.0.mrc": "ee1e9ad2035a1b8ab9e85d54541e3bad6a6b70c8d87dbc4681ff4567999e1d2b",
    "frames/TS_03_039_-60.0.mrc": "6b3d5386d3ed43890054f24f98e0ed8462c0d232b914be132603883c53711fa4",
    "frames/TS_03_040_60.0.mrc": "3516e413f03d097c93bbd5044f5d7b440db9cb3376e280f86eab71d098707510",
}
_HIV_MDOC = (("TS_01", 21394), ("TS_03", 21451))


def _hiv_files() -> tuple:
    out = []
    for ts, size in _HIV_MDOC:
        n = f"mdoc-files/{ts}.mrc.mdoc"
        out.append(File(n, (_PDBJ + n, _EBI_10164 + n), size, _HIV_SHA.get(n, "")))
    for ts in _HIV_SERIES:
        for i, a in enumerate(_HIV_ANGLES):
            n = f"frames/{ts}_{i:03d}_{float(a):.1f}.mrc"
            out.append(File(n, (_PDBJ + n,), 455648384, _HIV_SHA.get(n, "")))
    return tuple(out)


# Tobacco mosaic virus (EMPIAR-13339, Chinmaya et al. 2026): the deposit holds 5,824 motion-corrected, dose-weighted
# micrographs (Falcon 4i, 300 kV, 0.4568 A/px, float16 4096 x 4096). These 75 are the ones with the most kept filament
# segments among the first 242 of the archive's listing that a Pick of filaments (180 A wide, 28.16 A step) traced and
# whose CTF fit was finer than 6 A (94 of the 242): 9,567 of that run's 19,556 kept segments, CTF fit 4.5 A median.
_EBI_13339 = ("https://ftp.ebi.ac.uk/empiar/world_availability/13339/data/MotionCorr/",
              "ftp://ftp.ebi.ac.uk/empiar/world_availability/13339/data/MotionCorr/")
_TMV_MICROGRAPHS = (                    # (archive file name, bytes, SHA-256), from our download
    ("000023979465201704628_FoilHole_29127469_Data_29126055_29126057_20250130_011818_EER_patch_aligned_doseweighted.mrc",
     33555456, "eb95a8ee7fddbcfd7b96ef626996ffdf7494abdda807ecf5b437ac6af277ef72"),
    ("000214754194694784755_FoilHole_29128486_Data_29126061_29126063_20250130_042102_EER_patch_aligned_doseweighted.mrc",
     33555456, "f2ad5347f0f79a36f9a9166af005fbabf20ef3ccce3fac26ed8b019fe5049bea"),
    ("000173415225321888396_FoilHole_29127949_Data_29126043_29126045_20250130_013823_EER_patch_aligned_doseweighted.mrc",
     33555456, "b66342b09ba6c3f8ae10977bbfcae970d3a4036433dc273d127c42e586b7a15e"),
    ("000863186352028873191_FoilHole_29128492_Data_29126049_29126051_20250130_043504_EER_patch_aligned_doseweighted.mrc",
     33555456, "e35677a0da0dbe7d8ae4bd4230c1b7cff46771268a334ec85cdeef614c2c6a33"),
    ("000039609922117691974_FoilHole_29128048_Data_29126147_29126149_20250130_034004_EER_patch_aligned_doseweighted.mrc",
     33555456, "22bcf3320644cb0665eca4027bcaaad66006e506a2866b29cda5d875860c94b2"),
    ("000837044160847458045_FoilHole_29127462_Data_29126153_29126155_20250130_010003_EER_patch_aligned_doseweighted.mrc",
     33555456, "dd3fb84d301a1d4cbbfcd2cddfc328707e42c1837e898db403643ae53d97efac"),
    ("000633522864968939030_FoilHole_29126447_Data_29126058_29126060_20250129_224658_EER_patch_aligned_doseweighted.mrc",
     33555456, "ba13775049f2a8982142386df20d121b494394d41ff17a949ab9f758c324bc81"),
    ("000060042098628002766_FoilHole_29126925_Data_29126031_29126033_20250129_231535_EER_patch_aligned_doseweighted.mrc",
     33555456, "229a630ccc38a77450154ebe275f8beca75813d24a19e7b7f8b01b4a6248c5e7"),
    ("000656984103201972306_FoilHole_29126452_Data_29126037_29126039_20250129_225331_EER_patch_aligned_doseweighted.mrc",
     33555456, "824487d7e90aa37ba7e5a7da6bf466d29d975006973b835e7a41179f0369e6be"),
    ("000291927558109991560_FoilHole_29129018_Data_29126153_29126155_20250130_051916_EER_patch_aligned_doseweighted.mrc",
     33555456, "19975547b96bbec4677dce7195c5758186b48c2d8f1c3049cf7c393034107dc2"),
    ("000782761546255643790_FoilHole_29126923_Data_29126055_29126057_20250129_231119_EER_patch_aligned_doseweighted.mrc",
     33555456, "176445455e0d5aaee628dacffeb5d3c7c7839430de04ebfaf23b4f513c6298bf"),
    ("000629152499933838334_FoilHole_29128074_Data_29126061_29126063_20250130_034730_EER_patch_aligned_doseweighted.mrc",
     33555456, "43baccec109d0c917f3966acae349f79923428c1de16d7b220d9b70631a41426"),
    ("000369674605298207334_FoilHole_29127460_Data_29126046_29126048_20250130_005548_EER_patch_aligned_doseweighted.mrc",
     33555456, "ec1e6a67103d545b9caebfca4b2f774cb6efdd430f76c5dfeec1d0ebc67d7218"),
    ("000714879746507314184_FoilHole_29127435_Data_29126153_29126155_20250130_000356_EER_patch_aligned_doseweighted.mrc",
     33555456, "549b3dfa535abde8d5c820089d9f25532910585c54a8473197f8dda1cf84b715"),
    ("000622728050466302690_FoilHole_29128493_Data_29126153_29126155_20250130_043639_EER_patch_aligned_doseweighted.mrc",
     33555456, "30a4371f785347da966464f6539ae11fcd195785f0cfc0e099552332fd9139c5"),
    ("000507551856527311720_FoilHole_29127966_Data_29126031_29126033_20250130_021939_EER_patch_aligned_doseweighted.mrc",
     33555456, "e52e6ac6ed96ba0ab65e7f4c8e97eff1e8e92900f6ebeef9d9de4f0c8f89df58"),
    ("000734185763458569059_FoilHole_29126936_Data_29126040_29126042_20250129_233500_EER_patch_aligned_doseweighted.mrc",
     33555456, "0baaa01643803861038ef582ceaff58855a5328a135b276e6bb560c19177e529"),
    ("000032311838483578522_FoilHole_29127970_Data_29126028_29126030_20250130_022923_EER_patch_aligned_doseweighted.mrc",
     33555456, "bb6efa37405160f14352bc251afac45afbf455e279dabcc021214fe9cde52d7b"),
    ("000441233760813216658_FoilHole_29127458_Data_29126049_29126051_20250130_005102_EER_patch_aligned_doseweighted.mrc",
     33555456, "819e401ef1ae80625432136bdb23a7b626452c9c7e97355f0f18da6af12f31b9"),
    ("000047500619747272152_FoilHole_29128516_Data_29126034_29126036_20250130_045346_EER_patch_aligned_doseweighted.mrc",
     33555456, "24cf6f1c81210f3df3b310972c60624e1b311a402712034a09ffedc1fa2ee212"),
    ("000167722734954829122_FoilHole_29126437_Data_29126055_29126057_20250129_222307_EER_patch_aligned_doseweighted.mrc",
     33555456, "ab0e21f6f36dd18c3433ec2cfaf26a6aab02b5967a085eb1bbad90384e93fa03"),
    ("000604790036675289058_FoilHole_29125568_Data_29126147_29126149_20250129_214327_EER_patch_aligned_doseweighted.mrc",
     33555456, "be67dfa2c583f3a8a22e471d75c58835dbe3c262f1574e2af8ee0501f389fe40"),
    ("000618115676574265192_FoilHole_29128492_Data_29126061_29126063_20250130_043531_EER_patch_aligned_doseweighted.mrc",
     33555456, "d855797888adb85178dc197661ca01d79742299da079d564e96829cc1f06004d"),
    ("000686206647335902444_FoilHole_29128483_Data_29126046_29126048_20250130_041319_EER_patch_aligned_doseweighted.mrc",
     33555456, "fa0484f3396236f90fc805573864a404825314feda5e80ea8e2f978c4e12e3f2"),
    ("000429375832508464851_FoilHole_29128516_Data_29126022_29126024_20250130_045331_EER_patch_aligned_doseweighted.mrc",
     33555456, "aeb7a091b13ef0845ca6670e3396b1365ec8cbe1c86abdbc58be3e03265a2af7"),
    ("000531691412466965637_FoilHole_29127963_Data_29126061_29126063_20250130_021317_EER_patch_aligned_doseweighted.mrc",
     33555456, "31d2f97a3251c76d7e81411f7a845b8697fe94a8d8302c27587951abfd60e050"),
    ("000420497618636590188_FoilHole_29126935_Data_29126052_29126054_20250129_233302_EER_patch_aligned_doseweighted.mrc",
     33555456, "838cb9b9b1d44c2282dca7a93e5fda9bd0de1123d3b26a731e6abf93e7d4c18c"),
    ("000172036575221696652_FoilHole_29128497_Data_29126025_29126027_20250130_044627_EER_patch_aligned_doseweighted.mrc",
     33555456, "b85096a8ecb9f573d38688334904e748c3217fa931876f8f255b2972ca965456"),
    ("000317473431430044238_FoilHole_29126940_Data_29126031_29126033_20250129_234201_EER_patch_aligned_doseweighted.mrc",
     33555456, "005d0dfda27fce3bc6c8237c6ad61e3c4672b07f0cb7aedbc8fc37d07186f913"),
    ("000110345035043071040_FoilHole_29129040_Data_29126061_29126063_20250130_055849_EER_patch_aligned_doseweighted.mrc",
     33555456, "d615ce43a617c9c21eece4218521e4c9ebdaee6a601127cde18ff2981ce24fbf"),
    ("000871207746928627891_FoilHole_29127445_Data_29126046_29126048_20250130_002838_EER_patch_aligned_doseweighted.mrc",
     33555456, "7ed03a95a83a30da59c84cc338a7a6f6a4377228672f4fa3426746834c28f28a"),
    ("000705180227787526832_FoilHole_29126921_Data_29126055_29126057_20250129_230628_EER_patch_aligned_doseweighted.mrc",
     33555456, "5dc6a316362698fdd51a3dca6109a0d2e6a27f44cbb1df9fdb7cdeab961a3344"),
    ("000333673352947046120_FoilHole_29126949_Data_29126185_29126187_20250129_235437_EER_patch_aligned_doseweighted.mrc",
     33555456, "bcdc3d51db9327b280ed7299b606fe02d83dc96d1271e1aa615633ffebc9e454"),
    ("000557692563171690688_FoilHole_29126942_Data_29126142_29126144_20250129_234627_EER_patch_aligned_doseweighted.mrc",
     33555456, "c3d748323b2508b5f993eb68c034ecd62e5f606e81bf0d732414bba7c19fb6c3"),
    ("000743931427279884001_FoilHole_29126920_Data_29126153_29126155_20250129_230302_EER_patch_aligned_doseweighted.mrc",
     33555456, "ca0329f555bd4acdb81a60f660ae545bfeb9dadc8a0bb9590664d4d6be8fadbc"),
    ("000280246854994829523_FoilHole_29127944_Data_29126022_29126024_20250130_012503_EER_patch_aligned_doseweighted.mrc",
     33555456, "b9a59b945fe6049e5d84f70c998105ce3276450ac7ea97937af54ae439b89308"),
    ("000001989609016374743_FoilHole_29127966_Data_29126046_29126048_20250130_022002_EER_patch_aligned_doseweighted.mrc",
     33555456, "e4e53031e95497169d10253069a202171ec86bb781e9076f816cc2953058f54e"),
    ("000354735016383961584_FoilHole_29129036_Data_29126037_29126039_20250130_055043_EER_patch_aligned_doseweighted.mrc",
     33555456, "b64c29aeb121ce9abf0abc813d1f7fd4961d94fc9991a66d6050c0a0a5d997e1"),
    ("000196298584620302628_FoilHole_29125560_Data_29126037_29126039_20250129_212653_EER_patch_aligned_doseweighted.mrc",
     33555456, "cd59f88460ca8cbf8a6d749150f6deba97abc8693f3547d03117b44e4f205156"),
    ("000249512673442721520_FoilHole_29129019_Data_29126147_29126149_20250130_052133_EER_patch_aligned_doseweighted.mrc",
     33555456, "f87fb883558dd512cfbc67f0c5f64f11b3edb4077b278cf3c3ab1a9c9950f3de"),
    ("000868272039309805847_FoilHole_29127990_Data_29126142_29126144_20250130_031302_EER_patch_aligned_doseweighted.mrc",
     33555456, "b88676cdc0dd9c0595c33fab0a23feb336cae20c78baac2567ebe261fd035cf4"),
    ("000574667986176500403_FoilHole_29127959_Data_29126031_29126033_20250130_020221_EER_patch_aligned_doseweighted.mrc",
     33555456, "546341ec9beaf511523b314b7a0c8890c222ee5b7d6ab8b918357196344c91d7"),
    ("000774358503909056419_FoilHole_29126923_Data_29126031_29126033_20250129_231037_EER_patch_aligned_doseweighted.mrc",
     33555456, "1b0a9861024f6bf702dd8406e1cbbdf2a3378ddca1c70d26d2d7a8e39ca72a32"),
    ("000032421748121174901_FoilHole_29127450_Data_29126061_29126063_20250130_004133_EER_patch_aligned_doseweighted.mrc",
     33555456, "f7d3cc60ce8cc4e02fb5e1f0620fe7d0707e36c556c1422b411d2c27bdd535ac"),
    ("000425159686809965976_FoilHole_29129038_Data_29126153_29126155_20250130_055242_EER_patch_aligned_doseweighted.mrc",
     33555456, "fd79de2b2d62357e28e5ce70a2e2d91bd0c339dc5b338519921639a0485ce67f"),
    ("000847340601551299927_FoilHole_29127970_Data_29126153_29126155_20250130_022911_EER_patch_aligned_doseweighted.mrc",
     33555456, "c0fa1d511189cf70f9530c637f9bbf9c7ad03fde532760c2c5b998bc986b2d3b"),
    ("000003949981189840976_FoilHole_29126931_Data_29126153_29126155_20250129_232941_EER_patch_aligned_doseweighted.mrc",
     33555456, "5e579969f3bf3a6da7bc31e7f60e5043811f6c6aa92a1bc016509a08aa40277c"),
    ("000423929417795396836_FoilHole_29125542_Data_29126058_29126060_20250129_205340_EER_patch_aligned_doseweighted.mrc",
     33555456, "7dbccc854b9363f7aa22c28b7a50153c750b888f328ccc17af39e67d82ecaa0e"),
    ("000054496994765057295_FoilHole_29125544_Data_29126049_29126051_20250129_205803_EER_patch_aligned_doseweighted.mrc",
     33555456, "b75c758bee2968d4ffb5165af22424b30126cf23a34da105333c19c3751fe3e9"),
    ("000259865357263824748_FoilHole_29127985_Data_29126028_29126030_20250130_030333_EER_patch_aligned_doseweighted.mrc",
     33555456, "9ccc6f8569232be47d703ffedf8fc86980436a7e14d7d7d20f609241be2f76b6"),
    ("000764903716395109448_FoilHole_29125546_Data_29126153_29126155_20250129_210214_EER_patch_aligned_doseweighted.mrc",
     33555456, "158da6a6a5dee47b537492339075112a4f910abe122d334862846f89c87da02c"),
    ("000795298127310309057_FoilHole_29127983_Data_29126153_29126155_20250130_025825_EER_patch_aligned_doseweighted.mrc",
     33555456, "95459bbeaae23a8b049faad1de4314fb606fada8a4e2e5ad12efb58a550dde0c"),
    ("000015249124635250823_FoilHole_29127464_Data_29126037_29126039_20250130_010524_EER_patch_aligned_doseweighted.mrc",
     33555456, "bf593676131591ab04764b0bc4d3ba89e8758dece319fb5f2f0e491f855a38d0"),
    ("000703556717487614202_FoilHole_29127465_Data_29126037_29126039_20250130_010748_EER_patch_aligned_doseweighted.mrc",
     33555456, "19e0f5e18719057adfb00c1b606a166727d92a6b16f15ba862b6e259257f8f6d"),
    ("000318579958711866743_FoilHole_29126936_Data_29126055_29126057_20250129_233531_EER_patch_aligned_doseweighted.mrc",
     33555456, "ddca2d847b64669f0c8e92ee07b17d37ce1bf53aab0bf1756016a05462eea10f"),
    ("000251985110238098216_FoilHole_29125543_Data_29126147_29126149_20250129_205446_EER_patch_aligned_doseweighted.mrc",
     33555456, "c93897c00dde0d7c37f50c1407774ca063c3536c0a0c5a9389768b3622349447"),
    ("000741444625803501839_FoilHole_29127993_Data_29126142_29126144_20250130_031535_EER_patch_aligned_doseweighted.mrc",
     33555456, "b4b6990730fde212b68bf1b1ea257e4d4b9c0b429acb82299acdacf850a18c02"),
    ("000259360931052751377_FoilHole_29126434_Data_29126058_29126060_20250129_221616_EER_patch_aligned_doseweighted.mrc",
     33555456, "f6b49bd53ad41fc467e73df150e57dd3f231623ce03279a23b5377eadd228f18"),
    ("000715393066944202550_FoilHole_29126937_Data_29126028_29126030_20250129_233709_EER_patch_aligned_doseweighted.mrc",
     33555456, "e033a4224a09025f809c7addee54fed430f7098badf80ca6c60afbea366858c7"),
    ("000743426942175426499_FoilHole_29129019_Data_29126043_29126045_20250130_052212_EER_patch_aligned_doseweighted.mrc",
     33555456, "c4a9bdc74d08dba02afb6e46010ffc4f982ae7885038195d9e98971dc924fd8f"),
    ("000135149738238730815_FoilHole_29126928_Data_29126046_29126048_20250129_232303_EER_patch_aligned_doseweighted.mrc",
     33555456, "dc6b1ce5c4fb1514d373ec16c1a98b42a168adef8ce09697a5aef8a2b590ac32"),
    ("000115499644493487615_FoilHole_29126427_Data_29126022_29126024_20250129_215554_EER_patch_aligned_doseweighted.mrc",
     33555456, "b7e51dfe91b7b5c55dea018e5d9f126acbcb343587e998beb207f03bf251a8b6"),
    ("000395361663089849291_FoilHole_29126946_Data_29126028_29126030_20250129_235138_EER_patch_aligned_doseweighted.mrc",
     33555456, "d223dde692ea77d949f6a4da0934e83aa60219ccfb163d5f0f379800f264f92f"),
    ("000698132559740814204_FoilHole_29129015_Data_29126031_29126033_20250130_051216_EER_patch_aligned_doseweighted.mrc",
     33555456, "9d3ca404720dc2dad292f4cd7332a45149678fd88c0cc1b45ded0e6120d16227"),
    ("000855979892791591141_FoilHole_29129011_Data_29126147_29126149_20250130_050056_EER_patch_aligned_doseweighted.mrc",
     33555456, "de63ffa6e0b993996aefd42ab79f0a4f212c8501f38181047c3f3e1b9685b3db"),
    ("000381635074319547554_FoilHole_29127971_Data_29126034_29126036_20250130_023153_EER_patch_aligned_doseweighted.mrc",
     33555456, "ba8aa7e73cb79cbe8f6a6f15f1ae2928df4695ed774083e5f54f5413dbcee2f6"),
    ("000400587268511122310_FoilHole_29125554_Data_29126028_29126030_20250129_211210_EER_patch_aligned_doseweighted.mrc",
     33555456, "2d10c68090671a456957191fc520a764d92599f89297e7d6f55f1578fc567b4e"),
    ("000232786918449720318_FoilHole_29125551_Data_29126142_29126144_20250129_210441_EER_patch_aligned_doseweighted.mrc",
     33555456, "3bbc42568a4382f2efedfddcfe212f12e8263b5ed2f1b159cf90bd17334ee370"),
    ("000751263114352505872_FoilHole_29129021_Data_29126025_29126027_20250130_052627_EER_patch_aligned_doseweighted.mrc",
     33555456, "a2b20c9b5c8d22850f47b000343fb70c6ca03b41d8d8c28d4be099e4e1365817"),
    ("000371878733439642469_FoilHole_29129028_Data_29126185_29126187_20250130_053909_EER_patch_aligned_doseweighted.mrc",
     33555456, "0e913a3946749709ca1b573b91980ad27f900efc50df73c8b92750dba0e59bff"),
    ("000398526817987695152_FoilHole_29128497_Data_29126179_29126181_20250130_044650_EER_patch_aligned_doseweighted.mrc",
     33555456, "797915b45185bb06ec5c170eda250f94fe35d3ae4a75975b1f42d98efbb596b1"),
    ("000877209299499725803_FoilHole_29129029_Data_29126031_29126033_20250130_054106_EER_patch_aligned_doseweighted.mrc",
     33555456, "5e4c044298e249d9c28b9729d1609f03bac8450e94c1b0dc9309ca361312fe15"),
    ("000443172127413050013_FoilHole_29125541_Data_29126025_29126027_20250129_205002_EER_patch_aligned_doseweighted.mrc",
     33555456, "0fd6506784434847da8ef1ad5e541c3b4ec32855b0cbc900c41deea196ab50d5"),
    ("000771708766180995399_FoilHole_29125565_Data_29126058_29126060_20250129_213949_EER_patch_aligned_doseweighted.mrc",
     33555456, "2b3ee8adfcd801671890c2de9c64d3d4c39a019ee24499458d7a00fffef38728"),
    ("000111087491777301234_FoilHole_29128484_Data_29126034_29126036_20250130_041524_EER_patch_aligned_doseweighted.mrc",
     33555456, "cad4d84389069c51fba63cbd2f71b16c5035cf1edc11182ea3ab5a9907fb6a40"),
)


def _tmv_files() -> tuple:
    return tuple(File("micrographs/" + n, tuple(u + n for u in _EBI_13339), size, sha) for n, size, sha in _TMV_MICROGRAPHS)


# Beta-galactosidase: the 24 movies of RELION's tutorial as EMPIAR-10204 holds them (49 frames each; frames 1-24 are the
# tutorial archive's 24 frames bit for bit, checked on all 24 movies) and the entry's gain reference (the
# archive's gain.mrc transposed and turned 180 deg, value for value: MotionCtf's gain orientation search finds it),
# from the PDBj copy of EMPIAR (one stream) and EMBL-EBI's as the second host, both https; sizes and SHA-256 from our
# download of the PDBj copy (EMBL-EBI's sizes the same; movie 21's SHA-256 the same in a second download). RELION's own
# archive (24-frame movies, 3.2 GB) is on the MRC LMB's FTP server only, which many networks block (a
# cluster's login and compute nodes timed out on it): it stays as the fallback.
_PDBJ_10204 = "https://ftp.empiar.pdbj.org/archive/10204/data/"
_EBI_10204 = "https://ftp.ebi.ac.uk/empiar/world_availability/10204/data/"
_BETAGAL_DOSE = 30.6 / 24 * 49         # e/A2 over the 49 frames (MotionCtf dose_total: all of a movie's frames;
                                        # the first 24 then get the tutorial's 30.6 e/A2)
_BETAGAL_MOVIES = (                     # (stem, bytes, SHA-256)
    ("20170629_00021_frameImage", 251527734, "73a836b0b0694d0de30bc167b8e80727de29fef7f3a431cf8b4e007cc649d8f4"),
    ("20170629_00022_frameImage", 257477032, "b64630fa3c9448c8995b0ea3782f700127eef611f24a92ffc45208f8bc4b4211"),
    ("20170629_00023_frameImage", 260685004, "4b970027729856f2e9822ea48a2d3a3c19c599d0ad5b00748ec9f8ac69c18718"),
    ("20170629_00024_frameImage", 261637974, "5585fab6e747b5badc3b7f47e2a1120df06e6f7649833709c1fd1423e1aad46f"),
    ("20170629_00025_frameImage", 258543224, "fab608890aea561952883d473cc97cb863705eff762cc18a371cfe38a43ee136"),
    ("20170629_00026_frameImage", 263592360, "cd31e4ce24fb267e16ee51898372e64e4a8cef5a625eb6f9199f53a8604316e1"),
    ("20170629_00027_frameImage", 265502738, "df71e4928f13bad03687fafd29d4d607b49205b4409017937cd46992883f414d"),
    ("20170629_00028_frameImage", 265899788, "70759c8e948d2c83d77fed0f4c23f9608767deda9aa52de3c28c986e447a8702"),
    ("20170629_00029_frameImage", 262063658, "0ded8788293d5ba6ac86438471801bf638a42df009b4100ea8f721536a2229ac"),
    ("20170629_00030_frameImage", 260736570, "303efab5c098a8331c3ad03f41802c322eafaeb39e9f07d253a296b26230d75d"),
    ("20170629_00031_frameImage", 262455228, "b5534fc7caea8e45cda0846e34b184c872c11d1682063c5010f9612cdc339238"),
    ("20170629_00035_frameImage", 267123720, "d5dedf67dd6e5260ee53e5f5add062df9bded179fdd60d9d7748b7585e12784e"),
    ("20170629_00036_frameImage", 267187044, "a3cab94f6b3e3ffd212e323ad54f129af9744322b4fd4e84b311157628d10ace"),
    ("20170629_00037_frameImage", 267355758, "d55b3e4984c46ec8aafeaf9e119ada732cb5fa2c2b4cd80c08001f64da68e972"),
    ("20170629_00039_frameImage", 266319844, "c505664781f086524d4a2556d8ae4bae31fe161552fa23c5dd7b7a81aa3f3d70"),
    ("20170629_00040_frameImage", 265977476, "20e1b6a3737f9d5373f0c175faa521ec8cc6f9a436faabd82c16d39b91745e4c"),
    ("20170629_00042_frameImage", 262684514, "8829a5e5968340020efa822654c7c577e5a48e0e9a3dad9377802daa14eeb504"),
    ("20170629_00043_frameImage", 262078150, "ba2944b1cdd9008ce8856e9182ee07660096dce15ffe843b88c8e128aef84701"),
    ("20170629_00044_frameImage", 267266860, "e51f0f81cc0e507cebd1d9d3223b26d38e86fd62a72b4be3811294a23b0267ed"),
    ("20170629_00045_frameImage", 267250544, "4cf77a99399c6b284c37783ee7ebd5c9a30c613628cdb9c66390e548022a8f61"),
    ("20170629_00046_frameImage", 266713324, "e1f7ec029b6f0512706f0d308c58c68d209a68534fd7de50551e587fd4055505"),
    ("20170629_00047_frameImage", 266857178, "7b7b5d132f5e7977ab72cf1bc5d4aa8a1a3a738bde5e8d3eef8a3407d5447dfe"),
    ("20170629_00048_frameImage", 266746706, "4e9d696092845e3811420317ed0686cffb7c999e3c01af02ab94002aa7e8c0b4"),
    ("20170629_00049_frameImage", 266157250, "4d98f8a4dba85aa7169060efb3b8c5a37fe113130c3a26d5bf40582dd1752ff2"),
)
_BETAGAL_GAIN = ("K2-gain170629.mrc", 56956944, "20a54d3730eef165d4f42ff612b2e313a6e30fe30e73b0cb5d91e75efb260c9e")


def _betagal_files() -> tuple:
    out = [File("movies/" + n + ".tif", (_PDBJ_10204 + n + ".tif", _EBI_10204 + n + ".tif"), size, sha)
           for n, size, sha in _BETAGAL_MOVIES]
    n, size, sha = _BETAGAL_GAIN
    return tuple(out) + (File("movies/" + n, (_PDBJ_10204 + n, _EBI_10204 + n), size, sha),)


_RELION30_TAR = Source(
    label="RELION's tutorial archive from the MRC LMB's FTP server",
    files=(File("relion30_tutorial_data.tar", ("ftp://ftp.mrc-lmb.cam.ac.uk/pub/scheres/relion30_tutorial_data.tar",),
                3245219840, "c5481a8a05ad47fbd7b37adac5d74b9498dc7b6678d238044e372cac358493d1", archive=True),),
    members=(
        Member("relion30_tutorial/Movies/20170629_00021_frameImage.tiff", 126550106, "df298b1b7741b1e5c9ec3b3e4514745a405d38b997b77a920f9f6b1bf30b99c0"),
        Member("relion30_tutorial/Movies/20170629_00022_frameImage.tiff", 129567782, "cc55f13d606463acbad23a4d42f2e48e60ee9cd783eeca0f1957a103b748ac47"),
        Member("relion30_tutorial/Movies/20170629_00023_frameImage.tiff", 131245904, "87c2640f5c2200c2f8e62e7dd50f4aa2d694fac2238743560b7c705fb0e61f3f"),
        Member("relion30_tutorial/Movies/20170629_00024_frameImage.tiff", 131735614, "70e075416ee6b682600277b21bf626c51f2c0b98f0f23dafe6a3478ea1766595"),
        Member("relion30_tutorial/Movies/20170629_00025_frameImage.tiff", 130134480, "798cf7b0cd24aef070d69525543214bdd60a3900667d7d3a32dfe3bffe9fce1a"),
        Member("relion30_tutorial/Movies/20170629_00026_frameImage.tiff", 132754590, "f989391b9d0e3e3b927a8de59d60179ade0b7ae5075ce7c3a9a5002ae2254ae3"),
        Member("relion30_tutorial/Movies/20170629_00027_frameImage.tiff", 133754728, "adb4fbf597ca78387b22c4a2452c7351499f7b78fb2da67bc5fdd52e4bc58a39"),
        Member("relion30_tutorial/Movies/20170629_00028_frameImage.tiff", 133960502, "b990365a74752daecbf437aab4b6b235197bf9932f18541246ed1e72ea629e2c"),
        Member("relion30_tutorial/Movies/20170629_00029_frameImage.tiff", 131961632, "91a985fddf18a7388740d601d6909c6de3a28c7df98d2d263126c8dd90e9f234"),
        Member("relion30_tutorial/Movies/20170629_00030_frameImage.tiff", 131259748, "878ad41ae6ff95d902fe1c996ad2703285d538b610d3f108433a272d627c8e59"),
        Member("relion30_tutorial/Movies/20170629_00031_frameImage.tiff", 132157138, "fa2699a1203a2ee278a5973e10105ea3e56b18a1c1d5ee153482767cb7e71d8d"),
        Member("relion30_tutorial/Movies/20170629_00035_frameImage.tiff", 134600552, "407f435a5dec04e5425feb7ef34d014b047765a9fa07d25093035245fa56253c"),
        Member("relion30_tutorial/Movies/20170629_00036_frameImage.tiff", 134642532, "ed1dbbbf81cb83d232f442e6f00c0391780022d2231800f595248fa97bf677b0"),
        Member("relion30_tutorial/Movies/20170629_00037_frameImage.tiff", 134726088, "b90176a79afed2857c180bf272637b7b6e187e52202d8e132beff68a683a01b6"),
        Member("relion30_tutorial/Movies/20170629_00039_frameImage.tiff", 134190674, "c3e474564505dfe3095b08f0e1ae70b331387cdb66c3251637d879a461cc317c"),
        Member("relion30_tutorial/Movies/20170629_00040_frameImage.tiff", 134017162, "08d2b7f3d4375f73deb67e2131d92cb2d707fee7866f9dffba133f570fd4771a"),
        Member("relion30_tutorial/Movies/20170629_00042_frameImage.tiff", 132281636, "5acc8ae812df2cd5925f15db8dd6dd2db65b88df96402eb1eb04182970135083"),
        Member("relion30_tutorial/Movies/20170629_00043_frameImage.tiff", 131963598, "5e89d7afe604533ac1b264de77b1a7cefcc91ecaf1ba8175a08ffd7651abdc61"),
        Member("relion30_tutorial/Movies/20170629_00044_frameImage.tiff", 134677684, "e5476b46c5de02caddd446f20e6ddd81311dff3264ad173439da0200eb6271dc"),
        Member("relion30_tutorial/Movies/20170629_00045_frameImage.tiff", 134666858, "c0cab09118639dd3d38e39442df465fa7a352029a217184738747afb2cd4bc7a"),
        Member("relion30_tutorial/Movies/20170629_00046_frameImage.tiff", 134394390, "61094383ce6750976275b13227033dcdb154c8214ef3db402aa6440a505ad377"),
        Member("relion30_tutorial/Movies/20170629_00047_frameImage.tiff", 134471280, "4ebadc647bf112242e17d975e65a67aaaeaf8296f71cb99d10ca790a92a06192"),
        Member("relion30_tutorial/Movies/20170629_00048_frameImage.tiff", 134412868, "05348afd74991a20e09d10667268ab496b3a614a891a8f9954fce212f418d955"),
        Member("relion30_tutorial/Movies/20170629_00049_frameImage.tiff", 134103752, "78d0d2c96c03d13a97d12da7e7ae5e8878abea057a728b4fea239d0642090faf"),
        Member("relion30_tutorial/Movies/NOTES", 220, "6ed4c3984f437545fc22da9f0c82f9637ad2ec53a1916d9fcfdc4ec1a76811e7"),
        Member("relion30_tutorial/Movies/gain.mrc", 56956944, "8919cdc7bf0f481cdb3dd5bcb20d83c29e0263b2fcc78b212c74b33a81b1acd1"),
    ),
    movies="relion30_tutorial/Movies/*.tiff",
    motion=dict(gain="relion30_tutorial/Movies/gain.mrc", dose_total=30.6, last_frame=0))


DATASETS = {d.name: d for d in (
    Dataset(
        name="betagal", title="Beta-galactosidase",
        source="RELION's tutorial data: 24 movies of EMPIAR-10204 (Zivanov et al. 2018), from the PDBj and EMBL-EBI "
               "copies of EMPIAR over https (RELION's FTP archive of the same movies when neither can be reached).",
        empiar="EMPIAR-10204", emdb="7770",
        emdb_note="EMD-7770, beta-galactosidase at 1.9 A (Bartesaghi et al. 2018): other data, the same protein",
        sym="D2", sym_note="beta-galactosidase is a tetramer with D2 symmetry (Bartesaghi et al. 2018, EMD-7770: point group D2)",
        params=dict(apix=0.885, kv=200.0, cs_mm=1.4, amp_contrast=0.1, dose_total=_BETAGAL_DOSE),
        params_source="RELION's tutorial: 0.885 A/px, 200 kV, Cs 1.4 mm, 24 frames at 1.277 e/A2 each; EMPIAR-10204's "
                      "movies hold 49 such frames (62.5 e/A2), of which the tutorial uses the first 24",
        files=_betagal_files(),
        fallback=_RELION30_TAR,
        connections=1, project_gb=9.0,
        chain=(
            ("motion", "MotionCtf", "Match RELION (TIFF, flip y)", dict(movies="import"),
             dict(gain="movies/K2-gain170629.mrc", last_frame=23)),
            ("pick", "Pick", None, dict(micrographs="motion"), dict(diameter_a=150.0)),
            ("extract", "Extract", None, dict(picks="pick"), dict(particle_a=180.0)),
            ("class2d", "Class2D", None, dict(particles="extract"), dict(n_classes=50)),
        ),
        time_note="6.4 GB to download; then about 10 minutes of computing (one RTX 4500 Ada in the recorded run)",
        refs=("zivanov2018", "bartesaghi2018", "iudin2023"),
        licence="Public, no login required.",
    ),
    Dataset(
        name="t20s", title="T20S proteasome",
        source="The 20 movies of cryoSPARC's T20S tutorial, from the public EMPIAR-10025 entry (Campbell et al. 2015) at EMBL-EBI. "
               "Stored here as the archive's MRC files, not cryoSPARC's TIFF copies: its own download needs a licence ID.",
        empiar="EMPIAR-10025", emdb="6287",
        emdb_note="EMD-6287, the T20S proteasome at 2.8 A from this entry's full set of 196 movies (Campbell et al. 2015)",
        sym="D7", sym_note="the T20S proteasome is a stack of four rings of seven subunits, D7 (Campbell et al. 2015)",
        params=dict(apix=0.6575, kv=300.0, cs_mm=2.7, amp_contrast=0.1, dose_total=53.0, bin=2.0),
        params_source="EMD-6287 and EMPIAR-10025: 300 kV, Cs 2.7 mm, 53 e/A2, K2 super-resolution; "
                      "0.6575 A/px as in cryoSPARC's tutorial (the entry rounds it to 0.66)",
        files=tuple(_ebi(s + ".frames.mrc", 2164325984, h) for s, h in _T20S_MOVIES) + (_ebi(_T20S_GAIN, 227824704, "f430ff2cd1f781845aaa623cb951e3c655a08d4aa13b90829393d82816202c87"),),
        connections=6, project_gb=8.0,
        chain=(
            ("motion", "MotionCtf", "Super-resolution movies (bin 2)", dict(movies="import"), dict(gain=_T20S_GAIN)),
            ("pick", "Pick", None, dict(micrographs="motion"), dict(diameter_a=150.0)),
            ("extract", "Extract", None, dict(picks="pick"), dict(particle_a=180.0)),
            ("class2d", "Class2D", None, dict(particles="extract"), dict(n_classes=50)),
        ),
        time_note="43.5 GB to download; then about 6 minutes of computing (one RTX PRO 4000 Blackwell in the recorded run)",
        refs=("campbell2015", "iudin2023"),
        licence="Public, no login required.",
    ),
    Dataset(
        name="hiv", title="HIV-1 Gag virus-like particles", kind="sta",
        source="Tilt series TS_01 and TS_03 of RELION 5's subtomogram tutorial, a subset of EMPIAR-10164 (Schur et al. "
               "2016): 82 tilt movies and their two .mdoc files, from the PDBj mirror of EMPIAR.",
        empiar="EMPIAR-10164", emdb="4015",
        emdb_note="EMD-4015, the immature HIV-1 CA-SP1 lattice at 3.9 A from this entry's full data set (Schur et al. 2016)",
        sym="C6", sym_note="the immature Gag lattice is hexagonal: six CA-SP1 copies around each six-fold axis (Schur et al. "
                          "2016; RELION 5's tutorial refines it in C6)",
        params=dict(apix=0.675, kv=300.0, cs_mm=2.7, amp_contrast=0.1, dose_per_tilt=3.0, bin=2.0, hand=-1),
        params_source="RELION 5's subtomogram tutorial: 0.675 A/px super-resolution K2 movies (8 frames), 300 kV, Cs 2.7 mm, "
                      "3 e/A2 per tilt (the .mdoc files hold no dose), 41 tilts from -60 to +60 deg in 3 deg steps, "
                      "dose-symmetric; defocus handedness -1",
        files=_hiv_files(),
        # the built-in workflow "Tilt series to a refined map" asks for these (docs/guide-sta.md "The straight route"):
        # the radii bracket the VLPs (~330-530 A), the preset's own range; the diameters are those of the HIV
        # records (de novo as RELION's Refine3D/job012, 500 A; bin 1 230 A); the de
        # novo map's duplicates at 30 A as RELION's tutorial and the bin-2 preset: its default, 0.15 x 500 A = 75 A, is
        # about one Gag hexamer spacing and removed 5,704 of 7,981 picks on TS_01 + TS_03 (bin 2 then 8.04 A)
        route=dict(import_=dict(mdoc="mdoc-files", frames="frames", dose_per_tilt=3.0, apix=0.675, hand=-1,
                                names=_HIV_SERIES),
                   motion=dict(bin=2.0),
                   pick=dict(radius_min_a=300.0, radius_max_a=650.0),
                   denovo=dict(diameter_a=500.0, duplicate_distance_a=30.0), refine2=dict(diameter_a=230.0),
                   refine1=dict(diameter_a=230.0),
                   final=dict(diameter_a=230.0)),
        connections=1, project_gb=30.0,                  # (29 GB in our run of the route)
        time_note="37.4 GB to download, one file at a time from the PDBj mirror (about 3 hours in our run); then about "
                  "50 minutes of computing on one 24 GB GPU",
        refs=("schur2016", "burt2024", "iudin2023"),
        licence="Public, no login required.",
        note="EMPIAR's FAQ advises Aspera or Globus for large downloads. With your Aspera client and its key file: "
             "ascp -QT -l 200M -P33001 -k 2 -i KEY fasp-public@fasp.ebi.ac.uk:/empiar/world_availability/10164/data/frames/"
             "TS_01_000_0.0.mrc DATA/frames/ for each movie of TS_01 and TS_03, and the two .mdoc files into "
             "DATA/mdoc-files/ (DATA: the tutorial's data folder). Files placed there by any route are checked by size "
             "and SHA-256 and not downloaded again.",
    ),
    Dataset(
        name="tmv", title="Tobacco mosaic virus", kind="helical",
        source="75 motion-corrected, dose-weighted micrographs of EMPIAR-13339 (Chinmaya et al. 2026) from EMBL-EBI: "
               "the ones with the most filament in a test run of 242.",
        empiar="EMPIAR-13339", emdb="55006",
        emdb_note="EMD-55006, tobacco mosaic virus at 1.83 A from this entry's 5,824 micrographs (Chinmaya et al. 2026)",
        sym="C1", sym_note="rise 1.40 A, twist +22.035 deg, C1 about the axis: the helical symmetry deposited with "
                           "EMD-55006 (Chinmaya et al. 2026)",
        params=dict(apix=0.4568, kv=300.0, cs_mm=2.7, amp_contrast=0.1, bin=2.0),
        params_source="EMD-55006: Titan Krios at 300 kV, Falcon 4i, 270,000x, 80 e/A2, defocus 0.35 to 0.85 um; "
                      "0.4568 A/px, the scale at which the deposited rise refines to 1.40 A; Cs 2.7 mm, the Krios's (the "
                      "entry does not give it). The micrographs are already motion-corrected and dose-weighted: "
                      "MotionCtf only bins them by 2 and fits the CTF",
        files=_tmv_files(),
        route=dict(helical_rise_a=1.40, helical_twist_deg=22.035, helical_sym="C1",
                   filament_width_a=180.0, filament_step_a=28.16),       # the step: 20 rises of the nominal 1.408 A
        connections=3, project_gb=17.0,                  # (16.6 GB in our run of the route, the check included)
        time_note="2.5 GB to download from EMBL-EBI (about 1 MB/s per connection, 3 at once); then about 40 minutes of "
                  "computing (one RTX 4500 Ada in the recorded run)",
        refs=("chinmaya2026", "iudin2023"),
        licence="Public, no login required.",
    ),
)}
_MOVIES = dict(betagal="movies/*.tif", t20s="*.frames.mrc", tmv="micrographs/*.mrc")


class DownloadError(RuntimeError):
    """A failure the user can read: which host, what happened, that nothing is lost."""


class Refused(DownloadError):
    """A host refused us (HTTP 401 / 403 / 429 / 451 / 503, FTP 421 / 530): nothing else is tried in this run."""


class Unreachable(DownloadError):
    """No host of a file could be reached or finished it: the dataset's other source is tried, if it has one."""


class Busy(DownloadError):
    """Another process holds the data folder's download lock."""


class Stopped(Exception):
    pass


def dataset(name: str) -> Dataset:
    try:
        return DATASETS[name]
    except KeyError:
        raise ValueError(f"no tutorial dataset {name!r}: {', '.join(DATASETS)}") from None


def _gb(b) -> str:
    return f"{b / GB:.1f} GB"


# ------------------------------------------------------------------------------------------------- transfer
class _SameHost(urllib.request.HTTPRedirectHandler):
    """Redirects within the host only: a file listed for one host is never fetched from another one behind its back."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).hostname != urllib.parse.urlparse(req.full_url).hostname:
            raise DownloadError(f"{urllib.parse.urlparse(req.full_url).hostname} redirects to "
                                f"{urllib.parse.urlparse(newurl).hostname}: not followed")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = netssl.opener(_SameHost)   # (the system certificate store when Python's fails: netssl)


def _read_http(url: str, offset: int, size: int, stop):
    """Chunks of url from byte offset; (restart, chunks): restart True when the server ignored the range."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-", "User-Agent": "celeris-tutorial"} if offset
                                 else {"User-Agent": "celeris-tutorial"})
    try:
        r = _OPENER(req, timeout=CONNECT_TIMEOUT_S)
        _read_timeout(r, TIMEOUT_S)
    except urllib.error.HTTPError as e:
        if e.code == 416:                                  # our offset lies past the host's file: it has changed
            raise DownloadError(f"{urllib.parse.urlparse(url).hostname} has {url.rsplit('/', 1)[-1]} shorter than the "
                                f"{offset:,} bytes already here: the file has changed on the host") from None
        raise
    restart = bool(offset) and r.status != 206
    cr = str(r.headers.get("Content-Range") or "")
    if offset and not restart and cr and not cr.startswith(f"bytes {offset}-"):
        restart = True                                     # a range that does not start where we asked: from the start
        r.close()
        req = urllib.request.Request(url, headers={"User-Agent": "celeris-tutorial"})
        r = _OPENER(req, timeout=CONNECT_TIMEOUT_S)
        _read_timeout(r, TIMEOUT_S)
    total = int(r.headers.get("Content-Length") or 0) + (0 if restart or not offset else offset)
    if total and total != size:
        r.close()
        raise DownloadError(f"{urllib.parse.urlparse(url).hostname} offers {url.rsplit('/', 1)[-1]} with {total:,} "
                            f"bytes, not the {size:,} recorded: the file has changed on the host")

    def chunks():
        with contextlib.closing(r):
            while True:
                b = r.read(1 << 20)
                if not b:
                    return
                yield b
    return restart, chunks()


def _read_timeout(r, seconds: float):
    """A connection made (with CONNECT_TIMEOUT_S) waits longer for its data: TIMEOUT_S of silence."""
    with contextlib.suppress(AttributeError, OSError):
        r.fp.raw._sock.settimeout(seconds)


class _NotConnected(OSError):
    """A connection that was never made (timeout, no route, no such name): wraps the error for _transfer (an OSError:
    other readers of _read_ftp, empiar_fetch, retry it as before)."""

    def __init__(self, error: BaseException):
        super().__init__(str(error))
        self.error = error


def _read_ftp(url: str, offset: int, size: int, stop):
    u = urllib.parse.urlparse(url)
    netssl.allowed()                                    # (the administrator's policy: downloads)
    try:
        f = ftplib.FTP(u.hostname, timeout=CONNECT_TIMEOUT_S)
    except (TimeoutError, socket.timeout, socket.gaierror) as e:
        raise _NotConnected(e) from None
    except OSError as e:
        if isinstance(e, ConnectionRefusedError):
            raise
        raise _NotConnected(e) from None
    f.timeout = TIMEOUT_S                               # (the data connection and the replies: the longer wait)
    with contextlib.suppress(OSError, AttributeError):
        f.sock.settimeout(TIMEOUT_S)
    try:
        f.login()
        f.voidcmd("TYPE I")
        total = f.size(u.path)
        if total is not None and total != size:
            raise DownloadError(f"{u.hostname} offers {u.path.rsplit('/', 1)[-1]} with {total:,} bytes, not the "
                                f"{size:,} recorded: the file has changed on the host")
        conn = f.transfercmd("RETR " + u.path, rest=offset or None)
    except BaseException:
        with contextlib.suppress(Exception):
            f.close()
        raise

    def chunks():
        ended = False
        try:
            while True:
                b = conn.recv(1 << 20)
                if not b:
                    ended = True
                    break
                yield b
        finally:
            conn.close()
            if not ended:
                with contextlib.suppress(Exception):
                    f.close()
        try:                                               # the server's last word: a 421 / 530 here is a refusal
            f.voidresp()
        finally:
            with contextlib.suppress(Exception):
                f.close()
    return False, chunks()


def _reader(url: str):
    """Monkeypatched by tests through _read_http / _read_ftp (tests/test_tutorial.py: a local server)."""
    return _read_ftp if url.startswith("ftp:") else _read_http


def _sha256(path: str, stop, add=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            if stop.is_set():
                raise Stopped()
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)
            if add:
                add(len(b))


class _Progress:
    """The download's state in <project>/tutorial_download.json, for the page, the CLI and a later run."""

    def __init__(self, root: str, ds: Dataset, data_dir: str, printer=None):
        self.root, self.ds, self.printer = root, ds, printer
        self.d = dict(dataset=ds.name, state="running", phase="starting", data_dir=data_dir,
                      **_download_process(os.getpid()),
                      bytes_total=sum(f.size for f in ds.files), bytes_done=0, check_total=0, check_done=0,
                      files_total=len(ds.files), files_done=0, active=[], speed_mb_s=0.0, eta_s=None, error="", hashes={},
                      updated=time.time(), started=time.time())
        self.lock = threading.Lock()
        self.window = [(time.time(), 0)]
        self.last_print = 0.0
        self.write()

    def write(self):
        with self.lock:
            self.d["updated"] = time.time()
            s = json.dumps(self.d, indent=1)
        _atomic(os.path.join(self.root, PROGRESS), s)

    def set(self, **k):
        with self.lock:
            self.d.update(k)
        self.write()

    def add(self, n: int, key: str = "bytes_done"):
        with self.lock:
            self.d[key] += n

    def have(self, n: int):
        """Bytes found on disk (or given up): the total moves, the speed does not (a resumed download read 1.4 GB/s)."""
        with self.lock:
            self.d["bytes_done"] += n
            self.window = [(t, b + n) for t, b in self.window]

    def tick(self):
        """Speed over the last 20 s, ETA, the file."""
        with self.lock:
            now, done = time.time(), self.d["bytes_done"]
            self.window.append((now, done))
            while len(self.window) > 2 and now - self.window[0][0] > 20:
                self.window.pop(0)
            t0, b0 = self.window[0]
            sp = (done - b0) / max(now - t0, 1e-3)
            self.d["speed_mb_s"] = round(sp / 1e6, 2)
            self.d["eta_s"] = round((self.d["bytes_total"] - done) / sp) if sp > 1e3 else None
        self.write()
        if self.printer and time.time() - self.last_print > 15:
            self.last_print = time.time()
            self.printer(describe(self.d))


def _atomic(path: str, text: str):
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    pathmap.replace(tmp, path)


def describe(d: dict) -> str:
    """One line of a progress state, for the terminal."""
    if d.get("phase") == "extract":
        return f"unpacking {_gb(d.get('check_done', 0))} of {_gb(d.get('check_total', 0))}"
    if d.get("phase") == "check":
        return f"checking {_gb(d.get('check_done', 0))} of {_gb(d.get('check_total', 0))}"
    eta = d.get("eta_s")
    return (f"{_gb(d.get('bytes_done', 0))} of {_gb(d.get('bytes_total', 0))}, {d.get('speed_mb_s', 0):.1f} MB/s"
            + (f", {eta / 60:.0f} min left" if eta else ""))


ANCHOR = "/written_ns"                    # .verified.json: the record file's mtime when a version that keeps it first
                                         # read the record (empiar._settled_then); never a file's name (names are
                                         # relative paths)


class _Verified:
    """Files already checked in a data folder: not hashed again while their size and mtime stay."""

    def __init__(self, data_dir: str):
        self.path, self.lock = os.path.join(data_dir, VERIFIED), threading.Lock()
        try:                                       # (when the record was last written, before this run writes it:
            self.written_ns = os.stat(self.path).st_mtime_ns     # no earlier than any entry it holds - empiar._already)
        except OSError:
            self.written_ns = None
        try:
            with open(self.path, encoding="utf-8") as f:
                self.d = json.load(f)
        except (OSError, ValueError):
            self.d = {}
        if not isinstance(self.d, dict):
            self.d = {}
        anchor = self.d.get(ANCHOR)                # (the record's time as this version first found it, kept in it:
        if isinstance(anchor, int) and not isinstance(anchor, bool):   # a later write of an unrelated entry moves the file's mtime, never
            self.written_ns = anchor               # this - an older version's entry is not made settled by it)
        elif self.written_ns is not None and self.d:
            self.d[ANCHOR] = int(self.written_ns)

    def ok(self, name: str, full: str, size: int, sha: str) -> bool:
        try:
            st = os.stat(full)
        except OSError:
            return False
        v = self.d.get(name)
        return (st.st_size == size and bool(v) and v[0] == st.st_size and v[1] == st.st_mtime_ns
                and (not sha or v[2] == sha))

    def add(self, name: str, full: str, sha: str, st=None, mark: str = ""):
        st = st or os.stat(full)                   # (st: the stat the check was judged on; mark: a fourth field, empiar.SETTLED)
        with self.lock:
            self.d[name] = [st.st_size, st.st_mtime_ns, sha] + ([mark] if mark else [])
            _atomic(self.path, json.dumps(self.d, indent=0))


def _fetch(f: File, data_dir: str, stop, prog: _Progress, ver: _Verified) -> str:
    """One file into data_dir, resuming its .part, checked; its SHA-256."""
    full = os.path.join(data_dir, f.name)
    part = full + ".part"
    os.makedirs(os.path.dirname(full), exist_ok=True)
    if ver.ok(f.name, full, f.size, f.sha256):
        prog.have(f.size)
        return ver.d[f.name][2]
    if os.path.exists(full) and os.path.getsize(full) == f.size:    # a copy from elsewhere: checked below
        sha = _sha256(full, stop)
        if not f.sha256 or sha == f.sha256:
            ver.add(f.name, full, sha)
            prog.have(f.size)
            return sha
        os.remove(full)
    if f.size < SMALL and len(f.urls) > 1 and os.path.exists(part):  # a small file of several hosts comes whole from
        os.remove(part)                                    # one of them: never resumed (its part may be another host's)
    for check_try in (1, 2):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > f.size:                                  # not ours: start again
            os.remove(part)
            have = 0
        prog.have(have)
        if have < f.size:
            _transfer(f, part, have, stop, prog)
        sha = _sha256(part, stop)
        if not f.sha256 or sha == f.sha256:
            pathmap.replace(part, full)
            ver.add(f.name, full, sha)
            return sha
        os.remove(part)                                    # corrupt: once more from the start, then give up
        prog.have(-f.size)
    raise DownloadError(f"{f.name}: the checksum does not match after downloading it twice "
                        f"(expected {f.sha256[:12]}..., got {sha[:12]}...). The host's copy may have changed; please report it.")


def _transfer(f: File, part: str, have: int, stop, prog: _Progress):
    """Bytes from f.urls into part from offset have, trying again on failures and then the next host."""
    errors = []
    for n_url, url in enumerate(f.urls):
        host = urllib.parse.urlparse(url).hostname
        fails = refused = unreachable = 0
        if n_url and have and f.size < SMALL:             # a small file is fetched whole from each host: no mixed bytes
            prog.have(-have)
            have = 0
        while fails < RETRIES:
            if stop.is_set():
                raise Stopped()
            connected = False
            try:
                restart, chunks = _reader(url)(url, have, f.size, stop)
                connected = True
                if restart:                                # the server ignored the range: from the start
                    prog.have(-have)
                    have = 0
                with open(part, "r+b" if have else "wb") as out:
                    out.seek(have)
                    for b in chunks:
                        if stop.is_set():
                            with contextlib.suppress(Exception):
                                chunks.close()
                            raise Stopped()
                        room = f.size - have
                        out.write(b[:room])
                        have += min(len(b), room)
                        prog.add(min(len(b), room))
                        fails = refused = unreachable = 0
                        if have >= f.size:                 # the stream's end next (FTP: the server's last reply,
                            if next(chunks, None) is not None:  # a 421 there is a refusal); more bytes: not ours
                                with contextlib.suppress(Exception):
                                    chunks.close()
                            break
                if have >= f.size:
                    return
                fails += 1                                 # the stream ended early
                errors.append(f"{host}: connection closed at {_gb(have)}")
            except (DownloadError, Stopped):
                raise
            except _PolicyRefused as e:                     # (the administrator's policy: no host, no fallback)
                raise Refused(str(e)) from None
            except urllib.error.HTTPError as e:
                if e.code in REFUSED:                      # a refusal: never asked again in this run
                    raise Refused(_refused(host, f"HTTP {e.code} {e.reason}", f, have)) from None
                if e.code in GONE:
                    errors.append(f"{host}: HTTP {e.code} (not there)")
                    break
                fails += 1
                errors.append(f"{host}: HTTP {e.code}")
            except (ftplib.error_perm, ftplib.error_temp) as e:
                if str(e)[:3] in ("421", "530", "550"):    # too many connections / not allowed / no such file
                    if str(e)[:3] == "550":
                        errors.append(f"{host}: {e}")
                        break
                    raise Refused(_refused(host, str(e), f, have)) from None
                fails += 1
                errors.append(f"{host}: {e}")
            except (_NotConnected, OSError, EOFError, ftplib.Error, urllib.error.URLError) as e:
                if not connected and not _connection_refused(e) and _no_connection(e):
                    unreachable += 1                       # (a blocked port or host, no route, no name: two quick
                    refused = 0                            # tries, then the next host)
                    fails += 1
                    errors.append(f"{host}: no connection ({_reason(e)})")
                    if stop.is_set():
                        raise Stopped() from None
                    if unreachable >= UNREACHABLE_TRIES or fails >= RETRIES:
                        break
                    if stop.wait(1):
                        raise Stopped() from None
                    continue
                if _connection_refused(e):                 # (transient on busy hosts: a few quick tries, then the
                    refused += 1                           # next host - a host that is down refuses every one)
                    unreachable = 0
                    fails += 1
                    errors.append(f"{host}: connection refused ({getattr(e, 'reason', e)})")
                    if stop.is_set():
                        raise Stopped() from None
                    if refused >= REFUSED_TRIES or fails >= RETRIES:
                        break
                    if stop.wait(2 ** (refused - 1)):
                        raise Stopped() from None
                    continue
                fails += 1
                errors.append(f"{host}: {e}")
            refused = unreachable = 0                      # (refusals / unreachable tries in a row only)
            if fails >= RETRIES:                           # (this host's last try: the next host without a wait)
                if stop.is_set():
                    raise Stopped()
                break
            if stop.wait(min(2 ** fails, 60)):
                raise Stopped()
    if stop.is_set():                                     # (stopped while the last host answered: a stop)
        raise Stopped()
    hosts = ", ".join(sorted({urllib.parse.urlparse(u).hostname + " (" + urllib.parse.urlparse(u).scheme + ")" for u in f.urls}))
    raise Unreachable(f"could not download {f.name} from {hosts}: {errors[-1] if errors else 'no answer'}. "
                      f"The {_gb(have)} already here are kept: continue later, or check that this machine may reach "
                      "that host (FTP is often blocked by firewalls).")


def _connection_refused(e) -> bool:
    """A connection refused at the TCP level (urlopen wraps it in a URLError)."""
    return isinstance(e, ConnectionRefusedError) or isinstance(getattr(e, "reason", None), ConnectionRefusedError)


def _no_connection(e) -> bool:
    """No connection was made: a timeout, no route to the host or network, a name that does not resolve (urlopen wraps
    them in a URLError; _read_ftp in _NotConnected)."""
    inner = e.error if isinstance(e, _NotConnected) else getattr(e, "reason", e)
    if isinstance(e, _NotConnected) or isinstance(inner, (TimeoutError, socket.timeout, socket.gaierror)):
        return True
    import errno
    return isinstance(inner, OSError) and inner.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ETIMEDOUT)


def _reason(e) -> str:
    inner = e.error if isinstance(e, _NotConnected) else getattr(e, "reason", e)
    return str(inner) or type(inner).__name__


def _refused(host: str, what: str, f: File, have: int) -> str:
    return (f"{host} refused the download of {f.name} ({what}). Stopped at once, without trying again: everything "
            "downloaded so far is kept. Continue later, or fetch the files another way (the dataset's note) into the data "
            "folder: they are checked and not downloaded again.")


def _safe_member(name: str) -> bool:
    return not (name.startswith("/") or ".." in name.split("/") or "\\" in name)


def _unpack(f: File, ds: Dataset, data_dir: str, stop, prog: _Progress, ver: _Verified):
    """The archive's listed files (ds.members; all regular files when none is listed yet) into data_dir, then the archive
    is removed. Only regular files under safe paths are written."""
    path = os.path.join(data_dir, f.name)
    want = {m.name: m for m in ds.members}
    done = {}
    with tarfile.open(path, "r:") as tf:
        members = [m for m in tf if m.isreg() and _safe_member(m.name) and (not want or m.name in want)]
        prog.set(phase="extract", check_total=sum(m.size for m in members), check_done=0)
        for m in members:
            out = os.path.join(data_dir, m.name)
            sha = want[m.name].sha256 if want else ""
            if ver.ok(m.name, out, m.size, sha):
                prog.add(m.size, "check_done")
                done[m.name] = (m.size, ver.d[m.name][2])
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            h = hashlib.sha256()
            with tf.extractfile(m) as src, open(out + ".part", "wb") as dst:
                while True:
                    if stop.is_set():
                        raise Stopped()
                    b = src.read(1 << 22)
                    if not b:
                        break
                    dst.write(b)
                    h.update(b)
                    prog.add(len(b), "check_done")
            got = h.hexdigest()
            if sha and got != sha:
                os.remove(out + ".part")
                raise DownloadError(f"{m.name} in {f.name}: the checksum does not match")
            pathmap.replace(out + ".part", out)
            ver.add(m.name, out, got)
            done[m.name] = (m.size, got)
    missing = sorted(set(want) - set(done))
    if missing:
        raise DownloadError(f"{f.name} lacks {len(missing)} expected files, e.g. {missing[0]}: the host's archive has changed")
    with prog.lock:
        prog.d["members"] = {k: list(v) for k, v in done.items()}
    os.remove(path)


def _archive_done(f: File, ds: Dataset, data_dir: str, ver: _Verified) -> bool:
    return bool(ds.members) and all(ver.ok(m.name, os.path.join(data_dir, m.name), m.size, m.sha256) for m in ds.members)


def _present(ds: Dataset, data_dir: str) -> dict:
    """Bytes already here: {"download": bytes of the files and .part files, "complete": every file in place}."""
    have, complete = 0, True
    ver = _Verified(data_dir)
    for f in ds.files:
        full = os.path.join(data_dir, f.name)
        if f.archive and _archive_done(f, ds, data_dir, ver):
            have += f.size
            continue
        if os.path.exists(full) and os.path.getsize(full) == f.size:
            have += f.size
            complete = complete and not f.archive and ver.ok(f.name, full, f.size, f.sha256)
            continue
        complete = False
        if os.path.exists(full + ".part"):
            have += min(os.path.getsize(full + ".part"), f.size)
    return dict(download=have, complete=complete)


def _to_unpack(ds: Dataset, data: str) -> int:
    """Extra disk space to unpack the listed members, or the archive size without a list."""
    ver = _Verified(data) if os.path.isdir(data) else None
    archives = [f for f in ds.files if f.archive and not (ver and _archive_done(f, ds, data, ver))]
    if not archives:
        return 0
    size = sum(f.size for f in archives)
    if not ds.members:
        return size
    left = 0
    for m in ds.members:
        out = os.path.join(data, m.name)
        if ver and ver.ok(m.name, out, m.size, m.sha256):
            continue
        left += m.size
        try:
            part = os.lstat(out + ".part")
        except OSError:
            continue
        if stat.S_ISREG(part.st_mode):
            # Resuming mid-member truncates its partial file before writing that member again.
            left -= min(m.size, part.st_size)
    return min(size, left)


def _space_probe(path: str) -> str:
    """The nearest existing directory tells which volume will hold a folder that has not been created yet."""
    probe = os.path.abspath(os.path.expanduser(path))
    while not os.path.isdir(probe):
        up = os.path.dirname(probe)
        if up == probe:
            break
        probe = up
    return probe


def space(name: str, root: str, data_dir: str = "") -> dict:
    """What a start would need on each destination's filesystem, before anything is fetched (the fallback's files when
    they are complete there and the default's are not: nothing more to download)."""
    ds = dataset(name)
    data = os.path.expanduser(data_dir) if data_dir else os.path.join(root, DATA)
    src = source_in(ds, data)
    return _space(_as_source(ds, src) if src else ds, root, data_dir)


def _space(ds: Dataset, root: str, data_dir: str = "") -> dict:
    name = ds.name
    data = os.path.expanduser(data_dir) if data_dir else os.path.join(root, DATA)
    probe, project_probe = _space_probe(data), _space_probe(root)
    free = shutil.disk_usage(probe).free
    have = _present(ds, data)["download"] if os.path.isdir(data) else 0
    total = sum(f.size for f in ds.files)
    extra = _to_unpack(ds, data)
    data_need, project_need = total - have + extra, int(ds.project_gb * GB)
    need = data_need + project_need
    result = dict(dataset=name, download_bytes=total, already_bytes=have, unpack_bytes=extra,
                  project_bytes=project_need, need_bytes=need, free_bytes=free, checked=probe)
    if os.stat(probe).st_dev == os.stat(project_probe).st_dev:
        message = (f"{probe} has {_gb(free)} free; this tutorial needs {_gb(need)} ({_gb(total - have)} to download"
                   + (f", {_gb(extra)} while unpacking" if extra else "") + f", {_gb(project_need)} for the project's results)")
        return dict(result, ok=free >= need, message="" if free >= need else message)
    volumes = [dict(checked=probe, need_bytes=data_need, free_bytes=free),
               dict(checked=project_probe, need_bytes=project_need, free_bytes=shutil.disk_usage(project_probe).free)]
    short = [f"{v['checked']} has {_gb(v['free_bytes'])} free and needs {_gb(v['need_bytes'])} for {purpose}."
             for v, purpose in zip(volumes, ("the downloads and unpacked files", "the project's results"))
             if v["free_bytes"] < v["need_bytes"]]
    if short:
        short.append("Free space or choose a folder on another volume.")
    return dict(result, volumes=volumes, ok=not short, message=" ".join(short))


LOCK = ".download.lock"                 # in the data folder: held (flock) by the one process downloading into it


def _try_lock(fh) -> bool:
    """An exclusive lock on fh without waiting (flock; on Windows msvcrt's lock of the first byte)."""
    try:
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except ImportError:
        import msvcrt
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    except OSError:
        return False


def _unlock(fh):
    try:
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_UN)
    except ImportError:
        import msvcrt
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def _lock(data_dir: str):
    """The data folder's download lock, taken without waiting: the open file (keep it open; closing it releases the
    lock), or None when another process holds it."""
    fh = open(os.path.join(data_dir, LOCK), "a+b")
    if not _try_lock(fh):
        fh.close()
        return None
    return fh


def _busy(data_dir: str) -> bool | None:
    """Whether a process downloads into data_dir now (its lock is held); None where that cannot be known."""
    if not data_dir or not os.path.isdir(data_dir):
        return False
    try:
        fh = open(os.path.join(data_dir, LOCK), "a+b")
    except OSError:
        return None
    with fh:
        if not _try_lock(fh):
            return True
        _unlock(fh)
        return False


def download(name: str, root: str, data_dir: str = "", stop=None, printer=None) -> dict:
    """Every file of the dataset in place and checked, resuming what is there. Writes the progress file; raises Stopped
    or DownloadError after recording them there. stop: a threading.Event; set = stop cleanly."""
    ds = dataset(name)
    stop = stop or threading.Event()
    data = data_dir or os.path.join(root, DATA)
    os.makedirs(root, exist_ok=True)
    os.makedirs(data, exist_ok=True)
    held = _lock(data)
    if held is None:                                       # one download per data folder: one stream, one writer
        raise Busy(f"another process is downloading into {data}: wait for it, or stop it first")
    try:
        return _download(ds, root, data, stop, printer)
    finally:
        held.close()


def _as_source(ds: Dataset, src: Source) -> Dataset:
    """The dataset with its fallback's files, for the download machinery."""
    return replace(ds, files=src.files, members=src.members, fallback=None)


def source_in(ds: Dataset, data: str) -> Source | None:
    """The fallback source when its files are complete in data and the default source's are not; None: the default."""
    if not ds.fallback or not os.path.isdir(data) or _present(ds, data)["complete"]:
        return None
    return ds.fallback if _present(_as_source(ds, ds.fallback), data)["complete"] else None


def alternatives(ds: Dataset, data: str) -> str:
    """How else to get the files when no host can be reached: the folders they come from and where to put them."""
    folders = []
    for files in (ds.files,) + ((ds.fallback.files,) if ds.fallback else ()):
        for u in dict.fromkeys(u.rsplit("/", 1)[0] + "/" for f in files for u in f.urls[:1]):
            folders.append(u)
    where = ", or ".join(dict.fromkeys(folders))
    return (f"Other ways to get the files: download them from {where} on a computer that can reach it (a browser, "
            f"curl, Aspera or Globus) and put them in {data} under the names the tutorial gives them (for example "
            f"{ds.files[0].name}), then run the same command again: files found there are checked and not downloaded "
            "again." + (f" {ds.note}" if ds.note else ""))


class _Linked:
    """One download attempt's own stop (a failed file sets it to stop the others), which leaves the caller's stop
    alone and is set whenever the caller's is: the threading.Event calls the download uses."""

    def __init__(self, outer):
        self.outer, self.own = outer, threading.Event()

    def is_set(self) -> bool:
        return self.own.is_set() or self.outer.is_set()

    def set(self):
        self.own.set()

    def wait(self, timeout: float | None = None) -> bool:
        end = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            left = 0.2 if end is None else min(0.2, end - time.monotonic())
            if left <= 0:
                return False
            self.own.wait(left)
        return True


def _download(ds: Dataset, root: str, data: str, stop, printer) -> dict:
    """_download_from the default source, then (no host of a file reachable) from the fallback, if the dataset has
    one; a fallback already begun in data (and the default not) goes first."""
    order = [(None, ds)] + ([(ds.fallback, _as_source(ds, ds.fallback))] if ds.fallback else [])
    if len(order) > 1:
        fb, own = _present(order[1][1], data), _present(ds, data)
        if not own["complete"] and (fb["complete"] or fb["download"] and not own["download"]):
            order.reverse()                                # (the fallback complete, or begun and the default not)
    for n, (src, d) in enumerate(order):
        try:
            p = _download_from(d, root, data, _Linked(stop), printer)
        except Unreachable as e:
            if stop.is_set():
                raise Stopped() from None
            if n + 1 < len(order):
                nxt = order[n + 1][0]
                if printer:
                    printer(f"{e} Trying {nxt.label if nxt else 'the default source'} instead.")
                continue
            msg = f"{e} {alternatives(ds, data)}"
            _record_failure(root, msg)
            raise DownloadError(msg) from None
        return p


def _record_failure(root: str, msg: str):
    try:
        with open(os.path.join(root, PROGRESS), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    d.update(state="failed", error=msg, active=[], eta_s=None, updated=time.time())
    _atomic(os.path.join(root, PROGRESS), json.dumps(d, indent=1))


def _download_from(ds: Dataset, root: str, data: str, stop, printer) -> dict:
    prog = _Progress(root, ds, data, printer)
    sp = _space(ds, root, data)
    if not sp["ok"]:
        prog.set(state="failed", phase="disk", error=sp["message"])
        raise DownloadError(sp["message"])
    ver = _Verified(data)
    done_ev = threading.Event()

    def ticker():
        while not done_ev.wait(1.0):
            prog.tick()
    threading.Thread(target=ticker, daemon=True, name="tutorial-progress").start()

    def one(f: File):
        if stop.is_set():
            raise Stopped()
        if f.archive and _archive_done(f, ds, data, ver):
            prog.have(f.size)
            with prog.lock:
                prog.d["files_done"] += 1
            return f.name, ""
        with prog.lock:
            prog.d["active"].append(f.name)
        try:
            sha = _fetch(f, data, stop, prog, ver)
        except DownloadError as e:                         # (a refusal): no other file starts after it, and its
            with prog.lock:                                # message wins over the others' Stopped
                prog.d.setdefault("first_error", str(e))
                prog.first_exc = getattr(prog, "first_exc", None) or e
            stop.set()
            raise
        finally:
            with prog.lock:
                prog.d["active"].remove(f.name)
        with prog.lock:
            prog.d["files_done"] += 1
            prog.d["hashes"][f.name] = sha
        return f.name, sha

    try:
        prog.set(phase="download")
        with ThreadPoolExecutor(max_workers=max(1, ds.connections), thread_name_prefix="tutorial") as pool:
            futures = [pool.submit(one, f) for f in ds.files]
            try:
                for fu in futures:
                    fu.result()
            except BaseException:                          # one file failed or Ctrl-C: the others stop too, keeping their parts
                for x in futures:
                    x.cancel()
                stop.set()
                raise
        for f in ds.files:
            if f.archive and os.path.exists(os.path.join(data, f.name)):
                _unpack(f, ds, data, stop, prog, ver)
        prog.set(phase="done", state="downloaded", bytes_done=prog.d["bytes_total"], eta_s=0)
    except (Stopped, KeyboardInterrupt):                   # (KeyboardInterrupt: the pool stops above; parts stay)
        stop.set()
        first = prog.d.pop("first_error", "")
        if first:                                          # another file's failure stopped this one: report that
            prog.set(state="failed", error=first, active=[], eta_s=None)
            exc = getattr(prog, "first_exc", None)
            raise (exc if isinstance(exc, DownloadError) else DownloadError(first)) from None
        prog.set(state="stopped", phase="stopped", active=[], eta_s=None)
        raise
    except DownloadError as e:
        prog.d.pop("first_error", None)
        prog.set(state="failed", error=str(e), active=[], eta_s=None)
        raise
    except OSError as e:                                   # disk full, permissions
        msg = f"writing to {data} failed: {e}"
        prog.set(state="failed", error=msg, active=[], eta_s=None)
        raise DownloadError(msg) from e
    finally:
        done_ev.set()
    return prog.d


# ------------------------------------------------------------------------------------------------- the project
def read_state(root: str) -> dict | None:
    try:
        with open(os.path.join(root, STATE), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_state(root: str, d: dict):
    _atomic(os.path.join(root, STATE), json.dumps(d, indent=1))


def _command(pid: int) -> str | None:
    """The process's command line: /proc on Linux, `ps` on macOS / BSD; None where neither tells (Windows)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        pass
    if os.name == "nt":
        return None
    try:
        p = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode in (0, 1) else None     # (1: no such process - an empty answer)


def _started(pid) -> float | None:
    """When the process started (time.time() units: /proc on Linux, GetProcessTimes on Windows, ps on macOS), None when
    it cannot be told. Recorded with the pid in the progress file (pid_start): with it the pid names one process."""
    from .project import _process_started
    try:
        return _process_started(int(pid))
    except (ValueError, TypeError):
        return None


START_SLACK_S = 1.5 if sys.platform == "darwin" else 0.05   # (ps on macOS gives whole seconds; /proc and Windows exact)


def _download_process(pid) -> dict:
    from .gpulock import proc_start
    return dict(pid=pid, pid_start=_started(pid), pid_start_ticks=proc_start(pid))


def _alive(progress: dict, *, verify=False) -> bool:
    """Check the downloader's process and command. Linux start ticks stay fixed when the wall clock steps.
    Older progress records and other systems use their recorded wall-clock start time."""
    from .gpulock import proc_alive, proc_start
    try:
        pid = int(progress.get("pid"))
    except (ValueError, TypeError):
        return False
    if pid <= 0 or not proc_alive(pid):
        return False
    matched = False
    ticks, start = progress.get("pid_start_ticks"), progress.get("pid_start")
    if ticks is not None:
        born_ticks = proc_start(pid)
        matched = born_ticks is not None and born_ticks == ticks
        if not matched and (verify or born_ticks is not None):
            return False
    elif start is not None:
        born = _started(pid)
        try:
            if born is not None:
                delta = abs(born - float(start))
                # GetProcessTimes gives the same creation time on every read of a Windows process.
                slack = 0.0 if verify and sys.platform == "win32" else START_SLACK_S
                if delta > slack:
                    return False
                matched = delta <= slack
        except (TypeError, ValueError):
            pass
    cmd = _command(pid)
    if cmd is None:
        return matched or not verify
    if verify and not matched:
        worker = f"{sys.executable} -m celeris.tutorial _run"
        return cmd == worker or cmd.startswith(worker + " ")
    return "celeris.tutorial" in cmd


def status(root: str) -> dict | None:
    """The download's state; a process that ended without saying so = "stopped" (continue picks it up)."""
    try:
        with open(os.path.join(root, PROGRESS), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    busy = _busy(d.get("data_dir", ""))
    starting = d.get("phase") == "starting" and time.time() - float(d.get("updated") or 0) < 30 and _alive(d)
    if d.get("state") == "running" and d.get("pid") != os.getpid() and not (
            busy or starting or (busy is None and _alive(d))):
        d.update(state="stopped", phase="stopped", interrupted=True, active=[], speed_mb_s=0, eta_s=None)
    return d


def has_pending_work(root: str) -> bool:
    """Count a live downloader until it queues jobs. The worker records downloaded before it creates the first job."""
    d = status(root) or {}
    return d.get("state") == "running" or (
        d.get("state") == "downloaded" and _alive(d, verify=True))


DESKTOP_FILES = {".ds_store", "thumbs.db", "desktop.ini", "._.ds_store"}   # what Finder / Explorer put in a new folder


def is_empty(root: str) -> bool:
    """root is missing or holds nothing but the files a desktop's file manager makes in a new folder (DESKTOP_FILES)
    and the data folder DATA (files put there by hand, as a failed download's message says: checked, not fetched)."""
    try:
        return all(n.lower() in DESKTOP_FILES or (n == DATA and os.path.isdir(os.path.join(root, n)))
                   for n in os.listdir(root))
    except FileNotFoundError:
        return True
    except NotADirectoryError:
        return False


def create(name: str, root: str, data_dir: str = "") -> dict:
    """A new project for this dataset (or an existing tutorial project of it); the disk checked first."""
    from .project import Project
    ds = dataset(name)
    root = os.path.abspath(os.path.expanduser(root))
    data = os.path.abspath(os.path.expanduser(data_dir)) if data_dir else os.path.join(root, DATA)
    st = read_state(root)
    if st and st.get("dataset") != name:
        raise ValueError(f"{root} is the {st.get('dataset')} tutorial's project: choose another folder")
    if not st:
        if not is_empty(root):
            raise ValueError(f"{root} is not empty: choose a new or empty folder for the tutorial's project")
        sp = space(name, root, data_dir)
        if not sp["ok"]:
            raise ValueError(sp["message"])
        os.makedirs(root, exist_ok=True)
        Project(root)
        st = dict(dataset=name, data_dir=data, chain={}, created=time.time())
        write_state(root, st)
        from . import learn
        learn.save(root, dict(on=True, step="data", dataset=name))
    return st


def start_download(root: str) -> dict:
    """The download in a process of its own (it outlives a dashboard restart), which then queues the jobs."""
    st = read_state(root)
    if not st:
        raise ValueError(f"{root} is not a tutorial project")
    cur = status(root)
    if cur and cur.get("state") == "running" and cur.get("phase") == "starting" and time.time() - cur.get("updated", 0) < 30:
        return cur                                         # (a start a moment ago: its process has not locked yet)
    if _busy(st["data_dir"]) or (cur and cur.get("state") == "running" and _alive(cur)):
        return cur or {}
    with open(os.path.join(root, "tutorial_download.log"), "ab") as log:
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        p = subprocess.Popen([sys.executable, "-m", "celeris.tutorial", "_run", st["dataset"], root, "--data", st["data_dir"]],
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                             env=child_env({**os.environ, "PYTHONPATH": os.pathsep.join(
                                 [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("PYTHONPATH", "")])}))
    d = dict(dataset=st["dataset"], state="running", phase="starting", **_download_process(p.pid),
             bytes_done=0, updated=time.time(),
             bytes_total=sum(f.size for f in dataset(st["dataset"]).files), error="", data_dir=st["data_dir"])
    _atomic(os.path.join(root, PROGRESS), json.dumps(d))
    return d


def stop_download(root: str) -> dict:
    """Stop the download's process cleanly (its parts stay)."""
    d = status(root)
    if d and d.get("state") == "running":
        if not _alive(d, verify=True):
            return dict(d, stop_error="The download cannot be stopped safely. Close the tutorial worker on the computer "
                                      "where it is running.")
        os.kill(int(d["pid"]), signal.SIGTERM)
    return status(root) or {}


def build_chain(root: str, name: str = "", data_dir: str = "") -> dict:
    """The jobs: Import -> MotionCtf -> Pick -> Extract -> Class2D -> Select (waits for the learner) -> InitialModel ->
    Refine3D -> Sharpen, each an ordinary queued job; for a tomography dataset (kind "sta") the built-in workflow
    STA_WORKFLOW (_sta_chain). Safe to call again: stages already made are kept."""
    from .projectfile import _locked
    with _locked(os.path.join(root, STATE)):
        return _build_chain(root, name, data_dir)


def _build_chain(root: str, name: str, data_dir: str) -> dict:
    from .api import open as open_project
    from .project import new_job_params
    st = read_state(root) or {}
    name = name or st["dataset"]
    ds = dataset(name)
    data = data_dir or st.get("data_dir") or os.path.join(root, DATA)
    chain = dict(st.get("chain") or {})
    prj = open_project(root, create=True)
    existing = [(j, json.loads(j.params)) for j in prj.store.jobs().itertuples()]

    def add(stage, job_type, preset=None, inputs=None, settings=None):
        if stage in chain:
            return
        key = f"{name}:{stage}"
        # The catalog keeps the stage key when the process stops after queueing the job but before saving the chain.
        # A row the process made but never queued (it stopped in between: still "running" as made, or failed when its
        # process was found gone) has never started a run: made again, not chained on.
        job = next((j.name for j, p in existing if j.type == job_type and p.get("tutorial_stage") == key
                    and (j.status == "finished" if job_type == "Import" else
                         j.status in ("queued", "waiting", "finished") or bool(p.get("run_started")))), None)
        if job is None and job_type == "Import" and st.get("dataset") == name:
            # An older project can recover a finished Import without a stage key if it owns the whole movie set.
            movies = settings["movies"]
            old = next((j.name for j, p in existing if j.type == "Import" and j.status == "finished"
                        and p.get("movies") == movies), None)
            if old:
                from .moviejobs import movie_paths
                stored = {pathmap.key(p) for p in prj.store.movies(old)["path"]}
                if all(pathmap.key(pathmap.absolute(p)) in stored for p in movie_paths(movies)):
                    job = old
        if job is None:
            ins = {k: chain.get(v) for k, v in (inputs or {}).items()}
            with new_job_params(tutorial_stage=key):
                job = prj.queue(job_type, preset=preset, log=False, **ins, **(settings or {})).name
        chain[stage] = job
        write_state(root, {**st, "dataset": name, "data_dir": data, "chain": chain})

    if ds.kind == "sta":
        _sta_chain(ds, data, add)
        return read_state(root) or st
    src = _chain_source(ds, data, chain, existing, name)  # (the fallback's files: its movies, gain, frames, dose)
    add("import", "Import", settings=dict(movies=os.path.join(data, src.movies if src else _MOVIES[name])))
    if ds.kind == "helical":
        _helical_chain(ds, add)
        return read_state(root) or st
    for stage, job_type, preset, inputs, settings in ds.chain:
        s = dict(settings)
        if job_type == "MotionCtf":
            s = {**ds.params, **s, **(src.motion if src else {})}
            s["gain"] = os.path.join(data, s["gain"])
        add(stage, job_type, preset, inputs, s)
    # the rest is the built-in workflow "2D classes to a sharpened map" (workflows.BUILTIN): Select (mode wait: the
    # learner's choice, always) -> InitialModel -> Refine3D -> Sharpen, its keys the stages, its slot this class2d; the
    # symmetry it asks for is the dataset's stated one
    from .jobworkflows import builtin
    for wj in builtin("2D classes to a sharpened map")["jobs"]:
        ins = {nm: (e["job"] if "job" in e else e["slot"]) for nm, e in wj["inputs"].items()}
        s = dict(wj["values"], **{k: ds.sym for k in wj["ask"] if k == "sym"})
        add(wj["key"], wj["type"], wj["preset"] or None, ins, s)
    st = read_state(root) or st
    return st


def _chain_source(ds: Dataset, data: str, chain: dict, existing: list, name: str) -> Source | None:
    """The source a chain is built on: the one its Import job (already made) reads, so that a chain resumed after the
    other source was completed never gives MotionCtf one source's frames and dose for the other's movies; with no
    Import yet, the source complete in data (source_in)."""
    if not ds.fallback:
        return None
    from .jobrules import MOVIE_SOURCE_JOBS
    movies = next((p.get("movies") for j, p in existing if j.type in MOVIE_SOURCE_JOBS and (
        j.name == chain["import"] if "import" in chain else
        p.get("tutorial_stage") == f"{name}:import" and j.status == "finished")), None)
    if movies:
        return ds.fallback if os.path.normpath(movies).endswith(os.path.normpath(ds.fallback.movies)) else None
    return source_in(ds, data)


STA_WORKFLOW = "Tilt series to a refined map"


def _sta_chain(ds: Dataset, data: str, add):
    """The built-in workflow STA_WORKFLOW, job by job, its keys the stages: TomoImport -> TomoMotionCtf -> TomoAlign ->
    TomoReconstruct -> TomoPick (spheres) -> TomoExtract (bin 6) -> TomoRefine3D (de novo) -> bin 2 -> tilt CTF + polish ->
    bin 1 -> tilt CTF + polish -> bin 1 with local motion. What it asks for comes from `ds.route` (paths under the data
    folder) and the stated symmetry; nothing is detected. The workflow's repeated last block (TOMO_ROUNDS) is written
    once here: the lessons' numbers are those of one round (a second round on the tutorial's five series: see
    jobworkflows.TOMO_ROUNDS)."""
    from .jobworkflows import builtin
    for wj in builtin(STA_WORKFLOW)["jobs"]:
        key = wj["key"]
        ins = {nm: e["job"] for nm, e in wj["inputs"].items()}
        s = dict(wj["values"])
        if "sym" in wj["ask"]:
            s["sym"] = ds.sym
        for k, v in (ds.route.get(key + "_" if key == "import" else key) or {}).items():
            s[k] = os.path.join(data, v) if k in ("mdoc", "frames") else v
        if key == "import":
            s.update(kv=ds.params["kv"], cs_mm=ds.params["cs_mm"], amp_contrast=ds.params["amp_contrast"])
        missing = [k for k in wj["ask"] if k not in s]
        if missing:                                        # the workflow asks for it: the dataset must state it
            raise ValueError(f"tutorial {ds.name}: the workflow's {key} asks for {', '.join(missing)}, not in its route")
        add(key, wj["type"], wj["preset"] or None, ins, s)


def _helical_chain(ds: Dataset, add):
    """After Import: MotionCtf (bin 2) -> Pick (filaments) -> Extract (1.71 A/px) -> Class2D -> Select (waits for the
    learner) -> InitialModel C1 -> Refine3D C1 to 8 A -> Helical symmetry of that map at the stated point group (a check
    the learner reads; nothing waits for it) -> helical Refine3D from the C1 poses with the stated screw (poses without a
    helical record: rot and the axial shift searched within the priors first, jobs_refine3d.START_SEARCH) -> Extract at the
    micrographs' 0.91 A/px -> helical Refine3D -> CtfRefine (wide defocus search) -> helical Refine3D -> CtfRefine ->
    helical Refine3D -> Sharpen (the route behind the 2.33 A TMV map in docs/guide-helical.md, on fewer segments).

    The InitialModel C1 -> Refine3D C1 to 8 A -> HelicalSymmetry part repeats by hand the built-in workflow "Filament
    segments to helical symmetry" (jobworkflows.BUILTIN; keep the two in step, e.g. its 8 A limit), unlike the other
    routes, which read their workflows: here the screw is stated (the dataset's, point_group given), so there is no
    layer-line `index` job, and the search is a check to read (then_refine off), where the workflow is for an unknown
    symmetry and refines from what its search holds."""
    r = ds.route
    hx = dict(helical_rise_a=r["helical_rise_a"], helical_twist_deg=r["helical_twist_deg"], helical_sym=r["helical_sym"])
    helical = "Helical refinement from C1 poses"
    add("motion", "MotionCtf", None, dict(movies="import"), dict(ds.params))
    add("pick", "Pick", "Filaments (traced)", dict(micrographs="motion"),
        dict(filament_width_a=r["filament_width_a"], filament_step_a=r["filament_step_a"]))
    add("extract", "Extract", "Filament segments (Nyquist ~3.7 Å)", dict(picks="pick"))
    add("class2d", "Class2D", "Filament segments (turned one way)", dict(particles="extract"))
    add("select", "Select", None, dict(source="class2d"), dict(mode="wait"))
    add("initial", "InitialModel", None, dict(class2d="select"), dict(sym="C1"))
    add("c1", "Refine3D", None, dict(particles="initial"), dict(sym="C1", max_res_a=8.0))
    add("search", "HelicalSymmetry", None, dict(map="c1"),
        dict(point_group=r["helical_sym"], map_layer_lines=False, then_refine="off"))
    add("helical", "Refine3D", helical, dict(particles="c1"), hx)
    add("extract_full", "Extract", None, dict(picks="pick"))
    add("full", "Refine3D", helical, dict(particles="extract_full", poses="helical"), hx)
    add("ctf1", "CtfRefine", "Wide defocus search (micrograph CTF far off)", dict(refine="full"))
    add("refine1", "Refine3D", helical, dict(particles="ctf1", poses="full"), hx)
    add("ctf2", "CtfRefine", None, dict(refine="refine1"))
    add("refine", "Refine3D", helical, dict(particles="ctf2", poses="refine1"), hx)
    add("sharpen", "Sharpen", None, dict(refine="refine"))


def _sigterm_stop(stop):
    def handler(*_):
        stop.set()
    with contextlib.suppress(ValueError):                  # (not in the main thread: the caller stops it)
        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)


def _run(name: str, root: str, data_dir: str) -> int:
    """The download's process: files, then the jobs."""
    stop = threading.Event()
    _sigterm_stop(stop)
    try:
        download(name, root, data_dir, stop, printer=print)
        p = status(root) or {}
        build_chain(root, name, data_dir)
        p.update(state="done", phase="queued", updated=time.time())
        _atomic(os.path.join(root, PROGRESS), json.dumps(p, indent=1))
        return 0
    except Stopped:
        print("stopped: start again to continue", flush=True)
        return 0
    except DownloadError as e:
        print(e, flush=True)
        return 1
    except Exception as e:                                 # the jobs could not be made
        import traceback
        traceback.print_exc()
        p = status(root) or {}
        p.update(state="failed", phase="queue", error=f"The files are here, but the jobs could not be made: {e}")
        _atomic(os.path.join(root, PROGRESS), json.dumps(p, indent=1))
        return 1


def info(name: str | None = None) -> list[dict] | dict:
    """What the page and cel.tutorial() show about a dataset before anything is fetched."""
    if name is None:
        return [info(n) for n in DATASETS]
    d = dataset(name)
    return dict(name=d.name, title=d.title, source=d.source, empiar=d.empiar,
                empiar_url=f"https://www.ebi.ac.uk/empiar/{d.empiar}/", emdb=d.emdb, emdb_note=d.emdb_note, sym=d.sym,
                sym_note=d.sym_note, params={k: v for k, v in d.params.items()}, params_source=d.params_source,
                n_files=len(d.files), download_bytes=sum(f.size for f in d.files),
                need_bytes=sum(f.size * (2 if f.archive else 1) for f in d.files) + int(d.project_gb * GB),
                project_bytes=int(d.project_gb * GB), time_note=d.time_note, licence=d.licence, kind=d.kind, note=d.note,
                hosts=sorted({urllib.parse.urlparse(u).hostname
                              for f in d.files + (d.fallback.files if d.fallback else ()) for u in f.urls}),
                refs=list(d.refs))


def tutorial(name: str | None = None, root: str | None = None, data_dir: str = "", confirm=None):
    """cel.tutorial(): the datasets. cel.tutorial(name, root): download (resuming) here, in this process, then queue the
    jobs; returns an api.Project. Nothing runs until something drives the queue: open the folder in the dashboard
    (celeris-web --project ROOT), or wait on prj.job(...) in Python. The Select job waits for your class choice."""
    if name is None:
        return info()
    if root is None:
        raise ValueError("cel.tutorial(name, root): root = a new or empty folder for the project")
    root = os.path.abspath(os.path.expanduser(root))
    sp = space(name, root, data_dir)
    disk = ". ".join(f"{_gb(v['need_bytes'])} needed on disk, {_gb(v['free_bytes'])} free at {v['checked']}"
                     for v in sp.get("volumes", [sp]))
    print(f"{dataset(name).title}: {_gb(sp['download_bytes'])} to download ({_gb(sp['already_bytes'])} already here), "
          f"{disk}", flush=True)
    print(f"Symmetry {dataset(name).sym}: {dataset(name).sym_note}", flush=True)
    if confirm and not confirm(sp):
        return None
    made, existed = read_state(root) is None, os.path.isdir(root)
    before = set(os.listdir(root)) if existed else set()
    st = create(name, root, data_dir)
    ours = (set(os.listdir(root)) - before) | {DATA, PROGRESS}
    try:
        download(name, root, st["data_dir"], threading.Event(), printer=lambda m: print(m, flush=True))
    except Busy:
        raise
    except (DownloadError, Stopped, KeyboardInterrupt):
        if made:
            _remove_if_empty(root, st["data_dir"], ours - before, existed)
        raise
    build_chain(root, name, st["data_dir"])
    p = status(root) or {}
    p.update(state="done", phase="queued", updated=time.time())
    _atomic(os.path.join(root, PROGRESS), json.dumps(p, indent=1))
    from .api import open as open_project
    print(f"Jobs queued in {root}. Open it with: celeris-web --project {root}", flush=True)
    return open_project(root)


def tutorial_project_gone(root: str) -> bool:
    """No tutorial project at root (after a failed first download removed it)."""
    return read_state(os.path.abspath(os.path.expanduser(root))) is None


def _remove_if_empty(root: str, data: str, ours: set, existed: bool):
    """The project a tutorial() call made, when its download brought nothing (no file, no part) and nothing else
    happened in it: removed again, so that a failed first try leaves no empty project. ours: the names this call made
    in root; anything else there (a file someone saved, a job made meanwhile, bytes in the data folder) keeps the whole
    project. A data folder outside the project is never touched (another project may download into it); the folder
    itself stays when it was there before."""
    try:
        if _present(dataset((read_state(root) or {}).get("dataset", "")), data)["download"]:
            return
        if any(n not in (LOCK, VERIFIED) and (os.path.getsize(os.path.join(d, n)) or
                                              not n.endswith((".part", ".tmp")))
               for d, _, ns in os.walk(data) for n in ns):
            return                                         # (files someone put there: kept with the project)
        names = os.listdir(root)
        if any(n not in ours and n.lower() not in DESKTOP_FILES for n in names):
            return
        if os.listdir(os.path.join(root, "jobs")) if os.path.isdir(os.path.join(root, "jobs")) else False:
            return                                         # (a job was made in it meanwhile)
    except (OSError, ValueError):
        return
    for n in names:
        if n not in ours:
            continue
        path = os.path.join(root, n)
        with contextlib.suppress(OSError):
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
    if not existed:
        with contextlib.suppress(OSError):
            os.rmdir(root)                                 # (only when nothing is left: a folder made for it)


def ask_yes(prompt: str = "Download now? [y/N] ") -> bool:
    """The terminal's yes / no before a download (celeris tutorial, celeris empiar). No terminal to answer (ssh without
    -t, nohup, a batch script: input() meets the end of its input) is a no with one sentence, not a traceback."""
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        print("\nNo answer could be read here (no terminal): add --yes to download without being asked.", flush=True)
        return False


def cli(argv) -> int:
    """celeris tutorial [list | betagal | t20s | hiv | tmv] -o FOLDER [--data DIR] [--yes]."""
    p = argparse.ArgumentParser(prog="celeris tutorial", description="Download a tutorial dataset and queue its jobs "
                                "(single particles and helical filaments: Import to Sharpen; tomography: Import tilt series to subtomogram "
                                "refinement), in a new project. Nothing starts without this command.")
    p.add_argument("name", nargs="?", default="list", choices=["list", *DATASETS])
    p.add_argument("-o", "--project", default="", help="a new or empty folder for the project")
    p.add_argument("--data", default="", help="where the files go (default: tutorial_data in the project)")
    p.add_argument("--yes", action="store_true", help="do not ask before downloading")
    a = p.parse_args(argv)
    if a.name == "list":
        for d in info():
            route = {"sta": "tomography", "helical": "helical filaments"}.get(d["kind"], "single particles")
            print(f"{d['name']:8s} {d['title']} ({route}): "
                  f"{_gb(d['download_bytes'])} download, {_gb(d['need_bytes'])} on disk, "
                  f"symmetry {d['sym']}, {d['empiar']}\n         {d['source']}\n         {d['time_note']}")
        return 0
    if not a.project:
        p.error("-o FOLDER: where the project goes")
    ask = (lambda sp: True) if a.yes else (lambda sp: ask_yes())
    try:
        r = tutorial(a.name, a.project, a.data, confirm=ask)
    except (DownloadError, ValueError) as e:
        print(e)
        if isinstance(e, DownloadError) and tutorial_project_gone(a.project):
            print("The new project folder was removed again: nothing was downloaded.")
        return 2
    except Stopped:
        print("stopped: the same command continues")
        return 1
    except KeyboardInterrupt:
        print("\nstopped: the same command continues")
        return 1
    return 0 if r is not None else 1


class _CallableModule(types.ModuleType):
    """cel.tutorial("betagal", root): the module itself can be called (as cel.citations)."""

    def __call__(self, name=None, root=None, data_dir="", confirm=None):
        return tutorial(name, root, data_dir, confirm)


sys.modules[__name__].__class__ = _CallableModule


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    args = sys.argv[1:]
    if args[:1] == ["_run"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("name")
        ap.add_argument("root")
        ap.add_argument("--data", default="")
        x = ap.parse_args(args)
        raise SystemExit(_run(x.name, x.root, x.data))
    raise SystemExit(cli(args))
