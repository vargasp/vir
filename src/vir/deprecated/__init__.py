"""
vir.deprecated: archived projectors from before vir.proj.

Nothing here is imported by vir, maintained or tested. Import a module
explicitly to use it, for example ``import vir.deprecated.proj1``; several
need modules that no longer exist (see each file's header).

    proj           pure-Python projector
    proj_ctype     ctypes projector (needs projection.so from projection_c.c)
    proj_mp        multiprocessing projector
    proj_numba     numba projector sketch
    proj_cuda      CUDA projector sketch
    mpct           shared-memory helpers for proj_ctype and proj_mp
    proj1, proj2   older projectors and reconstruction
    projection_c.c, siddons.c, siddons.h   C sources
"""
