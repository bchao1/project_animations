"""Where the Spectral Tracing scripts read the run outputs that are not in git.

The data bundle (see README.md in this folder) unpacks into this folder and adds data/, social/data/ and external/.
If external/ exists, or SFS_EXTERNAL names another folder, the scripts read the run outputs from it.
Otherwise they read the original folders on the machine of the authors.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXTERNAL = os.environ.get("SFS_EXTERNAL", os.path.join(HERE, "external"))

if os.path.isdir(EXTERNAL):
    WD = os.path.join(EXTERNAL, "wd")                          # copy of the needed run outputs
    WDREPO = os.path.join(EXTERNAL, "wavelet-diffusion")       # copy of the needed research-repo files
else:
    WD = "/home/bchao/bulk/wd"
    WDREPO = "/home/bchao/wavelet-diffusion"
