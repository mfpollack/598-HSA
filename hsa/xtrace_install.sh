#!/bin/bash
# free login-node check: can gwatch (Xtrace) be installed and imported without root?
module load miniforge3-python
ENV=/work/nvme/bikd/$USER/598/xtrace-env
export PIP_CACHE_DIR=/work/hdd/bikd/$USER/598/pip-cache
date
conda create -y -q -p $ENV python=3.12 > /dev/null && echo "env created"
source activate $ENV 2>/dev/null || conda activate $ENV
python --version
pip install -q gwatch-cu128 && echo "gwatch-cu128 installed" || { echo "gwatch-cu128 failed, trying gwatch"; pip install -q gwatch && echo "gwatch installed"; }
pip install -q torch --index-url https://download.pytorch.org/whl/cu128 && echo "torch cu128 installed"
pip show gwatch-cu128 gwatch 2>/dev/null | grep -E "^(Name|Version|Requires)"
python -c "import gwatch; print(\"import gwatch ok\", getattr(gwatch, \"__version__\", \"?\"))"
python -c "import gwatch, pkgutil; print([m.name for m in pkgutil.iter_modules(gwatch.__path__)])"
ldd $(python -c "import gwatch, glob, os; print(glob.glob(os.path.join(os.path.dirname(gwatch.__file__), \"**\", \"*.so\"), recursive=True)[0])") 2>&1 | grep -E "not found|cudart|cupti|checkpoint"
date
