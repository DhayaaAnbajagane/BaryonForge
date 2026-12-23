Installation
============

The package can be installed through PyPi,

.. code-block:: bash

    pip install BaryonForge

With ``conda`` (version 26.9 or later), you can install it from PyPi `through the conda-pypi channel <https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/install-packages-from-pypi.html>`_, and get the dependencies from conda-forge:

.. code-block:: bash

    conda install --solver rattler -c conda-forge -c conda-pypi baryonforge

You can also install directly from source, by running the following command:

.. code-block:: bash

    pip install git+https://github.com/DhayaaAnbajagane/BaryonForge.git

or alternatively you can download the repo yourself and set it up,

.. code-block:: bash
    
    git clone https://github.com/DhayaaAnbajagane/BaryonForge.git
    cd BaryonForge
    pip install -e .

This will keep the source files in the location you git clone'd from.

To simplify things, the root directory contains a `environment.yml <https://github.com/DhayaaAnbajagane/BaryonForge/blob/main/environment.yaml>`_ file that can be used to construct an environment.