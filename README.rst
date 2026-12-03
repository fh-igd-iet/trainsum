trainsum
========

Welcome to trainsum, a Python package designed for working with quantics tensor trains. The development was done by the ZAQC-team at the Fraunhofer Institute for Graphical Data Analysis (IGD). trainsum is licensed under EUPL 1.2 (similar to GPL).

The main features are:

- easy definition of N-dimensional tensor trains
- quantization of dimensions independent of their size
- einsum-operations equivalent to NumPy’s einsum function
- generic backends for NumPy, Torch and CuPy
- tensorized solver for eigenvalue equations and linear equation systems

Installation
------------
trainsum requires Python 3.14 or newer. Install the package and its required
dependencies with pip:

.. code-block:: console

   python -m pip install trainsum

For the optional PuLP-based linear programming integration, install the
``pulp`` extra:

.. code-block:: console

   python -m pip install 'trainsum[pulp]'

The optional PyTorch and CuPy backends are not installed with the base package;
install the appropriate backend separately if you plan to use it.

You can try selected examples in your browser using
`JupyterLite <https://fh-igd-iet.github.io/trainsum/>`_.

Documentation
-------------
The documentation for trainsum can be found at https://trainsum.readthedocs.io.

Citing
------
If you use trainsum in your research, please cite https://scipost.org/SciPostPhysCodeb.82.
