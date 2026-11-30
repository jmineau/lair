LAIR: Land-Air Interactions Research
====================================

.. image:: https://zenodo.org/badge/DOI/10.5281/zenodo.22900040.svg
   :target: https://doi.org/10.5281/zenodo.22900040
   :alt: DOI

``lair`` is a collection of tools that I have developed/acquired for my research
regarding land-air interactions. It is designed to make it easier to work with
atmospheric data: meteorological calculations, emissions inventories, NOAA
greenhouse-gas products, soundings, HRRR winds, background estimation, mobile
transects, geospatial helpers, and plotting.

New to lair? :doc:`Install it <install>`, then start with the :doc:`quickstart`.

.. toctree::
   :maxdepth: 2
   :hidden:

   Install <install>
   Quickstart <quickstart>
   Data locations <data>
   Examples <examples/index>
   API Reference <api>

Logging
-------

``lair`` logs through Python's standard :mod:`logging` module, under the
``lair`` logger (one child logger per module, e.g. ``lair.records``). Warnings
are shown by default; progress messages are logged at ``INFO`` and hidden
unless you ask for them:

.. code-block:: python

   import logging
   logging.basicConfig(level=logging.INFO)            # everything, incl. lair
   logging.getLogger("lair").setLevel(logging.INFO)   # or tune lair alone

``lair.background.thoning_filter`` prints the CCG filter's diagnostics when the
``lair.background`` logger is at ``DEBUG``.

Acknowledgements
----------------

This package was partially inspired by, and uses some code generously provided
by, Brian Blaylock's `Carpenter Workshop
<https://github.com/blaylockbk/Carpenter_Workshop>`_. Background filtering wraps
NOAA GML's `CCG curve-fitting code
<https://gml.noaa.gov/ccgg/mbl/crvfit/crvfit.html>`_.

Disclaimer
----------

This project is developed with the help of AI coding agents, directed and
reviewed by the maintainer, who owns the design and the science.

Portions of this package were also written with AI-based tools including
GitHub Copilot, ChatGPT, and Google Gemini, and some code snippets were
borrowed from StackOverflow and other online resources.

Contributing
------------

Contributions are welcome! Please take a look at the current `issues
<https://github.com/jmineau/lair/issues>`_ and feel free to submit a pull request
with new features or bug fixes. Please document your code using `numpydoc
<https://numpydoc.readthedocs.io/en/latest/format.html>`_ style docstrings.

Citation
--------

If you use any portion of this package in your research, please cite the
software and/or acknowledge me.
