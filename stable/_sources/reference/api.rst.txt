API Reference
=============

``lair`` is a flat collection of modules; import the one you need, e.g.
``from lair.meteorology import poisson``. Some modules need an optional
dependency group (see :ref:`optional-dependencies`).

The package
-----------

.. autosummary::
   :toctree: api
   :nosignatures:

   lair

Atmosphere & Meteorology
------------------------

.. autosummary::
   :toctree: api
   :nosignatures:

   lair.air
   lair.background
   lair.meteorology
   lair.pcaps
   lair.soundings

Data Sources
------------

.. autosummary::
   :toctree: api
   :nosignatures:

   lair.hrrr
   lair.inventories
   lair.noaa
   lair.synoptic

Measurements
------------

.. autosummary::
   :toctree: api
   :nosignatures:

   lair.pollutants
   lair.transects

Geospatial & Plotting
---------------------

.. autosummary::
   :toctree: api
   :nosignatures:

   lair.colors
   lair.geo
   lair.ticks

Utilities
---------

.. autosummary::
   :toctree: api
   :nosignatures:

   lair.clock
   lair.config
   lair.constants
   lair.dev
   lair.parallel
   lair.records
   lair.utils
